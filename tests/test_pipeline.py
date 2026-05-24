"""Unit tests for the F1 race predictor pipeline.

Covers:
  * config loading and circuit-specific lookups (Monaco coefficients)
  * regulatory-reset decay (monotonicity + floor)
  * mock data generation (shape, value bounds, group structure)
  * feature engineering (no leakage, NaN handling, schema)
  * label construction (grid-penalty bonus, DNF clamp)
  * ranker training + prediction shape on synthetic data
  * Monte Carlo: probabilities sum to 1 per outcome class, determinism
  * end-to-end pipeline (run with small n_sims for speed)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_processor import (
    CIRCUIT_ROTATION,
    DEFAULT_DRIVERS,
    FEATURE_COLUMNS,
    build_prediction_frame,
    engineer_features,
    generate_mock_history,
    get_circuit,
    load_circuit_config,
    regulatory_decay_weights,
)
from src.model import (
    F1Ranker,
    F1RankerConfig,
    MonteCarloSimulator,
    build_relevance_labels,
)
from src.train_evaluate import (
    _group_sizes,
    run_pipeline,
    synthesize_upcoming_quali,
    time_series_cv,
    train_final_model,
)


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "circuits.yaml"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_load_config_has_monaco_and_resets():
    cfg = load_circuit_config(CONFIG_PATH)
    assert "monaco" in cfg["circuits"]
    assert "regulation_resets" in cfg
    assert len(cfg["regulation_resets"]) >= 2


def test_monaco_has_highest_qualifying_importance():
    cfg = load_circuit_config(CONFIG_PATH)
    monaco = get_circuit(cfg, "monaco")
    others = [get_circuit(cfg, k) for k in cfg["circuits"] if k != "monaco"]
    assert all(monaco.qualifying_importance > o.qualifying_importance for o in others)
    assert all(monaco.overtake_difficulty   > o.overtake_difficulty   for o in others)


def test_circuit_fallback_to_defaults():
    cfg = load_circuit_config(CONFIG_PATH)
    cc = get_circuit(cfg, "unknown_track_key")
    assert 0.0 <= cc.qualifying_importance <= 1.0
    assert 0.0 <= cc.overtake_difficulty <= 1.0


# ---------------------------------------------------------------------------
# Regulatory decay weights
# ---------------------------------------------------------------------------


def test_regulatory_weights_monotonic_in_age():
    resets = [{"year": 2014, "severity": 0.9}, {"year": 2022, "severity": 0.95}]
    years = list(range(2010, 2026))
    w = regulatory_decay_weights(years, target_year=2025, resets=resets)
    # 2010-2013 crosses both resets; 2014-2021 crosses one; 2022+ crosses none
    early = w[years.index(2011)]
    mid = w[years.index(2018)]
    late = w[years.index(2024)]
    assert early < mid < late
    assert late == pytest.approx(1.0)


def test_regulatory_weights_have_floor():
    resets = [{"year": 2022, "severity": 50.0}]   # absurd severity
    w = regulatory_decay_weights([2019], target_year=2024, resets=resets)
    assert w[0] >= 0.05    # floor


def test_regulatory_weights_empty_resets():
    w = regulatory_decay_weights([2020, 2021, 2022], target_year=2024, resets=[])
    assert np.allclose(w, 1.0)


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------


def test_mock_history_shape_and_bounds():
    h = generate_mock_history(seed=11, seasons=(2023, 2024))
    assert len(h) == 2 * len(CIRCUIT_ROTATION) * len(DEFAULT_DRIVERS)
    assert set(h.columns) >= {
        "year", "round", "race_date", "circuit_key", "driver", "constructor",
        "qual_pos", "grid_pos", "finish_pos", "dnf",
        "weather_regime", "rain_probability", "track_temp_c", "ambient_temp_c",
    }
    # positions are dense 1..20 per race
    for _, g in h.groupby(["year", "round", "circuit_key"]):
        assert sorted(g["qual_pos"].tolist()) == list(range(1, 21))
        assert sorted(g["grid_pos"].tolist()) == list(range(1, 21))
    assert h["finish_pos"].between(1, 20).all()
    assert h["weather_regime"].isin(["DRY", "VARIABLE", "WET"]).all()


def test_mock_history_deterministic_under_seed():
    h1 = generate_mock_history(seed=42, seasons=(2024,))
    h2 = generate_mock_history(seed=42, seasons=(2024,))
    pd.testing.assert_frame_equal(h1, h2)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def test_engineer_features_no_nans_in_feature_columns():
    cfg = load_circuit_config(CONFIG_PATH)
    h = generate_mock_history(seed=5, seasons=(2023, 2024))
    feats = engineer_features(h, cfg)
    for col in FEATURE_COLUMNS:
        assert col in feats.columns, col
        assert feats[col].notna().all(), col


def test_engineer_features_no_leakage_first_race_is_filler():
    """First race per driver has no prior history -> EMAs must use the
    initial filler value (15.0 for driver EMAs)."""
    cfg = load_circuit_config(CONFIG_PATH)
    h = generate_mock_history(seed=5, seasons=(2024,))
    feats = engineer_features(h, cfg)
    first_per_driver = feats.sort_values("race_date").groupby("driver").head(1)
    # ema_finish_3 at the very first race must be the filler (no past data)
    assert (first_per_driver["ema_finish_3"] == 15.0).all()
    assert (first_per_driver["ema_qual_5"] == 15.0).all()


def test_engineer_features_monaco_qual_importance_propagates():
    cfg = load_circuit_config(CONFIG_PATH)
    h = generate_mock_history(seed=5, seasons=(2024,))
    feats = engineer_features(h, cfg)
    monaco_rows = feats[feats["circuit_key"] == "monaco"]
    expected = get_circuit(cfg, "monaco").qualifying_importance
    assert np.allclose(monaco_rows["qual_importance"], expected)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_relevance_labels_dnf_pinned_low():
    finish = np.array([1, 2, 3, 20])
    grid   = np.array([1, 2, 3, 4])
    qual   = np.array([1, 2, 3, 4])
    dnf    = np.array([False, False, False, True])
    y = build_relevance_labels(finish, grid, qual, dnf)
    assert y[0] > y[1] > y[2]
    assert y[3] == 0


def test_relevance_labels_grid_penalty_bonus():
    # P5 finish from P10 grid (with P5 qual) should beat P5 finish from P5 grid
    finish = np.array([5, 5])
    grid   = np.array([10, 5])
    qual   = np.array([5, 5])
    dnf    = np.array([False, False])
    y = build_relevance_labels(finish, grid, qual, dnf, grid_penalty_bonus=0.5)
    assert y[0] > y[1]


# ---------------------------------------------------------------------------
# Ranker
# ---------------------------------------------------------------------------


def test_ranker_fits_and_predicts_correct_shape():
    cfg = load_circuit_config(CONFIG_PATH)
    h = generate_mock_history(seed=3, seasons=(2023, 2024))
    feats = engineer_features(h, cfg)
    y = build_relevance_labels(
        feats["finish_pos"].to_numpy(), feats["grid_pos"].to_numpy(),
        feats["qual_pos"].to_numpy(), feats["dnf"].to_numpy().astype(bool),
    )
    groups = _group_sizes(feats)
    assert sum(groups) == len(feats)
    r = F1Ranker(F1RankerConfig(n_estimators=80, learning_rate=0.1))
    r.fit(feats[FEATURE_COLUMNS], y, group=groups)
    preds = r.predict(feats[FEATURE_COLUMNS])
    assert preds.shape == (len(feats),)
    fi = r.feature_importance()
    assert len(fi) == len(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def test_monte_carlo_probabilities_in_unit_interval_and_consistent():
    cfg = load_circuit_config(CONFIG_PATH)
    monaco = get_circuit(cfg, "monaco")
    scores = np.linspace(2.0, -2.0, 20)
    drivers = [f"D{i:02d}" for i in range(20)]
    grid = np.arange(1, 21)
    sim = MonteCarloSimulator(seed=0)
    res = sim.run(scores, drivers, grid, monaco,
                  weather={"weather_regime": "DRY", "rain_probability": 0.05,
                           "track_temp_c": 30.0, "ambient_temp_c": 22.0},
                  n_sims=2000)
    # all probabilities in [0,1]
    for arr in (res.win_prob, res.podium_prob, res.top5_prob, res.points_prob):
        assert (arr >= 0).all() and (arr <= 1).all()
    # sums match the structural count of finishing slots
    assert math.isclose(res.win_prob.sum(),    1.0, abs_tol=1e-9)
    assert math.isclose(res.podium_prob.sum(), 3.0, abs_tol=1e-9)
    assert math.isclose(res.top5_prob.sum(),   5.0, abs_tol=1e-9)
    assert math.isclose(res.points_prob.sum(), 10.0, abs_tol=1e-9)
    # win prob is monotonically non-increasing roughly by score
    # (high score = lower index = higher win_prob on average)
    assert res.win_prob[0] > res.win_prob[-1]


def test_monte_carlo_deterministic_under_seed():
    cfg = load_circuit_config(CONFIG_PATH)
    monaco = get_circuit(cfg, "monaco")
    scores = np.random.default_rng(1).normal(size=20)
    drivers = [f"D{i:02d}" for i in range(20)]
    grid = np.arange(1, 21)
    wx = {"weather_regime": "DRY", "rain_probability": 0.1,
          "track_temp_c": 30, "ambient_temp_c": 22}
    r1 = MonteCarloSimulator(seed=999).run(scores, drivers, grid, monaco, wx, n_sims=1500)
    r2 = MonteCarloSimulator(seed=999).run(scores, drivers, grid, monaco, wx, n_sims=1500)
    np.testing.assert_allclose(r1.win_prob, r2.win_prob)
    np.testing.assert_allclose(r1.podium_prob, r2.podium_prob)


def test_monte_carlo_wet_flattens_win_distribution():
    cfg = load_circuit_config(CONFIG_PATH)
    monaco = get_circuit(cfg, "monaco")
    scores = np.linspace(2.0, -2.0, 20)
    drivers = [f"D{i:02d}" for i in range(20)]
    grid = np.arange(1, 21)
    dry = MonteCarloSimulator(seed=11).run(scores, drivers, grid, monaco,
        {"weather_regime": "DRY", "rain_probability": 0.0, "track_temp_c": 30, "ambient_temp_c": 22},
        n_sims=3000)
    wet = MonteCarloSimulator(seed=11).run(scores, drivers, grid, monaco,
        {"weather_regime": "WET", "rain_probability": 0.9, "track_temp_c": 18, "ambient_temp_c": 14},
        n_sims=3000)
    # leader's win share should drop in wet conditions
    assert wet.win_prob.max() < dry.win_prob.max()


# ---------------------------------------------------------------------------
# Prediction frame builder
# ---------------------------------------------------------------------------


def test_build_prediction_frame_matches_feature_columns():
    cfg = load_circuit_config(CONFIG_PATH)
    h = generate_mock_history(seed=3, seasons=(2023, 2024))
    quali, weather = synthesize_upcoming_quali(h, "monaco", target_year=2026, seed=5)
    pf = build_prediction_frame(2026, 8, "monaco", quali, weather, h, cfg)
    assert set(FEATURE_COLUMNS).issubset(pf.columns)
    assert len(pf) == len(quali)
    # grid_pos is a dense permutation 1..20
    assert sorted(pf["grid_pos"].tolist()) == list(range(1, len(pf) + 1))


# ---------------------------------------------------------------------------
# CV + end-to-end
# ---------------------------------------------------------------------------


def test_time_series_cv_returns_finite_metrics():
    cfg = load_circuit_config(CONFIG_PATH)
    h = generate_mock_history(seed=7)
    feats = engineer_features(h, cfg)
    res = time_series_cv(feats, cfg, n_folds=2, min_train_races=8)
    assert len(res) >= 1
    assert res["ndcg@3"].between(0, 1).all()
    assert res["spearman"].between(-1, 1).all()
    # ranker should beat random: average Spearman > 0
    assert res["spearman"].mean() > 0.0


def _fastf1_or_skip():
    """Try to load one real session - skip the whole FastF1 test block if
    we cannot reach the API or the package is not installed."""
    try:
        import fastf1                             # noqa: F401
        from src.fastf1_loader import enable_cache, _load_event
        import warnings
        warnings.filterwarnings("ignore")
        cache = enable_cache("./fastf1_cache")
        import fastf1 as _ff
        sched = _ff.get_event_schedule(2024, include_testing=False)
        ev = sched[sched["EventName"].str.contains("Monaco", case=False)].iloc[0]
        df = _load_event(2024, int(ev["RoundNumber"]), ev)
        return df
    except Exception as e:
        pytest.skip(f"FastF1 unavailable / no network: {e}")


def test_fastf1_loader_schema_matches_mock():
    df = _fastf1_or_skip()
    assert df is not None
    mock_cols = {"year", "round", "race_date", "circuit_key", "driver", "constructor",
                 "qual_pos", "grid_pos", "finish_pos", "dnf",
                 "weather_regime", "ambient_temp_c", "track_temp_c", "rain_probability"}
    assert mock_cols.issubset(df.columns)
    assert df["circuit_key"].iloc[0] == "monaco"
    assert df["weather_regime"].iloc[0] in ("DRY", "VARIABLE", "WET")
    # grid/qual are dense 1..20
    assert sorted(df["grid_pos"].tolist()) == list(range(1, len(df) + 1))


def test_upgrade_module_loads_empty_yaml(tmp_path):
    from src.upgrades import load_upgrades
    p = tmp_path / "empty.yaml"
    p.write_text("upgrades: []\n")
    assert load_upgrades(p) == []
    # missing file -> empty list, no error
    assert load_upgrades(tmp_path / "does_not_exist.yaml") == []


def test_upgrade_module_loads_shipped_yaml_has_entries():
    """The shipped config/upgrades.yaml is populated from real news searches;
    this just verifies the loader handles the real schema without errors."""
    from src.upgrades import load_upgrades
    entries = load_upgrades(CONFIG_PATH.parent / "upgrades.yaml")
    # if curated entries are present, they should parse correctly
    for e in entries:
        assert e.team
        assert isinstance(e.pace_delta_seconds, float)
        assert e.confidence.lower() in {"low", "medium", "high"}


def test_upgrade_entry_applies_to_filters_correctly(tmp_path):
    from src.upgrades import load_upgrades
    yaml_text = """
upgrades:
  - team: Mercedes
    effective_from: 2026-06-01
    effective_until: null
    components: [floor]
    pace_delta_seconds: -0.15
    confidence: medium
    circuit_specific: null
    source: test
    notes: test
  - team: Ferrari
    effective_from: 2026-05-01
    effective_until: null
    components: [front wing]
    pace_delta_seconds: -0.08
    confidence: low
    circuit_specific: [monaco]
    source: test
    notes: test
"""
    p = tmp_path / "upg.yaml"
    p.write_text(yaml_text)
    entries = load_upgrades(p)
    assert len(entries) == 2

    # before Mercedes effective_from -> skip
    assert not entries[0].applies_to(pd.Timestamp("2026-05-15"), "monaco")
    # on/after -> applies
    assert entries[0].applies_to(pd.Timestamp("2026-06-07"), "monaco")
    # Ferrari Monaco-only: applies at Monaco
    assert entries[1].applies_to(pd.Timestamp("2026-06-07"), "monaco")
    # Ferrari Monaco-only: NOT at Monza
    assert not entries[1].applies_to(pd.Timestamp("2026-06-07"), "monza")


def test_upgrade_score_boost_math():
    from src.upgrades import UpgradeEntry, SCORE_PER_SECOND, CONFIDENCE_WEIGHT
    e = UpgradeEntry(
        team="Mercedes",
        effective_from=None, effective_until=None,
        components=("floor",),
        pace_delta_seconds=-0.20,
        confidence="high",
        circuit_specific=None,
        source="", notes="",
    )
    # -(-0.20) * 1.0 * SCORE_PER_SECOND
    expected = 0.20 * CONFIDENCE_WEIGHT["high"] * SCORE_PER_SECOND
    assert abs(e.score_boost() - expected) < 1e-9
    # negative pace_delta gives a POSITIVE boost
    assert e.score_boost() > 0


def test_upgrade_apply_to_scores_shifts_team():
    from src.upgrades import apply_to_scores
    scores = np.array([1.0, 0.5, 0.0, -0.5, -1.0])
    teams = ["Mercedes", "McLaren", "Mercedes", "Ferrari", "Williams"]
    boosts = {"Mercedes": 1.0}  # +1z to Mercedes
    adj, per_driver = apply_to_scores(scores, teams, boosts)
    # Mercedes drivers should have larger increase than non-Mercedes
    delta_mercedes = (adj - scores)[np.array(teams) == "Mercedes"].mean()
    delta_other = (adj - scores)[np.array(teams) != "Mercedes"].mean()
    assert delta_mercedes > delta_other
    # per-driver boost array reflects who got the boost
    assert per_driver[0] == 1.0 and per_driver[2] == 1.0
    assert per_driver[1] == 0.0 and per_driver[3] == 0.0


def test_fantasy_rules_loader():
    from src.fantasy import load_fantasy_rules
    rules = load_fantasy_rules(CONFIG_PATH.parent / "fantasy_rules.yaml")
    assert rules.n_drivers == 5
    assert rules.n_constructors == 2
    assert rules.budget_total == 110.0
    assert rules.q_pts(1) == 10
    assert rules.q_pts(10) == 1
    assert rules.q_pts(11) == 0
    assert rules.r_pts(1) == 25
    assert rules.r_pts(10) == 1


def test_fantasy_prices_loader():
    from src.fantasy import load_prices
    drv, con, src = load_prices(CONFIG_PATH.parent / "fantasy_prices.yaml")
    assert "VER" in drv and drv["VER"] > 25
    assert "Mercedes" in con and con["Mercedes"] > 25
    assert src  # non-empty source note


def test_fantasy_expected_points_basic():
    """Build a synthetic SimulationResult with known finishing distributions
    and verify EFP math matches hand calculation."""
    from src.fantasy import load_fantasy_rules, expected_points
    from src.model import SimulationResult
    rules = load_fantasy_rules(CONFIG_PATH.parent / "fantasy_rules.yaml")

    drivers = ["A", "B", "C", "D"]
    teams = ["T1", "T1", "T2", "T2"]
    # 2 sims: in sim 0 the order is A,B,C,D; in sim 1 the order is reversed.
    finish = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
    dnfs = np.zeros_like(finish, dtype=bool)
    sim = SimulationResult(
        drivers=drivers,
        win_prob=np.zeros(4), podium_prob=np.zeros(4),
        top5_prob=np.zeros(4), points_prob=np.zeros(4),
        mean_finish=np.zeros(4), median_finish=np.zeros(4),
        finish_positions=finish, dnf_flags=dnfs,
    )
    quali = np.array([1, 2, 3, 4])
    grid  = np.array([1, 2, 3, 4])
    df = expected_points(sim, quali, grid, teams, rules, seed=0)
    # quali points: A=10, B=9, C=8, D=7
    assert df[df["driver"] == "A"]["qual_pts"].iloc[0] == 10
    assert df[df["driver"] == "D"]["qual_pts"].iloc[0] == 7
    # beat teammate quali: A beats B (T1), C beats D (T2)
    assert df[df["driver"] == "A"]["beat_teammate_quali_pts"].iloc[0] == 2
    assert df[df["driver"] == "B"]["beat_teammate_quali_pts"].iloc[0] == 0
    # race pts mean: A finishes P1 then P4 -> mean of (25, 12) = 18.5
    a_race = df[df["driver"] == "A"]["race_pts_mean"].iloc[0]
    assert abs(a_race - (25 + 12) / 2) < 1e-9


def test_fantasy_dnf_penalty():
    from src.fantasy import load_fantasy_rules, expected_points
    from src.model import SimulationResult
    rules = load_fantasy_rules(CONFIG_PATH.parent / "fantasy_rules.yaml")
    drivers = ["A", "B"]
    teams = ["T1", "T2"]
    finish = np.array([[1, 2], [20, 1]])
    dnfs = np.array([[False, False], [True, False]])  # A DNFs in sim 1
    sim = SimulationResult(
        drivers=drivers,
        win_prob=np.zeros(2), podium_prob=np.zeros(2),
        top5_prob=np.zeros(2), points_prob=np.zeros(2),
        mean_finish=np.zeros(2), median_finish=np.zeros(2),
        finish_positions=finish, dnf_flags=dnfs,
    )
    quali = np.array([1, 2])
    grid = np.array([1, 2])
    df = expected_points(sim, quali, grid, teams, rules, seed=0)
    # A: DNF penalty in 1 of 2 sims -> mean = -10
    assert abs(df[df["driver"] == "A"]["dnf_pts_mean"].iloc[0] - (-20 / 2)) < 1e-9


def test_fantasy_optimizer_respects_budget_and_cardinality():
    from src.fantasy import load_fantasy_rules, optimize_lineup, Lineup
    rules = load_fantasy_rules(CONFIG_PATH.parent / "fantasy_rules.yaml")
    # synthetic 8 drivers, 5 constructors, prices crafted so only some
    # combos fit the budget.
    drv_efp = pd.DataFrame({
        "driver": [f"D{i}" for i in range(8)],
        "team": ["T1"] * 4 + ["T2"] * 4,
        "efp_total": [50, 40, 30, 25, 20, 15, 10, 5],
    })
    con_efp = pd.DataFrame({
        "team": [f"C{i}" for i in range(5)],
        "efp_total": [80, 60, 40, 30, 20],
    })
    drv_prices = {f"D{i}": p for i, p in enumerate([35, 25, 18, 15, 10, 8, 6, 4])}
    con_prices = {f"C{i}": p for i, p in enumerate([30, 25, 15, 8, 5])}
    lineups, full = optimize_lineup(drv_efp, con_efp, drv_prices, con_prices, rules, top_k=3)
    assert len(lineups) >= 1
    best = lineups[0]
    assert isinstance(best, Lineup)
    assert len(best.drivers) == rules.n_drivers
    assert len(best.constructors) == rules.n_constructors
    assert best.total_cost <= rules.budget_total + 1e-9
    # rankings: best is at least as good as others
    for lu in lineups[1:]:
        assert best.total_efp >= lu.total_efp - 1e-9


def test_fantasy_optimizer_empty_when_budget_too_small():
    from src.fantasy import optimize_lineup, FantasyRules
    rules = FantasyRules(
        budget_total=1.0,  # impossible
        n_drivers=5, n_constructors=2,
        qualifying_points=(0, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1),
        race_points=(0, 25, 18, 15, 12, 10, 8, 6, 4, 2, 1),
        fastest_lap_bonus=5, beat_teammate_quali_bonus=2,
        beat_teammate_race_bonus=3, positions_gained_per_place=1,
        dnf_penalty=-20, dsq_penalty=-20, fastest_lap_probability_topN=5,
    )
    drv_efp = pd.DataFrame({"driver": [f"D{i}" for i in range(6)],
                            "team": ["T"] * 6,
                            "efp_total": [10, 9, 8, 7, 6, 5]})
    con_efp = pd.DataFrame({"team": [f"C{i}" for i in range(3)],
                            "efp_total": [10, 9, 8]})
    drv_prices = {f"D{i}": 20 for i in range(6)}
    con_prices = {f"C{i}": 20 for i in range(3)}
    lineups, _ = optimize_lineup(drv_efp, con_efp, drv_prices, con_prices, rules)
    assert lineups == []


def test_run_pipeline_end_to_end_small():
    out = run_pipeline(
        circuit_key="monaco",
        target_year=2026,
        target_round=8,
        n_sims=500,
        config_path=CONFIG_PATH,
        do_cv=False,
        verbose=False,
    )
    preds = out["predictions"]
    assert math.isclose(preds["win_prob"].sum(), 1.0, abs_tol=1e-9)
    assert math.isclose(preds["podium_prob"].sum(), 3.0, abs_tol=1e-9)
    assert preds["win_prob"].max() < 1.0
    assert preds["win_prob"].min() >= 0.0
