"""Training, time-series cross-validation, and Monaco GP prediction CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score
from scipy.stats import spearmanr

from .data_processor import (
    DEFAULT_DRIVERS,
    FEATURE_COLUMNS,
    build_prediction_frame,
    engineer_features,
    generate_mock_history,
    get_circuit,
    load_circuit_config,
    regulatory_decay_weights,
)
from .model import F1Ranker, F1RankerConfig, MonteCarloSimulator, build_relevance_labels


def _load_history(
    data_source: str,
    history_seed: int,
    years: list[int] | None,
    max_round: dict[int, int] | None,
    cache_dir: str,
):
    """Dispatch to either the mock generator or the real FastF1 loader."""
    if data_source == "mock":
        return generate_mock_history(seed=history_seed)
    if data_source == "fastf1":
        from .fastf1_loader import load_real_history
        return load_real_history(
            years=years or [2023, 2024, 2025, 2026],
            cache_dir=cache_dir,
            max_round=max_round,
        )
    raise ValueError(f"Unknown data_source: {data_source!r}")


# ---------------------------------------------------------------------------
# Group helpers
# ---------------------------------------------------------------------------


def _group_sizes(df: pd.DataFrame) -> list[int]:
    """Return contiguous group sizes for LightGBMRanker.

    LightGBM expects `group` as the length of each contiguous query group.
    Our rows are pre-sorted by (race_date, circuit_key) which together
    define a unique race.
    """
    keys = df[["year", "round", "circuit_key"]].astype(str).agg("|".join, axis=1)
    sizes = []
    cur_key = None
    cur_n = 0
    for k in keys:
        if k != cur_key:
            if cur_key is not None:
                sizes.append(cur_n)
            cur_key = k
            cur_n = 1
        else:
            cur_n += 1
    if cur_key is not None:
        sizes.append(cur_n)
    return sizes


def _race_keys(df: pd.DataFrame) -> pd.DataFrame:
    return df[["year", "round", "circuit_key", "race_date"]].drop_duplicates().sort_values("race_date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Time-series cross-validation
# ---------------------------------------------------------------------------


def time_series_cv(
    features: pd.DataFrame,
    circuits_cfg: dict,
    n_folds: int = 4,
    min_train_races: int = 8,
) -> pd.DataFrame:
    """Walk-forward CV: at each fold, train on all races before fold start,
    evaluate on the next `step` races. Reports NDCG@3 and Spearman per fold.
    """
    races = _race_keys(features)
    if len(races) < min_train_races + n_folds:
        raise ValueError(f"Need at least {min_train_races + n_folds} races for CV; have {len(races)}")

    step = max(1, (len(races) - min_train_races) // n_folds)
    results = []
    for f in range(n_folds):
        train_end = min_train_races + f * step
        val_start = train_end
        val_end = min(val_start + step, len(races))
        if val_start >= val_end:
            break

        train_races = races.iloc[:train_end]
        val_races = races.iloc[val_start:val_end]
        train_df = features.merge(train_races[["year", "round", "circuit_key"]], on=["year", "round", "circuit_key"], how="inner") \
                           .sort_values("race_date").reset_index(drop=True)
        val_df = features.merge(val_races[["year", "round", "circuit_key"]], on=["year", "round", "circuit_key"], how="inner") \
                         .sort_values("race_date").reset_index(drop=True)

        y_train = build_relevance_labels(
            train_df["finish_pos"].to_numpy(),
            train_df["grid_pos"].to_numpy(),
            train_df["qual_pos"].to_numpy(),
            train_df["dnf"].to_numpy().astype(bool),
        )
        weights = regulatory_decay_weights(
            train_df["year"].to_numpy(),
            target_year=int(val_races["year"].iloc[0]),
            resets=circuits_cfg.get("regulation_resets", []),
        )
        ranker = F1Ranker(F1RankerConfig(n_estimators=300, learning_rate=0.06))
        ranker.fit(
            train_df[FEATURE_COLUMNS],
            y_train,
            group=_group_sizes(train_df),
            sample_weight=weights,
        )

        # evaluate per-race
        ndcgs = []
        spearmans = []
        for (yr, rd, ck), g in val_df.groupby(["year", "round", "circuit_key"], sort=False):
            preds = ranker.predict(g[FEATURE_COLUMNS])
            true_rel = build_relevance_labels(
                g["finish_pos"].to_numpy(),
                g["grid_pos"].to_numpy(),
                g["qual_pos"].to_numpy(),
                g["dnf"].to_numpy().astype(bool),
            )
            # ndcg_score expects 2-d
            ndcgs.append(ndcg_score([true_rel], [preds], k=3))
            # spearman between predicted score (higher better) and -finish_pos (higher better)
            rho, _ = spearmanr(preds, -g["finish_pos"].to_numpy())
            spearmans.append(rho if not np.isnan(rho) else 0.0)
        results.append({
            "fold": f,
            "train_races": train_end,
            "val_races": val_end - val_start,
            "ndcg@3": float(np.mean(ndcgs)),
            "spearman": float(np.mean(spearmans)),
        })
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Final-model training
# ---------------------------------------------------------------------------


def train_final_model(
    features: pd.DataFrame,
    circuits_cfg: dict,
    target_year: int,
) -> F1Ranker:
    y = build_relevance_labels(
        features["finish_pos"].to_numpy(),
        features["grid_pos"].to_numpy(),
        features["qual_pos"].to_numpy(),
        features["dnf"].to_numpy().astype(bool),
    )
    weights = regulatory_decay_weights(
        features["year"].to_numpy(),
        target_year=target_year,
        resets=circuits_cfg.get("regulation_resets", []),
    )
    ranker = F1Ranker(F1RankerConfig())
    ranker.fit(
        features[FEATURE_COLUMNS],
        y,
        group=_group_sizes(features),
        sample_weight=weights,
    )
    return ranker


# ---------------------------------------------------------------------------
# Upcoming-race scenario builder
# ---------------------------------------------------------------------------


def synthesize_upcoming_quali(
    history: pd.DataFrame,
    target_circuit_key: str,
    target_year: int,
    seed: int = 99,
) -> tuple[dict, dict]:
    """Build a plausible upcoming-race qualifying + weather.

    We use the most recent (driver, constructor) pairings and rank drivers
    by their last 5-race EMA quali position, with small Gumbel noise.
    A handful of drivers get random grid penalties.
    """
    rng = np.random.default_rng(seed)
    eng = engineer_features(history, {"circuits": {}, "defaults": {
        "qualifying_importance": 0.5, "overtake_difficulty": 0.5, "sc_probability": 0.25,
        "vsc_probability": 0.28, "tyre_deg": 0.6, "pit_loss_seconds": 22.0,
        "wet_chaos_multiplier": 1.4, "resurfacing_year": 2015, "drs_change_year": 2015,
    }})
    latest = eng.sort_values("race_date").groupby("driver").tail(1)[
        ["driver", "constructor", "ema_qual_5"]
    ]

    # rank by ema_qual_5 (lower = better) + noise -> quali positions
    noise = rng.normal(0, 1.4, size=len(latest))
    latest = latest.copy()
    latest["score"] = latest["ema_qual_5"].to_numpy() + noise
    latest = latest.sort_values("score").reset_index(drop=True)
    quali = {}
    for i, row in latest.iterrows():
        quali[row["driver"]] = {"qual_pos": i + 1, "grid_pos": i + 1, "constructor": row["constructor"]}

    # apply 1-2 grid penalties
    penalised = rng.choice(list(quali.keys()), size=int(rng.integers(1, 3)), replace=False)
    for drv in penalised:
        quali[drv]["grid_pos"] = min(20, quali[drv]["grid_pos"] + int(rng.integers(3, 10)))
    # re-rank grid to dense 1..N
    ordered = sorted(quali.items(), key=lambda kv: kv[1]["grid_pos"])
    for i, (drv, info) in enumerate(ordered, start=1):
        info["grid_pos"] = i

    # weather: Monaco late-May - usually dry but a tail risk of rain
    rain_priors = {"monaco": 0.30, "spa": 0.40, "silverstone": 0.32}
    rain_p = rain_priors.get(target_circuit_key, 0.20)
    is_wet = rng.random() < rain_p
    if is_wet:
        regime = "WET" if rng.random() < 0.5 else "VARIABLE"
    else:
        regime = "DRY"
    track_temp = float(34 + rng.normal(0, 3) - (8 if is_wet else 0))
    ambient = float(track_temp - 8 + rng.normal(0, 1.5))
    weather = {
        "weather_regime": regime,
        "ambient_temp_c": ambient,
        "track_temp_c": track_temp,
        "rain_probability": float(min(1.0, max(0.0, rain_p + (0.4 if is_wet else 0.0) + rng.normal(0, 0.05)))),
    }
    return quali, weather


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    circuit_key: str = "monaco",
    target_year: int = 2026,
    target_round: int = 8,
    n_sims: int = 10_000,
    config_path: str | Path = "config/circuits.yaml",
    history_seed: int = 7,
    scenario_seed: int = 99,
    sim_seed: int = 1234,
    do_cv: bool = True,
    verbose: bool = True,
    data_source: str = "mock",
    years: list[int] | None = None,
    max_round: dict[int, int] | None = None,
    cache_dir: str = "./fastf1_cache",
    use_actual_quali: bool = True,
    upgrades_config: str | Path | None = "config/upgrades.yaml",
    fantasy_rules_path: str | Path | None = "config/fantasy_rules.yaml",
    fantasy_prices_path: str | Path | None = "config/fantasy_prices.yaml",
    fantasy_top_k: int = 5,
) -> dict:
    """End-to-end pipeline: load config -> history -> engineer -> CV ->
    train -> simulate upcoming race -> return result dict.

    data_source: "mock" uses the synthetic generator; "fastf1" pulls real
    race results via the FastF1 package.
    """
    cfg = load_circuit_config(config_path)
    history = _load_history(data_source, history_seed, years, max_round, cache_dir)
    features = engineer_features(history, cfg)

    cv_results = None
    if do_cv:
        cv_results = time_series_cv(features, cfg, n_folds=3)
        if verbose:
            print("\n=== Time-Series Cross-Validation ===")
            print(cv_results.to_string(index=False))

    ranker = train_final_model(features, cfg, target_year=target_year)

    quali, weather = None, None
    if data_source == "fastf1" and use_actual_quali:
        from .fastf1_loader import load_actual_quali
        result = load_actual_quali(target_year, target_round, cache_dir=cache_dir)
        if result is not None:
            quali, weather = result
            if verbose:
                print(f"\nUsing ACTUAL qualifying for {target_year} round {target_round}")
    if quali is None:
        if data_source == "fastf1":
            from .fastf1_loader import synthesize_upcoming_quali_real
            quali, weather = synthesize_upcoming_quali_real(
                history, circuit_key, target_year, seed=scenario_seed
            )
            if verbose:
                print(f"\nQualifying not yet run - synthesizing from recent form (seed={scenario_seed})")
        else:
            quali, weather = synthesize_upcoming_quali(
                history, circuit_key, target_year, seed=scenario_seed
            )
    pred_frame = build_prediction_frame(
        target_year, target_round, circuit_key, quali, weather, history, cfg,
    )
    raw_scores = ranker.predict(pred_frame[FEATURE_COLUMNS])

    # Upgrade-package adjustments (additive boost in normalized score space)
    upgrade_entries = []
    upgrade_boosts: dict[str, float] = {}
    per_driver_boost = np.zeros(len(raw_scores))
    scores = raw_scores
    if upgrades_config is not None:
        from .upgrades import load_upgrades, team_boost_map, apply_to_scores
        upgrade_entries = load_upgrades(upgrades_config)
        race_date = pd.Timestamp(year=target_year, month=1, day=1) + pd.Timedelta(days=30 * target_round)
        # use actual race_date from history if we already have it
        eng_match = features[(features["year"] == target_year) & (features["round"] == target_round)]
        if len(eng_match):
            race_date = pd.Timestamp(eng_match["race_date"].iloc[0])
        upgrade_boosts = team_boost_map(upgrade_entries, race_date, circuit_key)
        scores, per_driver_boost = apply_to_scores(
            raw_scores, pred_frame["constructor"].tolist(), upgrade_boosts
        )

    cc = get_circuit(cfg, circuit_key)
    sim = MonteCarloSimulator(seed=sim_seed)
    keep_samples = bool(fantasy_rules_path and fantasy_prices_path)
    sim_result = sim.run(
        scores=scores,
        drivers=pred_frame["driver"].tolist(),
        grid_positions=pred_frame["grid_pos"].to_numpy(),
        circuit=cc,
        weather=weather,
        n_sims=n_sims,
        keep_samples=keep_samples,
    )

    out_frame = sim_result.to_frame(extra={
        "constructor": pred_frame["constructor"].tolist(),
        "grid_pos": pred_frame["grid_pos"].tolist(),
        "qual_pos": pred_frame["qual_pos"].tolist(),
        "upgrade_boost": per_driver_boost.tolist(),
    })

    if verbose:
        _print_summary(cc, weather, out_frame, ranker, cfg, target_year,
                       upgrade_entries=upgrade_entries, race_date=race_date if upgrades_config else None)

    fantasy_result = None
    if keep_samples:
        try:
            from .fantasy import (
                load_fantasy_rules, load_prices, expected_points,
                constructor_efp, optimize_lineup, format_lineup,
            )
            rules = load_fantasy_rules(fantasy_rules_path)
            drv_prices, con_prices, src_note = load_prices(fantasy_prices_path)
            if drv_prices and con_prices:
                drv_efp = expected_points(
                    sim_result,
                    qual_positions=pred_frame["qual_pos"].to_numpy(),
                    grid_positions=pred_frame["grid_pos"].to_numpy(),
                    teams=pred_frame["constructor"].tolist(),
                    rules=rules,
                )
                con_efp = constructor_efp(drv_efp)
                lineups, full_table = optimize_lineup(
                    drv_efp, con_efp, drv_prices, con_prices, rules, top_k=fantasy_top_k
                )
                if verbose:
                    _print_fantasy_summary(rules, drv_efp, con_efp, drv_prices, con_prices,
                                           lineups, src_note)
                fantasy_result = {
                    "rules": rules,
                    "driver_efp": drv_efp,
                    "constructor_efp": con_efp,
                    "lineups": lineups,
                    "full_table": full_table,
                }
        except Exception as e:
            if verbose:
                print(f"\n[fantasy] skipped: {e}")

    return {
        "circuit": cc,
        "weather": weather,
        "cv_results": cv_results,
        "raw_scores": raw_scores,
        "scores": scores,
        "predictions": out_frame,
        "feature_importance": ranker.feature_importance(),
        "upgrade_entries": upgrade_entries,
        "upgrade_boosts": upgrade_boosts,
        "fantasy": fantasy_result,
    }


def _print_fantasy_summary(rules, drv_efp, con_efp, drv_prices, con_prices, lineups, src_note):
    print("\n" + "=" * 90)
    print(f"  F1 FANTASY OPTIMIZER  -  {rules.n_drivers} drivers + {rules.n_constructors} constructors, "
          f"${rules.budget_total:.0f}M budget")
    if src_note:
        print(f"  Prices source: {src_note}")
    print("=" * 90)

    print("\n  Driver Expected Fantasy Points (top 15):")
    print(f"  {'Driver':<6} {'Team':<18} {'Price':>6} {'EFP':>7} {'EFP/$M':>7}  {'Q':>3} {'+TM':>4} {'Race':>6} {'+Gain':>6} {'+TMR':>5} {'+FL':>5} {'DNF':>6}")
    for _, r in drv_efp.head(15).iterrows():
        price = drv_prices.get(r["driver"])
        if price is None:
            continue
        ppm = r["efp_total"] / max(price, 1e-9)
        print(f"  {r['driver']:<6} {r['team']:<18} ${price:>5.1f} "
              f"{r['efp_total']:>7.1f} {ppm:>7.2f}  "
              f"{r['qual_pts']:>3.0f} {r['beat_teammate_quali_pts']:>4.1f} "
              f"{r['race_pts_mean']:>6.1f} {r['positions_gained_pts_mean']:>6.2f} "
              f"{r['beat_teammate_race_pts_mean']:>5.2f} {r['fastest_lap_pts_mean']:>5.2f} "
              f"{r['dnf_pts_mean']:>6.2f}")

    print("\n  Constructor Expected Fantasy Points:")
    print(f"  {'Constructor':<18} {'Price':>6} {'EFP':>7} {'EFP/$M':>7}")
    for _, r in con_efp.iterrows():
        price = con_prices.get(r["team"])
        if price is None:
            continue
        ppm = r["efp_total"] / max(price, 1e-9)
        print(f"  {r['team']:<18} ${price:>5.1f} {r['efp_total']:>7.1f} {ppm:>7.2f}")

    print("\n  OPTIMAL LINEUPS (ranked by total EFP):")
    if not lineups:
        print("  (no valid lineup fits the budget - check prices YAML)")
        return
    from .fantasy import format_lineup
    for i, lu in enumerate(lineups, start=1):
        print()
        print(format_lineup(lu, rank=i, budget=rules.budget_total))


# ---------------------------------------------------------------------------
# CLI presentation
# ---------------------------------------------------------------------------


def _print_summary(circuit, weather, frame: pd.DataFrame, ranker: F1Ranker, cfg: dict,
                   target_year: int, upgrade_entries=None, race_date=None):
    print("\n" + "=" * 90)
    print(f"  {circuit.display_name}  -  Predicted Race Result  (10k Monte-Carlo sims)")
    print("=" * 90)
    print(f"  Weather:        {weather['weather_regime']}  "
          f"(rain prob {weather['rain_probability']:.0%})")
    print(f"  Track / Air:    {weather['track_temp_c']:.1f} C / {weather['ambient_temp_c']:.1f} C")
    print(f"  Qual importance:{circuit.qualifying_importance:.2f}   "
          f"Overtake difficulty: {circuit.overtake_difficulty:.2f}")
    print(f"  SC / VSC:       {circuit.sc_probability:.0%} / {circuit.vsc_probability:.0%}")
    print(f"  Tyre deg:       {circuit.tyre_deg:.2f}   "
          f"Wet chaos mult: {circuit.wet_chaos_multiplier:.2f}")

    if upgrade_entries and race_date is not None:
        from .upgrades import summarize as _upgrade_summary
        active_summary = _upgrade_summary(upgrade_entries, race_date, circuit.key)
        if "no upgrades" not in active_summary:
            print("-" * 90)
            print("  Active upgrade packages this weekend:")
            print(active_summary)

    print("-" * 90)
    show_upgrade_col = "upgrade_boost" in frame.columns and frame["upgrade_boost"].abs().sum() > 1e-9
    if show_upgrade_col:
        header = (f"  {'Pos':>3} {'Driver':<6} {'Team':<18} {'Grid':>4} {'Qual':>4} "
                  f"{'Upg':>6} {'Win%':>7} {'Pod%':>7} {'Top5%':>7} {'Mean':>6}")
    else:
        header = (f"  {'Pos':>3} {'Driver':<6} {'Team':<18} {'Grid':>4} {'Qual':>4} "
                  f"{'Win%':>7} {'Pod%':>7} {'Top5%':>7} {'Mean':>6}")
    print(header)
    print("-" * 90)
    for i, row in frame.iterrows():
        if show_upgrade_col:
            ub = row.get("upgrade_boost", 0.0)
            ub_str = f"{ub:+.2f}" if abs(ub) > 1e-9 else "   -  "
            print(
                f"  {i + 1:>3} {row['driver']:<6} {row['constructor']:<18} "
                f"{int(row['grid_pos']):>4} {int(row['qual_pos']):>4} "
                f"{ub_str:>6} "
                f"{row['win_prob'] * 100:>6.2f}% {row['podium_prob'] * 100:>6.2f}% "
                f"{row['top5_prob'] * 100:>6.2f}% {row['mean_finish']:>6.2f}"
            )
        else:
            print(
                f"  {i + 1:>3} {row['driver']:<6} {row['constructor']:<18} "
                f"{int(row['grid_pos']):>4} {int(row['qual_pos']):>4} "
                f"{row['win_prob'] * 100:>6.2f}% {row['podium_prob'] * 100:>6.2f}% "
                f"{row['top5_prob'] * 100:>6.2f}% {row['mean_finish']:>6.2f}"
            )
    print("-" * 90)
    fi = ranker.feature_importance().head(8)
    print("  Top 8 feature importances:")
    for name, val in fi.items():
        print(f"    {name:<28} {int(val):>6}")
    print("=" * 90)
    print(_post_hoc_explanation(circuit, weather, cfg, target_year))


def _post_hoc_explanation(circuit, weather, cfg: dict, target_year: int) -> str:
    resets = sorted(cfg.get("regulation_resets", []), key=lambda r: r["year"])
    relevant = [r for r in resets if r["year"] <= target_year]
    if relevant:
        last = relevant[-1]
        reg_blurb = (
            f"\n  Regulatory regime: the {last['year']} reset "
            f"({last['note']}, severity {last['severity']:.2f}) "
            f"down-weights pre-{last['year']} data by ~exp(-{last['severity']:.2f}) "
            f"= {np.exp(-last['severity']):.2f}x. Older eras stay in the training "
            f"set but contribute much less than the current regime."
        )
    else:
        reg_blurb = "\n  Regulatory regime: no prior reset affects this race."

    if weather["weather_regime"] == "WET":
        wx_blurb = (
            f"\n  Weather: WET pushes the Monte-Carlo temperature up by "
            f"{circuit.wet_chaos_multiplier:.2f}x and DNF rate +70%, flattening "
            f"win probabilities and rewarding drivers with high teammate-H2H."
        )
    elif weather["weather_regime"] == "VARIABLE":
        wx_blurb = (
            f"\n  Weather: VARIABLE adds ~"
            f"{0.5 * (circuit.wet_chaos_multiplier - 1.0):.0%} extra noise; pit "
            f"strategy roulette becomes a larger fraction of total variance."
        )
    else:
        wx_blurb = (
            "\n  Weather: DRY - simulator falls back to grid-stickiness + "
            f"overtake_difficulty ({circuit.overtake_difficulty:.2f}) to control "
            "how often the field re-orders."
        )

    track_blurb = (
        f"\n  Track: qualifying_importance={circuit.qualifying_importance:.2f} "
        f"is the dominant prior for Monaco; combined with overtake_difficulty "
        f"={circuit.overtake_difficulty:.2f} this makes grid_pos by far the "
        "highest-weight feature in the final score."
    )
    return reg_blurb + wx_blurb + track_blurb


def main():
    parser = argparse.ArgumentParser(description="F1 race predictor pipeline")
    parser.add_argument("--circuit", default="monaco")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--round", type=int, default=6)
    parser.add_argument("--sims", type=int, default=10_000)
    parser.add_argument("--config", default="config/circuits.yaml")
    parser.add_argument("--history-seed", type=int, default=7)
    parser.add_argument("--scenario-seed", type=int, default=99)
    parser.add_argument("--sim-seed", type=int, default=1234)
    parser.add_argument("--no-cv", action="store_true")
    parser.add_argument("--data-source", choices=["mock", "fastf1"], default="mock",
                        help="mock = synthetic; fastf1 = real Ergast/FastF1 data")
    parser.add_argument("--years", type=int, nargs="+", default=None,
                        help="Training years for --data-source fastf1 (e.g. 2023 2024 2025)")
    parser.add_argument("--cache-dir", default="./fastf1_cache")
    parser.add_argument("--ignore-actual-quali", action="store_true",
                        help="Synthesize quali from form even if FastF1 has actual results")
    parser.add_argument("--upgrades-config", default="config/upgrades.yaml",
                        help="Path to upgrades YAML; pass empty string to disable")
    parser.add_argument("--fantasy-rules", default="config/fantasy_rules.yaml",
                        help="Path to fantasy rules YAML; empty string to disable fantasy")
    parser.add_argument("--fantasy-prices", default="config/fantasy_prices.yaml")
    parser.add_argument("--fantasy-top-k", type=int, default=5)
    args = parser.parse_args()
    run_pipeline(
        circuit_key=args.circuit,
        target_year=args.year,
        target_round=args.round,
        n_sims=args.sims,
        config_path=args.config,
        history_seed=args.history_seed,
        scenario_seed=args.scenario_seed,
        sim_seed=args.sim_seed,
        do_cv=not args.no_cv,
        data_source=args.data_source,
        years=args.years,
        cache_dir=args.cache_dir,
        use_actual_quali=not args.ignore_actual_quali,
        upgrades_config=args.upgrades_config or None,
        fantasy_rules_path=args.fantasy_rules or None,
        fantasy_prices_path=args.fantasy_prices or None,
        fantasy_top_k=args.fantasy_top_k,
    )


if __name__ == "__main__":
    main()
