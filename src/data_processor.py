"""Feature engineering + mock data ingestion for the F1 race predictor.

This module is the data layer: it knows how to (a) synthesize an
Ergast/FastF1-shaped historical dataset for offline development, (b) load
circuit configuration from YAML, (c) compute regulatory-decay sample weights,
and (d) engineer the per-row features that feed the LightGBM ranker.

The mock generator is deterministic given a seed and produces realistic
signal: each driver has a latent skill, each team a latent car pace, and
the result is finish-order plus DNFs with weather, qualifying, and grid
penalties layered on top. This lets the whole pipeline run end-to-end
without any network access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CircuitConfig:
    key: str
    display_name: str
    qualifying_importance: float
    overtake_difficulty: float
    sc_probability: float
    vsc_probability: float
    tyre_deg: float
    pit_loss_seconds: float
    wet_chaos_multiplier: float
    resurfacing_year: int
    drs_change_year: int


def load_circuit_config(path: str | Path) -> dict:
    """Load the circuits YAML and return the parsed dict.

    Why: keeping circuit nuance external to code lets the pipeline pivot
    to a new race without a code change.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_circuit(cfg: dict, circuit_key: str) -> CircuitConfig:
    raw = cfg.get("circuits", {}).get(circuit_key)
    defaults = cfg.get("defaults", {})
    if raw is None:
        raw = defaults
    return CircuitConfig(
        key=circuit_key,
        display_name=raw.get("display_name", circuit_key.title()),
        qualifying_importance=float(raw.get("qualifying_importance", defaults["qualifying_importance"])),
        overtake_difficulty=float(raw.get("overtake_difficulty", defaults["overtake_difficulty"])),
        sc_probability=float(raw.get("sc_probability", defaults["sc_probability"])),
        vsc_probability=float(raw.get("vsc_probability", defaults["vsc_probability"])),
        tyre_deg=float(raw.get("tyre_deg", defaults["tyre_deg"])),
        pit_loss_seconds=float(raw.get("pit_loss_seconds", defaults["pit_loss_seconds"])),
        wet_chaos_multiplier=float(raw.get("wet_chaos_multiplier", defaults["wet_chaos_multiplier"])),
        resurfacing_year=int(raw.get("resurfacing_year", defaults["resurfacing_year"])),
        drs_change_year=int(raw.get("drs_change_year", defaults["drs_change_year"])),
    )


# ---------------------------------------------------------------------------
# Regulatory regime-switch sample weighting
# ---------------------------------------------------------------------------


def regulatory_decay_weights(
    historical_years: Sequence[int],
    target_year: int,
    resets: Iterable[dict],
    floor: float = 0.05,
) -> np.ndarray:
    """Compute multiplicative sample weights that down-weight pre-reset data.

    For each historical year H and target year T, look at every reset year R
    in the half-open interval (H, T]. Each such reset contributes its
    severity to a cumulative decay penalty: weight = exp(-sum(severities)).
    Bounded below by `floor` so we never fully forget a season.
    """
    resets_list = sorted(resets, key=lambda r: r["year"])
    weights = np.empty(len(historical_years), dtype=float)
    for i, h in enumerate(historical_years):
        penalty = 0.0
        for r in resets_list:
            ry = int(r["year"])
            if h < ry <= target_year:
                penalty += float(r.get("severity", 0.0))
        weights[i] = max(floor, math.exp(-penalty))
    return weights


# ---------------------------------------------------------------------------
# Mock Ergast/FastF1 generator
# ---------------------------------------------------------------------------


DEFAULT_TEAMS = [
    ("RBR", 1.00),
    ("MCL", 0.97),
    ("FER", 0.95),
    ("MER", 0.93),
    ("AST", 0.85),
    ("ALP", 0.78),
    ("WIL", 0.74),
    ("RB",  0.72),
    ("HAA", 0.70),
    ("SAU", 0.66),
]


DEFAULT_DRIVERS = [
    ("VER", "RBR", 0.96),
    ("LAW", "RBR", 0.78),
    ("NOR", "MCL", 0.92),
    ("PIA", "MCL", 0.90),
    ("LEC", "FER", 0.91),
    ("HAM", "FER", 0.88),
    ("RUS", "MER", 0.87),
    ("ANT", "MER", 0.79),
    ("ALO", "AST", 0.86),
    ("STR", "AST", 0.74),
    ("GAS", "ALP", 0.82),
    ("DOO", "ALP", 0.72),
    ("ALB", "WIL", 0.81),
    ("SAI", "WIL", 0.85),
    ("TSU", "RB",  0.79),
    ("HAD", "RB",  0.71),
    ("OCO", "HAA", 0.80),
    ("BEA", "HAA", 0.73),
    ("HUL", "SAU", 0.77),
    ("BOR", "SAU", 0.68),
]


CIRCUIT_ROTATION = [
    "bahrain",
    "monza",
    "silverstone",
    "spa",
    "monaco",
    "suzuka",
]


def _weather_for(rng: np.random.Generator, circuit_key: str) -> dict:
    """Return a plausible weather record.

    Monaco is on the Mediterranean in late May - mostly dry but the rain
    tail is meaningful (Hamilton 2008, Verstappen 2022). Silverstone/Spa
    skew wetter; Bahrain night race skews dry/cool.
    """
    rain_priors = {
        "monaco": 0.22,
        "silverstone": 0.30,
        "spa": 0.35,
        "suzuka": 0.25,
        "monza": 0.12,
        "bahrain": 0.04,
    }
    rain_p = rain_priors.get(circuit_key, 0.18)
    is_wet = rng.random() < rain_p
    if is_wet:
        regime = "WET" if rng.random() < 0.55 else "VARIABLE"
    else:
        regime = "DRY"
    track_temp_base = {
        "bahrain": 30.0,
        "monza": 38.0,
        "silverstone": 28.0,
        "spa": 26.0,
        "monaco": 34.0,
        "suzuka": 27.0,
    }.get(circuit_key, 30.0)
    track_temp = float(track_temp_base + rng.normal(0, 4) - (8 if is_wet else 0))
    ambient = float(track_temp - 8 + rng.normal(0, 1.5))
    return {
        "weather_regime": regime,
        "ambient_temp_c": ambient,
        "track_temp_c": track_temp,
        "rain_probability": float(min(1.0, max(0.0, rain_p + rng.normal(0, 0.05) + (0.4 if is_wet else 0)))),
    }


def generate_mock_history(
    seed: int = 7,
    seasons: Sequence[int] = (2021, 2022, 2023, 2024, 2025),
    circuits: Sequence[str] = CIRCUIT_ROTATION,
    drivers: Sequence[tuple] = DEFAULT_DRIVERS,
    teams: Sequence[tuple] = DEFAULT_TEAMS,
) -> pd.DataFrame:
    """Synthesize Ergast/FastF1-shaped race history.

    Each driver has a latent skill in [0, 1]; each team a latent pace.
    A race is simulated as: pace_score = skill + car_pace + noise, with
    wet weather amplifying noise (driver skill matters more in mixed
    conditions). Grid penalties are randomly applied. DNFs are sampled
    with a circuit-dependent rate.
    """
    rng = np.random.default_rng(seed)
    team_pace = {code: pace for code, pace in teams}
    rows: list[dict] = []
    for year_idx, year in enumerate(seasons):
        # car pace drifts year-over-year (development war + regulation effects)
        yearly_team_pace = {
            code: max(0.30, base + rng.normal(0, 0.04) + 0.01 * year_idx)
            for code, base in team_pace.items()
        }
        for round_idx, ckey in enumerate(circuits, start=1):
            weather = _weather_for(rng, ckey)
            wet_amp = 1.0 + (0.6 if weather["weather_regime"] == "WET" else 0.2 if weather["weather_regime"] == "VARIABLE" else 0.0)

            # qualifying: skill + car + small noise (no wet amp - usually dry-ish prep lap)
            qual_scores = []
            for drv, team, skill in drivers:
                car = yearly_team_pace[team]
                qual_scores.append((drv, team, skill, skill * 0.45 + car * 0.55 + rng.normal(0, 0.04)))
            qual_scores.sort(key=lambda x: -x[3])
            qual_pos = {row[0]: i + 1 for i, row in enumerate(qual_scores)}

            # grid penalty: 10% of grid takes one each weekend on average
            grid_pos = dict(qual_pos)
            for drv in list(grid_pos.keys()):
                if rng.random() < 0.05:
                    grid_pos[drv] = min(20, grid_pos[drv] + int(rng.integers(3, 11)))
            # re-rank to dense 1..20
            sorted_drivers = sorted(grid_pos.items(), key=lambda kv: kv[1])
            grid_pos = {drv: i + 1 for i, (drv, _) in enumerate(sorted_drivers)}

            # race: pace + start-position stickiness + DNF
            race_scores = []
            for drv, team, skill in drivers:
                car = yearly_team_pace[team]
                base = skill * 0.55 + car * 0.45
                noise = rng.normal(0, 0.06 * wet_amp)
                # tighter tracks give more weight to grid pos
                grid_drag = (grid_pos[drv] - 10.5) * 0.012
                score = base + noise - grid_drag
                race_scores.append((drv, team, score))
            race_scores.sort(key=lambda x: -x[2])
            finish_pos = {row[0]: i + 1 for i, row in enumerate(race_scores)}

            # DNFs: ~12% baseline, +6% at high-deg tracks, +8% in wet
            dnf_rate = 0.12 + (0.06 if ckey in ("bahrain", "silverstone") else 0.0) + (0.08 if weather["weather_regime"] == "WET" else 0.0)
            dnf_flags = {drv: bool(rng.random() < dnf_rate * (1.0 + 0.04 * (finish_pos[drv] - 10))) for drv in finish_pos}

            race_date = pd.Timestamp(year=year, month=3, day=1) + pd.Timedelta(days=30 * round_idx)
            for drv, team, skill in drivers:
                rows.append({
                    "year": year,
                    "round": round_idx,
                    "race_date": race_date,
                    "circuit_key": ckey,
                    "driver": drv,
                    "constructor": team,
                    "driver_skill_truth": skill,  # only used by tests, not features
                    "qual_pos": qual_pos[drv],
                    "grid_pos": grid_pos[drv],
                    "finish_pos": finish_pos[drv] if not dnf_flags[drv] else 20,
                    "dnf": dnf_flags[drv],
                    **weather,
                })
    df = pd.DataFrame(rows).sort_values(["race_date", "circuit_key", "finish_pos"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def _ema_by_group(df: pd.DataFrame, group_col: str, value_col: str, halflife: float) -> pd.Series:
    """Exponentially-weighted mean of `value_col` within each `group_col`,
    leak-safe: the value at row i uses only rows < i (i.e. .shift(1))."""
    return (
        df.groupby(group_col, sort=False)[value_col]
        .transform(lambda s: s.shift(1).ewm(halflife=halflife, adjust=False).mean())
    )


def _teammate_h2h(df: pd.DataFrame) -> pd.Series:
    """Rolling head-to-head: at each race, fraction of prior shared races in
    which this driver beat their current teammate. NaN if no prior data.

    This is a strong signal of intra-team form independent of car pace.
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for (year, rnd, team), group in df.groupby(["year", "round", "constructor"], sort=False):
        if len(group) != 2:
            continue
        a, b = group.index.tolist()
        drv_a = df.at[a, "driver"]
        drv_b = df.at[b, "driver"]
        race_date = df.at[a, "race_date"]
        # find prior races where this exact pairing existed
        prior = df[
            (df["race_date"] < race_date)
            & (df["constructor"] == team)
            & (df["driver"].isin([drv_a, drv_b]))
        ]
        # pair by (year, round)
        pair_keys = (
            prior.groupby(["year", "round"])["driver"]
            .nunique()
            .pipe(lambda s: s[s == 2].index)
        )
        if len(pair_keys) == 0:
            out.at[a] = 0.5
            out.at[b] = 0.5
            continue
        wins_a = 0
        wins_b = 0
        for yk, rk in pair_keys:
            sub = prior[(prior["year"] == yk) & (prior["round"] == rk)]
            pa = sub.loc[sub["driver"] == drv_a, "finish_pos"].iloc[0]
            pb = sub.loc[sub["driver"] == drv_b, "finish_pos"].iloc[0]
            if pa < pb:
                wins_a += 1
            elif pb < pa:
                wins_b += 1
        total = wins_a + wins_b
        if total == 0:
            out.at[a] = 0.5
            out.at[b] = 0.5
        else:
            out.at[a] = wins_a / total
            out.at[b] = wins_b / total
    return out


def engineer_features(history: pd.DataFrame, circuits_cfg: dict) -> pd.DataFrame:
    """Attach all model features to the history frame.

    Adds (per row): ema_finish_3, ema_finish_8, ema_qual_5, team_momentum_5,
    teammate_h2h, regime_is_wet, regime_is_variable, rain_probability,
    track_temp_c, ambient_temp_c, qual_importance, overtake_difficulty,
    tyre_deg, sc_probability, vsc_probability, wet_chaos_multiplier,
    qual_pos, grid_pos, grid_penalty, years_since_resurfacing,
    years_since_drs_change.
    """
    df = history.sort_values(["race_date", "circuit_key"]).reset_index(drop=True).copy()

    df["ema_finish_3"] = _ema_by_group(df, "driver", "finish_pos", halflife=3.0)
    df["ema_finish_8"] = _ema_by_group(df, "driver", "finish_pos", halflife=8.0)
    df["ema_qual_5"]   = _ema_by_group(df, "driver", "qual_pos",   halflife=5.0)
    df["team_momentum_5"] = _ema_by_group(df, "constructor", "finish_pos", halflife=5.0)

    df["teammate_h2h"] = _teammate_h2h(df)

    # rookie / first-race fallbacks
    df["ema_finish_3"] = df["ema_finish_3"].fillna(15.0)
    df["ema_finish_8"] = df["ema_finish_8"].fillna(15.0)
    df["ema_qual_5"]   = df["ema_qual_5"].fillna(15.0)
    df["team_momentum_5"] = df["team_momentum_5"].fillna(12.0)
    df["teammate_h2h"] = df["teammate_h2h"].fillna(0.5)

    df["regime_is_wet"] = (df["weather_regime"] == "WET").astype(int)
    df["regime_is_variable"] = (df["weather_regime"] == "VARIABLE").astype(int)

    # circuit-level attributes broadcast onto each row
    def _attr(ckey: str, field: str):
        return getattr(get_circuit(circuits_cfg, ckey), field)

    df["qual_importance"]      = df["circuit_key"].map(lambda c: _attr(c, "qualifying_importance"))
    df["overtake_difficulty"]  = df["circuit_key"].map(lambda c: _attr(c, "overtake_difficulty"))
    df["tyre_deg"]             = df["circuit_key"].map(lambda c: _attr(c, "tyre_deg"))
    df["sc_probability"]       = df["circuit_key"].map(lambda c: _attr(c, "sc_probability"))
    df["vsc_probability"]      = df["circuit_key"].map(lambda c: _attr(c, "vsc_probability"))
    df["wet_chaos_multiplier"] = df["circuit_key"].map(lambda c: _attr(c, "wet_chaos_multiplier"))

    df["years_since_resurfacing"] = df["year"] - df["circuit_key"].map(lambda c: _attr(c, "resurfacing_year"))
    df["years_since_drs_change"]  = df["year"] - df["circuit_key"].map(lambda c: _attr(c, "drs_change_year"))

    df["grid_penalty"] = (df["grid_pos"] - df["qual_pos"]).clip(lower=0)
    return df


FEATURE_COLUMNS: list[str] = [
    "qual_pos",
    "grid_pos",
    "grid_penalty",
    "ema_finish_3",
    "ema_finish_8",
    "ema_qual_5",
    "team_momentum_5",
    "teammate_h2h",
    "regime_is_wet",
    "regime_is_variable",
    "rain_probability",
    "track_temp_c",
    "ambient_temp_c",
    "qual_importance",
    "overtake_difficulty",
    "tyre_deg",
    "sc_probability",
    "vsc_probability",
    "wet_chaos_multiplier",
    "years_since_resurfacing",
    "years_since_drs_change",
]


def build_prediction_frame(
    target_year: int,
    target_round: int,
    target_circuit_key: str,
    qual_results: dict,
    weather: dict,
    history: pd.DataFrame,
    circuits_cfg: dict,
) -> pd.DataFrame:
    """Build a feature frame for a future race.

    qual_results maps driver code -> {"qual_pos": int, "grid_pos": int,
    "constructor": str}.
    weather is a dict with keys matching the mock generator output.
    history is the engineered history dataframe used to extract latest-EMA
    values per driver/team.
    """
    eng = engineer_features(history, circuits_cfg)

    # latest known EMA per driver/team using the most recent prior race
    latest_per_driver = (
        eng.sort_values("race_date").groupby("driver").tail(1)
        .set_index("driver")[["ema_finish_3", "ema_finish_8", "ema_qual_5", "teammate_h2h"]]
    )
    latest_per_team = (
        eng.sort_values("race_date").groupby("constructor").tail(1)
        .set_index("constructor")[["team_momentum_5"]]
    )

    cc = get_circuit(circuits_cfg, target_circuit_key)
    race_date = pd.Timestamp(year=target_year, month=3, day=1) + pd.Timedelta(days=30 * target_round)

    rows = []
    for drv, info in qual_results.items():
        team = info["constructor"]
        rows.append({
            "year": target_year,
            "round": target_round,
            "race_date": race_date,
            "circuit_key": target_circuit_key,
            "driver": drv,
            "constructor": team,
            "qual_pos": info["qual_pos"],
            "grid_pos": info["grid_pos"],
            "grid_penalty": max(0, info["grid_pos"] - info["qual_pos"]),
            "ema_finish_3": latest_per_driver.at[drv, "ema_finish_3"] if drv in latest_per_driver.index else 15.0,
            "ema_finish_8": latest_per_driver.at[drv, "ema_finish_8"] if drv in latest_per_driver.index else 15.0,
            "ema_qual_5":   latest_per_driver.at[drv, "ema_qual_5"]   if drv in latest_per_driver.index else 15.0,
            "teammate_h2h": latest_per_driver.at[drv, "teammate_h2h"] if drv in latest_per_driver.index else 0.5,
            "team_momentum_5": latest_per_team.at[team, "team_momentum_5"] if team in latest_per_team.index else 12.0,
            "regime_is_wet":     1 if weather["weather_regime"] == "WET" else 0,
            "regime_is_variable": 1 if weather["weather_regime"] == "VARIABLE" else 0,
            "rain_probability": float(weather["rain_probability"]),
            "track_temp_c":    float(weather["track_temp_c"]),
            "ambient_temp_c":  float(weather["ambient_temp_c"]),
            "qual_importance":      cc.qualifying_importance,
            "overtake_difficulty":  cc.overtake_difficulty,
            "tyre_deg":             cc.tyre_deg,
            "sc_probability":       cc.sc_probability,
            "vsc_probability":      cc.vsc_probability,
            "wet_chaos_multiplier": cc.wet_chaos_multiplier,
            "years_since_resurfacing": target_year - cc.resurfacing_year,
            "years_since_drs_change":  target_year - cc.drs_change_year,
        })
    return pd.DataFrame(rows)
