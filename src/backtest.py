"""Backtest harness: score the predictor against real race results.

For each held-out race we (a) train the ranker on every race strictly
before it, (b) build the prediction frame from the *actual* qualifying
that took place that weekend, (c) run the Monte Carlo, and (d) compare
predicted vs actual finish order.

Metrics reported per race:
  * spearman   - correlation of predicted score vs negative actual finish
  * ndcg_at_3  - quality of the predicted top-3
  * top1_hit   - 1 if predicted winner actually won, else 0
  * top3_hits  - intersection size of predicted top-3 and actual top-3
  * mae_pos    - mean abs error in predicted finish vs actual (DNFs = 20)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from .data_processor import (
    FEATURE_COLUMNS,
    build_prediction_frame,
    engineer_features,
    get_circuit,
    regulatory_decay_weights,
)
from .model import F1Ranker, F1RankerConfig, MonteCarloSimulator, build_relevance_labels
from .train_evaluate import _group_sizes


@dataclass
class BacktestConfig:
    """All tunable knobs in one place."""
    grid_penalty_bonus: float = 0.0
    ranker: F1RankerConfig = field(default_factory=F1RankerConfig)
    mc_n_sims: int = 4000
    mc_seed: int = 1234
    ema_halflives: tuple[float, float, float, float] = (3.0, 8.0, 5.0, 5.0)  # f3, f8, q5, team5
    decay_floor: float = 0.05


def _race_actuals(race_df: pd.DataFrame) -> pd.DataFrame:
    """Compact view of actual race outcome for one race."""
    return race_df[["driver", "constructor", "qual_pos", "grid_pos", "finish_pos", "dnf"]].copy()


def _quali_from_history(race_df: pd.DataFrame) -> dict:
    """Build the qualifying dict expected by build_prediction_frame from a
    historical race row (uses real qual_pos + grid_pos that were recorded)."""
    out = {}
    for _, row in race_df.iterrows():
        out[str(row["driver"])] = {
            "qual_pos": int(row["qual_pos"]),
            "grid_pos": int(row["grid_pos"]),
            "constructor": str(row["constructor"]),
        }
    return out


def _weather_from_history(race_df: pd.DataFrame) -> dict:
    r = race_df.iloc[0]
    return {
        "weather_regime": str(r["weather_regime"]),
        "ambient_temp_c": float(r["ambient_temp_c"]),
        "track_temp_c":  float(r["track_temp_c"]),
        "rain_probability": float(r["rain_probability"]),
    }


def backtest_one_race(
    history: pd.DataFrame,
    circuits_cfg: dict,
    target_year: int,
    target_round: int,
    target_circuit_key: str,
    bc: BacktestConfig,
) -> dict:
    """Run a single walk-forward backtest. Returns metrics + the merged
    predicted-vs-actual frame for inspection."""
    target_mask = (history["year"] == target_year) & (history["round"] == target_round)
    train = history.loc[~target_mask].sort_values("race_date").reset_index(drop=True)
    target = history.loc[target_mask].sort_values("finish_pos").reset_index(drop=True)
    if len(target) == 0:
        return {"error": f"no rows for {target_year} R{target_round}"}

    feats = engineer_features(train, circuits_cfg)
    y = build_relevance_labels(
        feats["finish_pos"].to_numpy(),
        feats["grid_pos"].to_numpy(),
        feats["qual_pos"].to_numpy(),
        feats["dnf"].to_numpy().astype(bool),
        grid_penalty_bonus=bc.grid_penalty_bonus,
    )
    w = regulatory_decay_weights(
        feats["year"].to_numpy(),
        target_year=target_year,
        resets=circuits_cfg.get("regulation_resets", []),
        floor=bc.decay_floor,
    )
    ranker = F1Ranker(bc.ranker).fit(
        feats[FEATURE_COLUMNS], y, group=_group_sizes(feats), sample_weight=w
    )

    quali = _quali_from_history(target)
    weather = _weather_from_history(target)
    pred_frame = build_prediction_frame(
        target_year, target_round, target_circuit_key,
        quali, weather, train, circuits_cfg,
    )
    scores = ranker.predict(pred_frame[FEATURE_COLUMNS])

    cc = get_circuit(circuits_cfg, target_circuit_key)
    sim = MonteCarloSimulator(seed=bc.mc_seed).run(
        scores=scores,
        drivers=pred_frame["driver"].tolist(),
        grid_positions=pred_frame["grid_pos"].to_numpy(),
        circuit=cc,
        weather=weather,
        n_sims=bc.mc_n_sims,
    )
    pred_df = sim.to_frame(extra={
        "grid_pos": pred_frame["grid_pos"].tolist(),
        "qual_pos": pred_frame["qual_pos"].tolist(),
        "constructor": pred_frame["constructor"].tolist(),
        "score": scores,
    })
    pred_df["predicted_finish_rank"] = np.arange(1, len(pred_df) + 1)

    actual = _race_actuals(target).rename(columns={
        "qual_pos": "actual_qual",
        "grid_pos": "actual_grid",
        "finish_pos": "actual_finish",
    })
    merged = pred_df.merge(actual[["driver", "actual_finish", "dnf"]], on="driver", how="left")

    # drivers in actual but not predicted (rare) - skip
    sub = merged.dropna(subset=["actual_finish"]).copy()
    sub["actual_finish_int"] = sub["actual_finish"].astype(int)

    # Spearman: higher score should mean lower actual finish position
    if sub["score"].nunique() > 1 and sub["actual_finish_int"].nunique() > 1:
        rho, _ = spearmanr(sub["score"], -sub["actual_finish_int"])
    else:
        rho = float("nan")

    # NDCG@3 using gain = max(0, N - actual_finish)
    N = len(sub)
    actual_gain = np.clip(N - sub["actual_finish_int"].to_numpy(), 0, None)
    ndcg3 = ndcg_score([actual_gain], [sub["score"].to_numpy()], k=3)

    # top-1 / top-3 hit
    pred_top3 = sub.sort_values("predicted_finish_rank").head(3)["driver"].tolist()
    actual_top3 = sub.sort_values("actual_finish_int").head(3)["driver"].tolist()
    top1_hit = int(pred_top3[0] == actual_top3[0]) if pred_top3 and actual_top3 else 0
    top3_hits = len(set(pred_top3) & set(actual_top3))

    # MAE on predicted finish rank vs actual finish position
    mae = float((sub["predicted_finish_rank"] - sub["actual_finish_int"]).abs().mean())

    return {
        "year": target_year,
        "round": target_round,
        "circuit": target_circuit_key,
        "n_drivers": int(N),
        "spearman": float(rho) if rho == rho else float("nan"),
        "ndcg@3": float(ndcg3),
        "top1_hit": top1_hit,
        "top3_hits": int(top3_hits),
        "mae_pos": mae,
        "details": sub.sort_values("predicted_finish_rank")[
            ["driver", "constructor", "grid_pos", "predicted_finish_rank",
             "actual_finish_int", "win_prob", "podium_prob"]
        ].reset_index(drop=True),
    }


def backtest_races(
    history: pd.DataFrame,
    circuits_cfg: dict,
    races: Iterable[tuple[int, int, str]],
    bc: BacktestConfig,
) -> tuple[pd.DataFrame, dict[tuple[int, int], pd.DataFrame]]:
    """Run backtests for an iterable of (year, round, circuit_key). Returns
    (summary_dataframe, {(year, round): per-race detail frame})."""
    rows = []
    details = {}
    for (year, rnd, ckey) in races:
        r = backtest_one_race(history, circuits_cfg, year, rnd, ckey, bc)
        if "error" in r:
            continue
        details[(year, rnd)] = r.pop("details")
        rows.append(r)
    return pd.DataFrame(rows), details


def summarize(summary_df: pd.DataFrame) -> dict:
    """Aggregate metrics across the backtest set."""
    return {
        "races": int(len(summary_df)),
        "avg_spearman": float(summary_df["spearman"].mean()),
        "avg_ndcg@3": float(summary_df["ndcg@3"].mean()),
        "top1_hit_rate": float(summary_df["top1_hit"].mean()),
        "avg_top3_hits": float(summary_df["top3_hits"].mean()),
        "avg_mae_pos": float(summary_df["mae_pos"].mean()),
    }
