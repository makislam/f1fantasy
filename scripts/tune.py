"""4-way config comparison against the backtest harness. Small + fast."""
from __future__ import annotations
import logging, warnings, sys
from pathlib import Path

warnings.filterwarnings("ignore")
for n in ("fastf1", "core", "req", "_api", "logger"):
    logging.getLogger(n).setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src.backtest import BacktestConfig, backtest_races, summarize
from src.data_processor import load_circuit_config
from src.fastf1_loader import load_real_history
from src.model import F1RankerConfig


def make_val_keys(history):
    keys = []
    last_2025 = sorted(
        history[history["year"] == 2025][["round", "circuit_key"]].drop_duplicates()
        .itertuples(index=False),
        key=lambda r: r.round,
    )[-4:]
    for r in last_2025:
        keys.append((2025, r.round, r.circuit_key))
    for r in sorted(
        history[history["year"] == 2026][["round", "circuit_key"]].drop_duplicates()
        .itertuples(index=False),
        key=lambda r: r.round,
    ):
        keys.append((2026, r.round, r.circuit_key))
    return keys


def composite(agg: dict) -> float:
    return agg["avg_spearman"] + 0.3 * agg["avg_ndcg@3"] - 0.10 * agg["avg_mae_pos"]


CANDIDATES = {
    "baseline":          dict(gpb=0.4, n=400, lr=0.05, leaves=31, mdil=8),
    "no_grid_penalty":   dict(gpb=0.0, n=400, lr=0.05, leaves=31, mdil=8),
    "high_grid_penalty": dict(gpb=0.8, n=400, lr=0.05, leaves=31, mdil=8),
    "shallow_more_trees":dict(gpb=0.2, n=400, lr=0.04, leaves=15, mdil=4),
}


def main():
    cfg = load_circuit_config("config/circuits.yaml")
    hist = load_real_history([2023, 2024, 2025, 2026], cache_dir="./fastf1_cache")
    val_keys = make_val_keys(hist)
    print(f"Backtesting {len(val_keys)} races over {len(CANDIDATES)} configs", flush=True)

    rows = []
    for name, p in CANDIDATES.items():
        bc = BacktestConfig(
            grid_penalty_bonus=p["gpb"],
            ranker=F1RankerConfig(
                n_estimators=p["n"],
                learning_rate=p["lr"],
                num_leaves=p["leaves"],
                min_data_in_leaf=p["mdil"],
            ),
        )
        summary, _ = backtest_races(hist, cfg, val_keys, bc)
        agg = summarize(summary)
        agg["config"] = name
        agg["composite"] = composite(agg)
        for k, v in p.items():
            agg[k] = v
        rows.append(agg)
        print(
            f"  {name:<22} spear={agg['avg_spearman']:.3f}  mae={agg['avg_mae_pos']:.2f}  "
            f"top1={agg['top1_hit_rate']:.2f}  composite={agg['composite']:.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows).sort_values("composite", ascending=False).reset_index(drop=True)
    cols = ["config", "composite", "avg_spearman", "avg_ndcg@3", "top1_hit_rate",
            "avg_top3_hits", "avg_mae_pos", "gpb", "n", "lr", "leaves", "mdil"]
    print("\n=== Ranked configs ===", flush=True)
    print(df[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
