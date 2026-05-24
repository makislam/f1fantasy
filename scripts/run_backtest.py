"""Run the backtest across the 2026 races we have, plus late 2025 races
for more validation signal. Prints a per-race comparison table."""
from __future__ import annotations
import logging, warnings, sys
from pathlib import Path

warnings.filterwarnings("ignore")
for n in ("fastf1", "core", "req", "_api", "logger"):
    logging.getLogger(n).setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest import BacktestConfig, backtest_races, summarize
from src.data_processor import load_circuit_config
from src.fastf1_loader import load_real_history, LOCATION_TO_CIRCUIT_KEY, _slugify


def main():
    cfg = load_circuit_config("config/circuits.yaml")
    history = load_real_history([2023, 2024, 2025, 2026], cache_dir="./fastf1_cache")

    # pick validation races: all 2026 rounds + last 4 of 2025
    val_keys = []
    last_2025 = sorted(
        history[history["year"] == 2025][["round", "circuit_key"]].drop_duplicates()
        .itertuples(index=False),
        key=lambda r: r.round,
    )[-4:]
    for r in last_2025:
        val_keys.append((2025, r.round, r.circuit_key))
    for r in sorted(
        history[history["year"] == 2026][["round", "circuit_key"]].drop_duplicates()
        .itertuples(index=False),
        key=lambda r: r.round,
    ):
        val_keys.append((2026, r.round, r.circuit_key))

    bc = BacktestConfig()  # current defaults
    summary, _ = backtest_races(history, cfg, val_keys, bc)
    print("\n=== Backtest (baseline config) ===")
    print(summary[["year", "round", "circuit", "spearman", "ndcg@3", "top1_hit", "top3_hits", "mae_pos"]]
          .to_string(index=False))
    print("\nAggregate:", summarize(summary))


if __name__ == "__main__":
    main()
