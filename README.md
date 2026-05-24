# f1fantasy

End-to-end ML pipeline for predicting Formula 1 Grand Prix outcomes and recommending optimal F1 Fantasy lineups.

Uses real race data from [FastF1](https://github.com/theOehrly/Fast-F1), a LightGBM `lambdarank` ranker, a Plackett-Luce Monte Carlo simulator, and a brute-force lineup optimizer. Validated end-to-end against actual 2025-2026 race results.

## What it does

- **Predicts** the finishing distribution for any Grand Prix (per-driver win / podium / top-5 / points probabilities) from 10,000 Monte Carlo simulations.
- **Weighs current-day form** via short-horizon EMAs of qualifying and race position, teammate head-to-head, and constructor momentum. Down-weights pre-regulation-reset historical data automatically.
- **Incorporates upgrade-package news**: edit `config/upgrades.yaml` with structured entries (team, pace_delta_seconds, confidence, source) and the predictor biases each affected driver's score before the Monte Carlo.
- **Picks your F1 Fantasy lineup**: official 2026 scoring (5 drivers + 2 constructors, $110M budget) computed per Monte Carlo sample, then brute-force optimized over all ~850k valid lineups for max Expected Fantasy Points (EFP).

## File layout

```
config/
  circuits.yaml          per-circuit coefficients (Monaco, Monza, Spa, ...)
  upgrades.yaml          team upgrade packages (curated from news)
  fantasy_rules.yaml     official F1 Fantasy scoring + budget rules
  fantasy_prices.yaml    current driver / constructor prices

src/
  data_processor.py      feature engineering + mock-data fallback
  fastf1_loader.py       real race / quali / weather ingest, active-grid filter
  model.py               LightGBM lambdarank + Monte Carlo simulator
  upgrades.py            upgrade YAML loader + score-boost math
  fantasy.py             EFP scoring + lineup optimizer
  backtest.py            walk-forward backtest harness
  train_evaluate.py      training, CV, end-to-end CLI

scripts/
  run_backtest.py        baseline backtest run
  tune.py                hyperparameter compare

tests/
  test_pipeline.py       32 unit + integration tests
```

## Quick start

```bash
pip install numpy pandas scikit-learn lightgbm pyyaml pytest fastf1

# Run end-to-end Monaco 2026 prediction with real data + fantasy optimizer
python -m src.train_evaluate \
    --data-source fastf1 \
    --circuit monaco --year 2026 --round 6 \
    --sims 10000

# Run with mock data (no network, no FastF1 dependency)
python -m src.train_evaluate --circuit monaco --year 2026 --round 6 --sims 10000

# Tests
python -m pytest tests/
```

### Useful CLI flags

| Flag | Default | What it does |
|------|---------|--------------|
| `--data-source` | `mock` | `mock` = synthetic; `fastf1` = real Ergast/FastF1 |
| `--years` | `2023 2024 2025 2026` | Training years (FastF1 mode) |
| `--circuit` | `monaco` | Circuit key from `config/circuits.yaml` |
| `--year`, `--round` | `2026`, `6` | Target race |
| `--sims` | `10000` | Monte Carlo sims |
| `--scenario-seed` | `99` | Seed for synthesized qualifying when actual not available |
| `--upgrades-config` | `config/upgrades.yaml` | Path; empty string disables |
| `--fantasy-prices` | `config/fantasy_prices.yaml` | Edit before each weekend |
| `--ignore-actual-quali` | off | Force form-based quali synth even if FastF1 has the real session |
| `--no-cv` | off | Skip the 3-fold time-series CV step |

## How the predictor works

1. **History ingest** — `load_real_history(years)` pulls Q+R sessions from FastF1 (cached locally in `fastf1_cache/`). Schema matches the synthetic generator so the rest of the pipeline doesn't change with the data source.
2. **Feature engineering** — per-driver EMAs (3, 5, 8-race halflives), teammate head-to-head, constructor momentum, weather encoding, circuit-broadcast features (qualifying_importance, overtake_difficulty, etc.).
3. **Regulatory decay** — sample weights `exp(-Σ severity)` for resets between training year and target year, floored at 0.05.
4. **Ranker** — LightGBM `lambdarank` over races (one query group per race), label = `(20 − finish_pos)`. Grid-penalty bonus configurable.
5. **Upgrade adjustments** — applicable entries in `upgrades.yaml` are converted to additive boosts in normalized score space: `boost = -pace_delta × confidence × SCORE_PER_SECOND`.
6. **Monte Carlo** — Plackett-Luce sampling via Gumbel-max with circuit/weather-dependent temperature, grid-stickiness from `overtake_difficulty`, SC/VSC event sampling, DNF sampling. Returns full sample matrices when `keep_samples=True`.

## Validation

3-fold walk-forward CV on real 2023-2026 data: NDCG@3 ≈ 0.88, Spearman ≈ 0.65. Backtest on 8 held-out races (late 2025 + 2026 R1-R4): avg Spearman 0.63, top-1 hit rate 5/8 (62.5%), MAE 3.87 positions.

## F1 Fantasy optimizer

`src/fantasy.py` scores every Monte Carlo sample using the rules in `fantasy_rules.yaml`:

- Qualifying points (P1=10, P2=9, ... P10=1)
- Race points (P1=25, P2=18, ... P10=1)
- Fastest lap +5 (sampled uniformly among top-5 finishers per sample)
- Beat-teammate quali +2, race +3
- Positions gained ±1 per place
- DNF / DSQ -20

EFP = mean over samples. The optimizer enumerates all (20C5 × 11C2) = ~850k lineups under the budget and returns the top-K by total EFP.

## Editing upgrades.yaml

When new upgrade news drops mid-week, add an entry:

```yaml
- team: "Mercedes"                # must match FastF1 TeamName exactly
  effective_from: "2026-06-07"    # YYYY-MM-DD or "<year> <circuit>"
  effective_until: null
  components: ["floor", "front wing"]
  pace_delta_seconds: -0.20       # negative = faster
  confidence: "high"              # low / medium / high
  circuit_specific: null          # or ["monaco", ...] to restrict
  source: "the-race.com 2026-06-05"
  notes: "Confirmed in FP1 long-run"
```

Pace deltas are estimates — real telemetry isn't programmatic. Lean conservative; FP1 deltas usually shrink by race day.

## Editing fantasy_prices.yaml

Driver keys are FastF1 3-letter codes (`ANT`, `VER`, `NOR`...). Constructor keys are FastF1 TeamNames (`Mercedes`, `Red Bull Racing`, `Racing Bulls`...). Entries marked `[estimate]` are not from confirmed sources and should be verified against fantasy.formula1.com before committing your team.

## Caveats

- Pace deltas from upgrade news are press estimates, not telemetry. Directional, not precise.
- Synthesized qualifying uses the last 4 races' mean quali position + Gaussian noise. Once actual qualifying happens, `load_actual_quali` automatically replaces it.
- Random grid penalties in the upcoming-race synthesizer may demote a top driver by chance — try a few `--scenario-seed` values and see if the optimal lineup changes.
- Fastest lap is modeled as uniform-random among top-5 finishers per sample; in reality teams chase it strategically when track position permits.
