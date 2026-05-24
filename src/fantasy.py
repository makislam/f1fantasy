"""F1 Fantasy: turn simulator samples into expected points + optimal lineup.

Pipeline:
  1. Load rules from config/fantasy_rules.yaml and current prices from
     config/fantasy_prices.yaml.
  2. Given the SimulationResult with `keep_samples=True`, score every sim
     for every driver via the official scoring rules (qualifying, race,
     fastest lap, beat-teammate, positions gained, DNF).
  3. Mean over samples per driver -> Expected Fantasy Points (EFP).
  4. Constructor EFP = sum of its two drivers' EFPs (matches official rule;
     small constructor-specific structural bonuses are omitted).
  5. Brute-force enumerate (20 choose 5) x N_constructors combinations
     under the budget cap, return the top-K lineups by total EFP.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FantasyRules:
    budget_total: float
    n_drivers: int
    n_constructors: int
    qualifying_points: tuple[int, ...]
    race_points: tuple[int, ...]
    fastest_lap_bonus: int
    beat_teammate_quali_bonus: int
    beat_teammate_race_bonus: int
    positions_gained_per_place: int
    dnf_penalty: int
    dsq_penalty: int
    fastest_lap_probability_topN: int

    def q_pts(self, pos: int) -> int:
        if 1 <= pos < len(self.qualifying_points):
            return self.qualifying_points[pos]
        return 0

    def r_pts(self, pos: int) -> int:
        if 1 <= pos < len(self.race_points):
            return self.race_points[pos]
        return 0


def load_fantasy_rules(path: str | Path) -> FantasyRules:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return FantasyRules(
        budget_total=float(raw["budget_total"]),
        n_drivers=int(raw["n_drivers"]),
        n_constructors=int(raw["n_constructors"]),
        qualifying_points=tuple(int(x) for x in raw["qualifying_points"]),
        race_points=tuple(int(x) for x in raw["race_points"]),
        fastest_lap_bonus=int(raw["fastest_lap_bonus"]),
        beat_teammate_quali_bonus=int(raw["beat_teammate_quali_bonus"]),
        beat_teammate_race_bonus=int(raw["beat_teammate_race_bonus"]),
        positions_gained_per_place=int(raw["positions_gained_per_place"]),
        dnf_penalty=int(raw["dnf_penalty"]),
        dsq_penalty=int(raw["dsq_penalty"]),
        fastest_lap_probability_topN=int(raw["fastest_lap_probability_topN"]),
    )


def load_prices(path: str | Path) -> tuple[dict[str, float], dict[str, float], str]:
    """Return (driver_prices, constructor_prices, source_note)."""
    p = Path(path)
    if not p.exists():
        return {}, {}, ""
    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    drv = {str(k): float(v) for k, v in (raw.get("drivers") or {}).items()}
    con = {str(k): float(v) for k, v in (raw.get("constructors") or {}).items()}
    src = str(raw.get("source", ""))
    return drv, con, src


# ---------------------------------------------------------------------------
# Expected Fantasy Points from Monte Carlo samples
# ---------------------------------------------------------------------------


def _fastest_lap_assignment(finish_positions: np.ndarray, dnf_flags: np.ndarray,
                            top_n: int, rng: np.random.Generator) -> np.ndarray:
    """Return (n_sims, n_drivers) bool: who got FL in each sample.

    FL is sampled uniformly among the top-N finishers in that sample (it
    almost always goes to one of the top cars on fresh tyres).
    """
    n_sims, n = finish_positions.shape
    out = np.zeros((n_sims, n), dtype=bool)
    for s in range(n_sims):
        finish = finish_positions[s]
        dnfs = dnf_flags[s]
        candidates = np.where((finish <= top_n) & ~dnfs)[0]
        if len(candidates) == 0:
            continue
        winner = candidates[rng.integers(0, len(candidates))]
        out[s, winner] = True
    return out


def expected_points(
    sim_result,                              # SimulationResult with keep_samples=True
    qual_positions: np.ndarray,              # (n_drivers,) - same order as sim_result.drivers
    grid_positions: np.ndarray,
    teams: Sequence[str],
    rules: FantasyRules,
    seed: int = 4242,
) -> pd.DataFrame:
    """Return one row per driver with EFP breakdown."""
    if sim_result.finish_positions is None or sim_result.dnf_flags is None:
        raise RuntimeError("Pass keep_samples=True to MonteCarloSimulator.run().")
    finish = sim_result.finish_positions
    dnfs = sim_result.dnf_flags
    n_sims, n = finish.shape
    drivers = sim_result.drivers

    # ---- Quali points (deterministic - same every sample) -----------------
    qpts = np.array([rules.q_pts(int(q)) for q in qual_positions], dtype=float)

    # ---- Beat teammate quali (deterministic) ------------------------------
    btq = np.zeros(n, dtype=float)
    teams_arr = np.array(teams)
    for i in range(n):
        t = teams_arr[i]
        teammates = np.where((teams_arr == t) & (np.arange(n) != i))[0]
        if len(teammates) == 0:
            continue
        # in a 2-driver team there's one teammate; tie -> no bonus
        beat = all(qual_positions[i] < qual_positions[j] for j in teammates)
        if beat and qual_positions[i] != qual_positions[teammates[0]]:
            btq[i] = rules.beat_teammate_quali_bonus

    # ---- Race points (per sample) -----------------------------------------
    # LUT sized to cover the max finish position present (including DNF
    # sentinel like 20), so synthetic / small-grid tests don't index past end.
    lut_size = int(max(n + 2, finish.max() + 2))
    race_lut = np.array([rules.r_pts(p) for p in range(lut_size)], dtype=float)
    rpts_per_sample = race_lut[finish]                       # (n_sims, n)

    # ---- Positions gained (per sample, 0 if DNF) -------------------------
    gained = grid_positions[None, :] - finish                # (n_sims, n)
    gained_pts = gained * rules.positions_gained_per_place
    gained_pts = np.where(dnfs, 0.0, gained_pts)

    # ---- DNF penalty (per sample) -----------------------------------------
    dnf_pts = np.where(dnfs, rules.dnf_penalty, 0.0)

    # ---- Beat teammate race (per sample) ----------------------------------
    btr_per_sample = np.zeros((n_sims, n), dtype=float)
    # for each constructor with exactly 2 drivers in the field, mark winner
    team_to_idx: dict[str, list[int]] = {}
    for i, t in enumerate(teams):
        team_to_idx.setdefault(t, []).append(i)
    for t, idxs in team_to_idx.items():
        if len(idxs) != 2:
            continue
        a, b = idxs
        fa, fb = finish[:, a], finish[:, b]
        da, db = dnfs[:, a], dnfs[:, b]
        # only count when BOTH classified
        both_in = ~da & ~db
        a_beats = both_in & (fa < fb)
        b_beats = both_in & (fb < fa)
        btr_per_sample[a_beats, a] = rules.beat_teammate_race_bonus
        btr_per_sample[b_beats, b] = rules.beat_teammate_race_bonus

    # ---- Fastest lap (per sample) -----------------------------------------
    rng = np.random.default_rng(seed)
    fl_mask = _fastest_lap_assignment(finish, dnfs, rules.fastest_lap_probability_topN, rng)
    fl_eligible = fl_mask & (finish <= 10) & ~dnfs
    fl_pts = fl_eligible.astype(float) * rules.fastest_lap_bonus

    # ---- aggregate --------------------------------------------------------
    per_sample_total = rpts_per_sample + gained_pts + dnf_pts + btr_per_sample + fl_pts
    race_efp = per_sample_total.mean(axis=0)

    total_efp = qpts + btq + race_efp

    return pd.DataFrame({
        "driver": drivers,
        "team": teams,
        "qual_pts": qpts,
        "beat_teammate_quali_pts": btq,
        "race_pts_mean": rpts_per_sample.mean(axis=0),
        "positions_gained_pts_mean": gained_pts.mean(axis=0),
        "beat_teammate_race_pts_mean": btr_per_sample.mean(axis=0),
        "fastest_lap_pts_mean": fl_pts.mean(axis=0),
        "dnf_pts_mean": dnf_pts.mean(axis=0),
        "efp_total": total_efp,
    }).sort_values("efp_total", ascending=False).reset_index(drop=True)


def constructor_efp(driver_efp: pd.DataFrame) -> pd.DataFrame:
    """Constructor EFP = sum of its drivers' EFPs (official rule)."""
    return (
        driver_efp.groupby("team", sort=False)["efp_total"]
        .sum()
        .rename("efp_total")
        .reset_index()
        .sort_values("efp_total", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Lineup optimization
# ---------------------------------------------------------------------------


@dataclass
class Lineup:
    drivers: tuple[str, ...]
    constructors: tuple[str, ...]
    driver_efps: tuple[float, ...]
    constructor_efps: tuple[float, ...]
    driver_prices: tuple[float, ...]
    constructor_prices: tuple[float, ...]

    @property
    def total_cost(self) -> float:
        return float(sum(self.driver_prices) + sum(self.constructor_prices))

    @property
    def total_efp(self) -> float:
        return float(sum(self.driver_efps) + sum(self.constructor_efps))

    def value_per_dollar(self) -> float:
        return self.total_efp / max(self.total_cost, 1e-9)


def optimize_lineup(
    driver_efp: pd.DataFrame,
    constructor_efp_df: pd.DataFrame,
    driver_prices: dict[str, float],
    constructor_prices: dict[str, float],
    rules: FantasyRules,
    top_k: int = 5,
) -> tuple[list[Lineup], pd.DataFrame]:
    """Enumerate all valid lineups and return the top-K by EFP.

    Returns (top_k_lineups, full_table_top200).
    """
    # restrict to drivers/constructors for which we have BOTH price and EFP
    drv = (
        driver_efp.assign(price=driver_efp["driver"].map(driver_prices))
        .dropna(subset=["price"])
        .sort_values("efp_total", ascending=False)
        .reset_index(drop=True)
    )
    con = (
        constructor_efp_df.assign(price=constructor_efp_df["team"].map(constructor_prices))
        .dropna(subset=["price"])
        .sort_values("efp_total", ascending=False)
        .reset_index(drop=True)
    )
    if len(drv) < rules.n_drivers or len(con) < rules.n_constructors:
        return [], pd.DataFrame()

    drv_names = drv["driver"].tolist()
    drv_efps = drv["efp_total"].to_numpy()
    drv_prices = drv["price"].to_numpy()
    drv_idx = list(range(len(drv)))

    con_names = con["team"].tolist()
    con_efps = con["efp_total"].to_numpy()
    con_prices = con["price"].to_numpy()

    con_idx = list(range(len(con_names)))
    constructor_combos = list(itertools.combinations(con_idx, rules.n_constructors))

    results: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    for combo in itertools.combinations(drv_idx, rules.n_drivers):
        d_cost = float(drv_prices[list(combo)].sum())
        d_efp = float(drv_efps[list(combo)].sum())
        for c_combo in constructor_combos:
            c_cost = float(con_prices[list(c_combo)].sum())
            cost = d_cost + c_cost
            if cost > rules.budget_total:
                continue
            c_efp = float(con_efps[list(c_combo)].sum())
            results.append((d_efp + c_efp, combo, c_combo))

    if not results:
        return [], pd.DataFrame()

    results.sort(key=lambda x: -x[0])

    lineups: list[Lineup] = []
    rows = []
    for efp, combo, c_combo in results[:max(top_k, 200)]:
        drv_sel = [drv_names[i] for i in combo]
        drv_efp_sel = tuple(float(drv_efps[i]) for i in combo)
        drv_price_sel = tuple(float(drv_prices[i]) for i in combo)
        con_sel = [con_names[i] for i in c_combo]
        con_efp_sel = tuple(float(con_efps[i]) for i in c_combo)
        con_price_sel = tuple(float(con_prices[i]) for i in c_combo)
        lu = Lineup(
            drivers=tuple(drv_sel),
            constructors=tuple(con_sel),
            driver_efps=drv_efp_sel,
            constructor_efps=con_efp_sel,
            driver_prices=drv_price_sel,
            constructor_prices=con_price_sel,
        )
        if len(lineups) < top_k:
            lineups.append(lu)
        rows.append({
            "drivers": " ".join(drv_sel),
            "constructors": " | ".join(con_sel),
            "total_efp": lu.total_efp,
            "total_cost": lu.total_cost,
            "value_per_M": lu.value_per_dollar(),
        })
    full = pd.DataFrame(rows)
    return lineups, full


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_lineup(lu: Lineup, rank: int = 1, budget: float = 110.0) -> str:
    lines = [
        f"  #{rank}  Total EFP: {lu.total_efp:.1f}  |  Cost: ${lu.total_cost:.1f}M  /  ${budget:.0f}M  "
        f"|  EFP/$M: {lu.value_per_dollar():.2f}"
    ]
    for d, p, e in zip(lu.drivers, lu.driver_prices, lu.driver_efps):
        lines.append(f"     {d:<6}  ${p:>5.1f}M   EFP {e:>6.1f}")
    for c, p, e in zip(lu.constructors, lu.constructor_prices, lu.constructor_efps):
        lines.append(f"     {c:<18}  ${p:>5.1f}M   EFP {e:>6.1f}  (constructor)")
    return "\n".join(lines)
