"""LightGBM lambdarank ranker + Monte Carlo race simulator for F1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Label construction
# ---------------------------------------------------------------------------


def build_relevance_labels(
    finish_pos: np.ndarray,
    grid_pos: np.ndarray,
    qual_pos: np.ndarray,
    dnf: np.ndarray,
    n_drivers: int = 20,
    grid_penalty_bonus: float = 0.0,
) -> np.ndarray:
    """Convert finish positions to gain-style labels for lambdarank.

    Base label is (n_drivers - finish_pos), so P1 = 19, P20 = 0.

    Grid-penalty-aware adjustment: drivers who started behind their
    qualifying position (engine penalties, gearbox, etc.) and still
    finished well are over-performing. We add `grid_penalty_bonus *
    grid_penalty` to their relevance so the model is rewarded for
    predicting their underlying pace, not their punished start.

    DNFs are pinned to the lowest relevance regardless of position.
    """
    grid_penalty = np.maximum(0, grid_pos - qual_pos)
    base = (n_drivers - finish_pos).astype(float)
    base = base + grid_penalty_bonus * grid_penalty
    base = np.where(dnf, 0.0, base)
    # lambdarank expects non-negative integer-ish gains; round to keep things stable
    return np.clip(np.round(base), 0, None).astype(int)


# ---------------------------------------------------------------------------
# Ranker
# ---------------------------------------------------------------------------


@dataclass
class F1RankerConfig:
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 8
    feature_fraction: float = 0.9
    bagging_fraction: float = 0.85
    bagging_freq: int = 4
    lambda_l2: float = 0.5
    seed: int = 42


class F1Ranker:
    """Thin wrapper over LightGBMRanker pinned to F1's group structure.

    Each race is one query group of (usually) 20 drivers; we use
    `lambdarank` to learn a relative-order score per driver per race.
    """

    def __init__(self, config: F1RankerConfig | None = None):
        self.config = config or F1RankerConfig()
        self.model: lgb.LGBMRanker | None = None
        self.feature_names_: list[str] | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        group: Sequence[int],
        sample_weight: np.ndarray | None = None,
        eval_set: list | None = None,
        eval_group: list | None = None,
    ) -> "F1Ranker":
        self.feature_names_ = list(X.columns)
        params = dict(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            num_leaves=self.config.num_leaves,
            min_data_in_leaf=self.config.min_data_in_leaf,
            feature_fraction=self.config.feature_fraction,
            bagging_fraction=self.config.bagging_fraction,
            bagging_freq=self.config.bagging_freq,
            lambda_l2=self.config.lambda_l2,
            random_state=self.config.seed,
            verbose=-1,
            label_gain=[2 ** i - 1 for i in range(40)],  # generous gain ladder
        )
        self.model = lgb.LGBMRanker(**params)
        self.model.fit(
            X,
            y,
            group=list(group),
            sample_weight=sample_weight,
            eval_set=eval_set,
            eval_group=eval_group,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("F1Ranker has not been fit yet")
        return self.model.predict(X)

    def feature_importance(self) -> pd.Series:
        if self.model is None or self.feature_names_ is None:
            raise RuntimeError("F1Ranker has not been fit yet")
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names_,
        ).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Monte Carlo simulator
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    drivers: list[str]
    win_prob: np.ndarray
    podium_prob: np.ndarray
    top5_prob: np.ndarray
    points_prob: np.ndarray   # top-10
    mean_finish: np.ndarray
    median_finish: np.ndarray
    finish_positions: np.ndarray | None = None    # (n_sims, n_drivers), 1-indexed
    dnf_flags: np.ndarray | None = None           # (n_sims, n_drivers), bool

    def to_frame(self, extra: dict | None = None) -> pd.DataFrame:
        out = pd.DataFrame({
            "driver": self.drivers,
            "win_prob": self.win_prob,
            "podium_prob": self.podium_prob,
            "top5_prob": self.top5_prob,
            "points_prob": self.points_prob,
            "mean_finish": self.mean_finish,
            "median_finish": self.median_finish,
        })
        if extra:
            for k, v in extra.items():
                out[k] = v
        return out.sort_values("win_prob", ascending=False).reset_index(drop=True)


class MonteCarloSimulator:
    """Plackett-Luce-style simulator over model scores.

    Per simulation:
      1. Draw Gumbel noise scaled by a circuit/weather-dependent temperature.
         Higher temperature = more grid scrambling.
      2. Add starting-position stickiness proportional to overtake_difficulty.
         Monaco (overtake_difficulty ~0.97) makes the grid order much harder
         to escape than Monza (~0.30).
      3. Sample SC / VSC events. SC events boost noise (pit-strategy roulette);
         VSC events apply a smaller boost.
      4. Sample DNFs per driver based on base rate + wet multiplier.
      5. Sort remaining drivers by perturbed score; DNFs go to the back in a
         random order.
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        scores: np.ndarray,
        drivers: list[str],
        grid_positions: np.ndarray,
        circuit,                  # CircuitConfig
        weather: dict,
        n_sims: int = 10_000,
        base_dnf_rate: float = 0.10,
        keep_samples: bool = False,
    ) -> SimulationResult:
        n = len(scores)
        assert len(drivers) == n and len(grid_positions) == n

        # 1) standardize scores so temperature is interpretable
        s = np.asarray(scores, dtype=float)
        if s.std() > 0:
            s_norm = (s - s.mean()) / s.std()
        else:
            s_norm = s.copy()

        # 2) base temperature from circuit + weather
        # easier-to-overtake tracks have more shuffling -> higher temp
        base_temp = 0.65 * (1.0 - circuit.overtake_difficulty) + 0.25
        if weather.get("weather_regime") == "WET":
            base_temp *= float(circuit.wet_chaos_multiplier)
        elif weather.get("weather_regime") == "VARIABLE":
            base_temp *= 1.0 + 0.5 * (circuit.wet_chaos_multiplier - 1.0)
        # rain probability adds a smaller continuous nudge
        base_temp *= 1.0 + 0.4 * float(weather.get("rain_probability", 0.0))

        # 3) grid stickiness component
        # grid score: -overtake_difficulty * normalized grid
        grid_norm = -(grid_positions - (n + 1) / 2.0) / (n / 2.0)
        grid_pull = circuit.overtake_difficulty * 1.1

        # 4) DNF rate
        wet_factor = 1.0 + (0.7 if weather.get("weather_regime") == "WET"
                            else 0.3 if weather.get("weather_regime") == "VARIABLE"
                            else 0.0)
        dnf_rate = base_dnf_rate * wet_factor

        finish_positions = np.empty((n_sims, n), dtype=int)
        dnf_matrix = np.zeros((n_sims, n), dtype=bool)
        for k in range(n_sims):
            # temperature wobble per sim (sample SC / VSC)
            temp = base_temp
            if self.rng.random() < circuit.sc_probability:
                temp *= 1.35
            if self.rng.random() < circuit.vsc_probability:
                temp *= 1.12

            gumbel = self.rng.gumbel(loc=0.0, scale=1.0, size=n)
            perturbed = s_norm + grid_pull * grid_norm + temp * gumbel

            # DNFs - sample independently per driver
            dnfs = self.rng.random(n) < dnf_rate
            dnf_matrix[k] = dnfs
            # tank DNF scores so they sort to the back
            perturbed = np.where(dnfs, perturbed - 1e6 - self.rng.random(n), perturbed)

            order = np.argsort(-perturbed)         # best first
            finish = np.empty(n, dtype=int)
            for pos, idx in enumerate(order, start=1):
                finish[idx] = pos
            finish_positions[k] = finish

        win_prob    = (finish_positions == 1).mean(axis=0)
        podium_prob = (finish_positions <= 3).mean(axis=0)
        top5_prob   = (finish_positions <= 5).mean(axis=0)
        points_prob = (finish_positions <= 10).mean(axis=0)
        mean_finish = finish_positions.mean(axis=0)
        median_finish = np.median(finish_positions, axis=0)

        return SimulationResult(
            drivers=drivers,
            win_prob=win_prob,
            podium_prob=podium_prob,
            top5_prob=top5_prob,
            points_prob=points_prob,
            mean_finish=mean_finish,
            median_finish=median_finish,
            finish_positions=finish_positions if keep_samples else None,
            dnf_flags=dnf_matrix if keep_samples else None,
        )
