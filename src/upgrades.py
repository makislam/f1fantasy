"""Upgrade-package loader + score-adjustment math.

Loads `config/upgrades.yaml`, filters entries to those active for a target
race, and converts pace_delta estimates into additive boosts in normalized
prediction-score space. The boost is applied to every driver on the named
team before Monte Carlo sampling, so an upgrade visibly shifts win/podium
probabilities for the whole team.

The conversion `pace_delta_seconds -> score_boost` is calibrated so a
solid 0.1 s/lap upgrade at medium confidence ~= +0.4 z-units of score,
which on a typical track moves a midfield car ~2-3 grid-equivalent places
in the Plackett-Luce sampling. The number is intentionally moderate -
you can multiply pace_delta_seconds itself in the YAML if you have strong
evidence the upgrade is larger.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import yaml


CONFIDENCE_WEIGHT = {"low": 0.35, "medium": 0.65, "high": 1.00}

# How much a 1.0 s/lap improvement is worth in normalized score z-units.
# Empirically ~6.0 z-units = "huge upgrade", 0.6 z-units = "noticeable".
SCORE_PER_SECOND = 6.0


@dataclass(frozen=True)
class UpgradeEntry:
    team: str
    effective_from: pd.Timestamp | None
    effective_until: pd.Timestamp | None
    components: tuple[str, ...]
    pace_delta_seconds: float
    confidence: str
    circuit_specific: tuple[str, ...] | None
    source: str
    notes: str

    def applies_to(self, race_date: pd.Timestamp, circuit_key: str) -> bool:
        if self.effective_from is not None and race_date < self.effective_from:
            return False
        if self.effective_until is not None and race_date > self.effective_until:
            return False
        if self.circuit_specific is not None and circuit_key not in self.circuit_specific:
            return False
        return True

    def score_boost(self) -> float:
        """Convert pace_delta into normalized-score z-units.

        Negative pace_delta (faster lap) -> positive boost.
        """
        weight = CONFIDENCE_WEIGHT.get(self.confidence.lower(), 0.5)
        return -float(self.pace_delta_seconds) * weight * SCORE_PER_SECOND


def _parse_date(raw, default_year: int | None = None) -> pd.Timestamp | None:
    """Accept ISO date OR '<year> <circuit>' tag (resolved later via lookup)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # ISO date
    try:
        return pd.Timestamp(s)
    except (ValueError, TypeError):
        pass
    # '<year> <something>' tag - just take the year as a coarse lower bound
    m = re.match(r"(\d{4})", s)
    if m:
        return pd.Timestamp(year=int(m.group(1)), month=1, day=1)
    return None


def load_upgrades(path: str | Path) -> list[UpgradeEntry]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    entries = []
    for row in raw.get("upgrades", []) or []:
        cs = row.get("circuit_specific")
        if cs is not None:
            cs = tuple(str(x).lower() for x in cs)
        entries.append(UpgradeEntry(
            team=str(row["team"]),
            effective_from=_parse_date(row.get("effective_from")),
            effective_until=_parse_date(row.get("effective_until")),
            components=tuple(row.get("components") or []),
            pace_delta_seconds=float(row.get("pace_delta_seconds", 0.0)),
            confidence=str(row.get("confidence", "medium")),
            circuit_specific=cs,
            source=str(row.get("source", "")),
            notes=str(row.get("notes", "")),
        ))
    return entries


def applicable_upgrades(
    entries: Iterable[UpgradeEntry],
    race_date: pd.Timestamp,
    circuit_key: str,
) -> list[UpgradeEntry]:
    return [e for e in entries if e.applies_to(race_date, circuit_key)]


def team_boost_map(
    entries: Iterable[UpgradeEntry],
    race_date: pd.Timestamp,
    circuit_key: str,
) -> dict[str, float]:
    """Sum boosts per team for the target race."""
    boosts: dict[str, float] = {}
    for e in applicable_upgrades(entries, race_date, circuit_key):
        boosts[e.team] = boosts.get(e.team, 0.0) + e.score_boost()
    return boosts


def apply_to_scores(
    scores: np.ndarray,
    teams: Sequence[str],
    boosts: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (adjusted_scores, per-driver boost array).

    Score boost is added in z-unit space, so we first standardize `scores`,
    add the boost, then map back. This keeps the magnitude well-defined no
    matter what the raw ranker output scale happens to be.
    """
    s = np.asarray(scores, dtype=float)
    if len(s) == 0:
        return s, s
    mu = s.mean()
    sd = s.std() if s.std() > 0 else 1.0
    z = (s - mu) / sd
    per_driver = np.array([boosts.get(t, 0.0) for t in teams], dtype=float)
    z_adj = z + per_driver
    return z_adj * sd + mu, per_driver


def summarize(entries: Iterable[UpgradeEntry], race_date: pd.Timestamp, circuit_key: str) -> str:
    """Human-readable summary of which upgrades are active for the race."""
    active = applicable_upgrades(entries, race_date, circuit_key)
    if not active:
        return "  (no upgrades flagged for this race)"
    lines = []
    for e in sorted(active, key=lambda x: x.team):
        comps = ", ".join(e.components) if e.components else "(unspecified)"
        delta_str = f"{e.pace_delta_seconds:+.2f}s/lap"
        boost = e.score_boost()
        lines.append(
            f"  {e.team:<18}  {comps:<35}  "
            f"{delta_str:<14} conf={e.confidence:<6} boost={boost:+.3f}z  "
            f"[{e.source[:40]}]"
        )
    return "\n".join(lines)
