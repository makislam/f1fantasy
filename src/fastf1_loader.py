"""Real F1 data loader backed by the FastF1 package.

Output schema is identical to `generate_mock_history` so the rest of the
pipeline (engineer_features, time_series_cv, build_prediction_frame, ...)
runs unchanged. FastF1 caches raw API responses to disk, so repeated runs
in the same session are fast and offline-friendly.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# Map FastF1 event Location -> circuit_key used in config/circuits.yaml.
# Any location not in this table falls back to a slugified version of the
# location string; get_circuit() then defaults its coefficients.
LOCATION_TO_CIRCUIT_KEY = {
    "Monaco": "monaco",
    "Monte Carlo": "monaco",
    "Monza": "monza",
    "Silverstone": "silverstone",
    "Spa-Francorchamps": "spa",
    "Suzuka": "suzuka",
    "Sakhir": "bahrain",
}


def _slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _circuit_key(event_row) -> str:
    loc = str(event_row.get("Location", "") or "")
    if loc in LOCATION_TO_CIRCUIT_KEY:
        return LOCATION_TO_CIRCUIT_KEY[loc]
    # try by event name as last resort
    name = str(event_row.get("EventName", "") or "")
    for k, v in LOCATION_TO_CIRCUIT_KEY.items():
        if k.lower() in name.lower():
            return v
    return _slugify(loc) if loc else _slugify(name)


def _classify_dnf(classified_position) -> bool:
    """A driver is DNF iff ClassifiedPosition is non-numeric (R, D, W, NC, etc.).
    "Lapped" or "+N Lap(s)" entries still get a numeric ClassifiedPosition."""
    if classified_position is None:
        return True
    s = str(classified_position).strip()
    if s == "" or s.lower() == "nan":
        return True
    return not s.isdigit()


def _weather_summary(weather_df: pd.DataFrame) -> dict:
    """Reduce a session's weather time-series to the four fields the model
    expects: weather_regime, ambient_temp_c, track_temp_c, rain_probability.
    """
    if weather_df is None or len(weather_df) == 0:
        return {
            "weather_regime": "DRY",
            "ambient_temp_c": 22.0,
            "track_temp_c": 30.0,
            "rain_probability": 0.0,
        }
    rainfall = weather_df.get("Rainfall")
    if rainfall is None:
        rain_frac = 0.0
    else:
        rain_frac = float(pd.Series(rainfall).fillna(False).astype(bool).mean())
    if rain_frac >= 0.5:
        regime = "WET"
    elif rain_frac >= 0.05:
        regime = "VARIABLE"
    else:
        regime = "DRY"
    return {
        "weather_regime": regime,
        "ambient_temp_c": float(pd.Series(weather_df.get("AirTemp", [22.0])).mean()),
        "track_temp_c":  float(pd.Series(weather_df.get("TrackTemp", [30.0])).mean()),
        "rain_probability": rain_frac,
    }


def enable_cache(cache_dir: str | Path = "./fastf1_cache") -> Path:
    import fastf1
    p = Path(cache_dir)
    p.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(p))
    return p


# ---------------------------------------------------------------------------
# Per-event loader
# ---------------------------------------------------------------------------


def _load_event(year: int, round_number: int, event_row) -> pd.DataFrame | None:
    """Load Q + R for a single event and return a DataFrame in mock schema.
    Returns None if either session is unavailable (e.g. future race)."""
    import fastf1
    from fastf1.core import DataNotLoadedError

    ckey = _circuit_key(event_row)
    race_date = pd.Timestamp(event_row.get("EventDate", pd.NaT))

    # Race
    try:
        r = fastf1.get_session(year, round_number, "R")
        r.load(laps=False, telemetry=False, weather=True, messages=False)
    except Exception as e:
        logging.getLogger("fastf1_loader").info(
            "Race %s %s not loadable: %s", year, round_number, e
        )
        return None
    race_res = r.results
    if race_res is None or len(race_res) == 0:
        return None

    # Qualifying (might be missing for sprint-only weekends; tolerate)
    qual_lookup: dict[str, float] = {}
    try:
        q = fastf1.get_session(year, round_number, "Q")
        q.load(laps=False, telemetry=False, weather=False, messages=False)
        for _, row in q.results.iterrows():
            qual_lookup[str(row["Abbreviation"])] = float(row.get("Position", np.nan))
    except Exception:
        pass

    wx = _weather_summary(r.weather_data)

    rows = []
    for _, row in race_res.iterrows():
        drv = str(row.get("Abbreviation", "") or "")
        if not drv:
            continue
        team = str(row.get("TeamName", "") or "UNK")
        grid = row.get("GridPosition", np.nan)
        pos = row.get("Position", np.nan)
        cp = row.get("ClassifiedPosition", None)
        dnf = _classify_dnf(cp)
        qpos = qual_lookup.get(drv, float(grid) if not pd.isna(grid) else np.nan)
        # if a driver did not qualify or did not start, fall back to grid (or 20)
        grid_int = int(grid) if not pd.isna(grid) and grid > 0 else 20
        qual_int = int(qpos) if not pd.isna(qpos) and qpos > 0 else grid_int
        finish_int = int(pos) if not pd.isna(pos) and pos > 0 else 20
        rows.append({
            "year": year,
            "round": round_number,
            "race_date": race_date,
            "circuit_key": ckey,
            "driver": drv,
            "constructor": team,
            "qual_pos": qual_int,
            "grid_pos": grid_int,
            "finish_pos": finish_int if not dnf else 20,
            "dnf": dnf,
            **wx,
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # Re-rank grid/qual to dense 1..N within race (handles missing/zeros consistently)
    for col in ["grid_pos", "qual_pos"]:
        df[col] = df[col].rank(method="first").astype(int)
    return df


# ---------------------------------------------------------------------------
# Multi-season ingest
# ---------------------------------------------------------------------------


def load_real_history(
    years: Iterable[int],
    cache_dir: str | Path = "./fastf1_cache",
    max_round: dict[int, int] | None = None,
    skip_sprints_only: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    """Load Q+R results for every completed event in the given years.

    Parameters
    ----------
    years : iterable of int
    max_round : optional dict {year: max_round_inclusive} to limit ingest
        (useful when a season is still in progress).
    """
    import fastf1
    enable_cache(cache_dir)

    log = logging.getLogger("fastf1_loader")
    if not verbose:
        # quieten fastf1's own loggers
        for name in ("fastf1", "core", "req", "_api"):
            logging.getLogger(name).setLevel(logging.WARNING)

    frames: list[pd.DataFrame] = []
    for year in years:
        try:
            sched = fastf1.get_event_schedule(int(year), include_testing=False)
        except Exception as e:
            log.warning("Could not fetch schedule for %s: %s", year, e)
            continue
        cap = (max_round or {}).get(int(year))
        today = pd.Timestamp.utcnow().tz_localize(None)
        for _, ev in sched.iterrows():
            rnd = int(ev["RoundNumber"])
            if cap is not None and rnd > cap:
                continue
            ev_date = pd.Timestamp(ev["EventDate"])
            if pd.notna(ev_date) and ev_date > today:
                continue   # future event - skip
            df = _load_event(int(year), rnd, ev)
            if df is None:
                continue
            frames.append(df)
            if verbose:
                log.info("Loaded %s round %s (%s): %s rows",
                         year, rnd, ev.get("Location"), len(df))

    if not frames:
        raise RuntimeError("No FastF1 data could be loaded - check network / cache")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["race_date", "round"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Upcoming-race qualifying loader / synthesizer
# ---------------------------------------------------------------------------


def load_actual_quali(
    year: int,
    round_or_name: int | str,
    cache_dir: str | Path = "./fastf1_cache",
) -> tuple[dict, dict] | None:
    """Try to load *actual* qualifying + race-day weather forecast/observed
    for a specific event. Returns (quali_dict, weather_dict) or None if the
    qualifying session has not yet happened."""
    import fastf1
    enable_cache(cache_dir)
    try:
        q = fastf1.get_session(int(year), round_or_name, "Q")
        q.load(laps=False, telemetry=False, weather=False, messages=False)
    except Exception:
        return None
    if q.results is None or len(q.results) == 0:
        return None

    # build {driver: {qual_pos, grid_pos, constructor}}
    quali = {}
    for _, row in q.results.iterrows():
        drv = str(row.get("Abbreviation", "") or "")
        if not drv:
            continue
        pos = row.get("Position", np.nan)
        if pd.isna(pos):
            continue
        quali[drv] = {
            "qual_pos": int(pos),
            "grid_pos": int(pos),    # caller can override for known penalties
            "constructor": str(row.get("TeamName", "") or "UNK"),
        }

    # Race weather not yet available pre-race; default to dry-ish neutral.
    weather = {
        "weather_regime": "DRY",
        "ambient_temp_c": 22.0,
        "track_temp_c": 30.0,
        "rain_probability": 0.10,
    }
    return quali, weather


def _active_grid(history: pd.DataFrame, recent_races: int = 1, grid_size: int = 20) -> pd.DataFrame:
    """Return one row per driver currently on the grid.

    Definition: drivers who raced in THE most recent round (`recent_races=1`
    by default) are the current grid. If that's fewer than `grid_size`
    (DNS, illness, etc.), fill out from drivers who raced in the next-most-
    recent round. This matches the real "who's on the grid this weekend"
    notion better than a multi-race union, which gets confused by mid-season
    swaps and reserve drivers (e.g. LIN at Racing Bulls for one round).
    """
    hist = history.sort_values("race_date")
    race_keys = hist[["year", "round", "race_date"]].drop_duplicates().sort_values("race_date")
    if len(race_keys) == 0:
        raise ValueError("Empty history")

    selected: list[str] = []
    rounds_used = 0
    for i in range(len(race_keys) - 1, -1, -1):
        row = race_keys.iloc[i]
        race_drvs = hist[(hist["year"] == row["year"]) & (hist["round"] == row["round"])]["driver"].tolist()
        for d in race_drvs:
            if d not in selected:
                selected.append(d)
                if len(selected) >= grid_size:
                    break
        rounds_used += 1
        if len(selected) >= grid_size or rounds_used >= max(recent_races, 1):
            if len(selected) >= grid_size:
                break

    # use each driver's latest constructor
    latest = (
        hist[hist["driver"].isin(selected)]
        .sort_values("race_date").groupby("driver").tail(1)
        [["driver", "constructor"]]
        .reset_index(drop=True)
    )
    # preserve insertion order (most-recent-first)
    order = {d: i for i, d in enumerate(selected)}
    latest["__order"] = latest["driver"].map(order)
    latest = latest.sort_values("__order").drop(columns="__order").reset_index(drop=True)
    return latest.head(grid_size)


def synthesize_upcoming_quali_real(
    history: pd.DataFrame,
    target_circuit_key: str,
    target_year: int,
    seed: int = 99,
    grid_size: int = 20,
    recent_races: int = 2,
    form_window: int = 4,
) -> tuple[dict, dict]:
    """Plausible upcoming-race quali derived from real recent form.

    Ranking signal: mean qual_pos over each driver's most recent `form_window`
    races. This reacts strongly to current-season form (e.g. a rookie who has
    just taken 3 poles in a row will rank above a veteran with a longer but
    weaker average), which a long EMA halflife would smear out.
    """
    rng = np.random.default_rng(seed)
    hist = history.sort_values("race_date")
    active = _active_grid(hist, recent_races=recent_races, grid_size=grid_size)

    # mean of last `form_window` quali positions per active driver
    recent = (
        hist[hist["driver"].isin(active["driver"])]
        .sort_values("race_date")
        .groupby("driver")
        .tail(form_window * grid_size)  # cap rows pulled per driver
    )
    recent_form = (
        recent.groupby("driver")
        .apply(lambda g: g.sort_values("race_date").tail(form_window)["qual_pos"].mean(),
               include_groups=False)
        .rename("recent_qual")
        .reset_index()
    )
    latest_per_driver = active.merge(recent_form, on="driver", how="left")
    # fallback for drivers with no qual data
    fallback = (
        hist[hist["driver"].isin(active["driver"])]
        .groupby("driver").tail(1)[["driver", "qual_pos"]]
        .rename(columns={"qual_pos": "last_qual"})
    )
    latest_per_driver = latest_per_driver.merge(fallback, on="driver", how="left")
    latest_per_driver["recent_qual"] = latest_per_driver["recent_qual"].fillna(
        latest_per_driver["last_qual"]
    )

    # add modest Gaussian noise (~1.0 position s.d.) for genuine race-day variance
    noise = rng.normal(0.0, 1.0, size=len(latest_per_driver))
    latest_per_driver["score"] = latest_per_driver["recent_qual"].to_numpy() + noise
    latest_per_driver = latest_per_driver.sort_values("score").reset_index(drop=True)

    quali = {}
    for i, row in latest_per_driver.iterrows():
        quali[row["driver"]] = {
            "qual_pos": i + 1,
            "grid_pos": i + 1,
            "constructor": row["constructor"],
        }

    # apply 1-2 random grid penalties (engine / gearbox)
    if len(quali) > 5:
        penalised = rng.choice(list(quali.keys()), size=int(rng.integers(1, 3)), replace=False)
        for drv in penalised:
            quali[drv]["grid_pos"] = min(len(quali), quali[drv]["grid_pos"] + int(rng.integers(3, 8)))
    ordered = sorted(quali.items(), key=lambda kv: kv[1]["grid_pos"])
    for i, (_, info) in enumerate(ordered, start=1):
        info["grid_pos"] = i

    # weather prior for the target circuit (lightweight)
    rain_priors = {"monaco": 0.30, "spa": 0.40, "silverstone": 0.32}
    rain_p = rain_priors.get(target_circuit_key, 0.18)
    is_wet = rng.random() < rain_p
    regime = "WET" if is_wet and rng.random() < 0.5 else "VARIABLE" if is_wet else "DRY"
    track_temp = float(34 + rng.normal(0, 3) - (8 if is_wet else 0))
    ambient = float(track_temp - 8 + rng.normal(0, 1.5))
    weather = {
        "weather_regime": regime,
        "ambient_temp_c": ambient,
        "track_temp_c": track_temp,
        "rain_probability": float(min(1.0, max(0.0, rain_p + (0.4 if is_wet else 0.0) + rng.normal(0, 0.05)))),
    }
    return quali, weather
