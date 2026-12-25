"""Find bars that stand out from the others by their move, their range or their volume."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from ..utils.ohlcv import observed_real
from ..utils.time_of_day import broker_clock, usual_at_that_hour
from .time_groups import PAUSE

METHODS = ("mad", "iqr", "zscore")
_DAY = 86_400


def deviations(values: pd.Series, method: str = "mad") -> pd.Series:
    """How far each value lies from the middle of all, in standard deviations of ordinary values.

    A value is infinitely far away if most others are equal, because then nothing says how much they usually differ.
    """
    from scipy.stats import iqr, median_abs_deviation

    if method not in METHODS:
        raise ValueError(f"method must be one of: {', '.join(METHODS)}.")
    values = observed_real(values).astype(float)
    if method == "zscore":
        middle, usual = values.mean(), values.std(ddof=0)
    else:
        measure = iqr if method == "iqr" else median_abs_deviation
        middle, usual = values.median(), measure(values, scale="normal", nan_policy="omit")
    distance = (values - middle).abs()
    return distance / usual if usual > 0 else distance.mask(distance > 0, np.inf)


def outlier_scores(fields: Dict[str, pd.Series], times: pd.Series, seconds: int, last: int, method: str) -> pd.DataFrame:
    """Score the last bars by each field. Below D1, a value counts relative to what is usual at its time of day.

    What is usual is learned from all bars. ``attrs`` says whether they were enough for that: a week or more.
    """
    scores = pd.DataFrame(index=times.index[-last:])
    adjusted = False
    for name, sizes in fields.items():
        usual = usual_at_that_hour(sizes, times, seconds)
        adjusted |= usual is not None
        scored = (sizes if usual is None else sizes / usual).iloc[-last:]
        scores[name] = deviations(scored, method) if scored.notna().sum() >= 2 else np.nan
    scores.attrs["time_of_day_adjusted"] = adjusted
    return scores


def follows_pause(times: pd.Series, seconds: int) -> pd.Series:
    """Mark the first bar after a night, a weekend or a holiday. On daily charts, only a missing day of the week counts."""
    if seconds == _DAY:
        days = (broker_clock(times) // _DAY).astype("int64").astype("datetime64[D]")
        missed = np.busday_count(np.minimum(days[:-1] + 1, days[1:]), days[1:])
        return pd.Series(np.r_[False, missed > 0], index=times.index)
    return times.diff() - seconds >= max(PAUSE, 0.5 * seconds)
