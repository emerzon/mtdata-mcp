"""What is special about volume, true ranges and other sizes: they have usual hours, and are never negative.

Busy and quiet hours come back every day. So what is usual at each hour is taken out of volume, true ranges and the like
before a method learns from them, and put back into its forecast. Counting the bars of a day does not find the hours
again, because bars are missing at night, on weekends and in quiet markets. In past data of indices, stocks and crypto,
only 14 to 56% of the bars had the hour that such a count assumes.

On 783 new points of 15 markets from M5 to D1, 12 bars ahead, theta made 7 to 16% smaller errors on volume than with a
counted pattern, and 2 to 12% on true ranges.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.time_of_day import bar_slots, broker_clock, full_week, slot_profile
from .forecast_registry import PRETRAINED_METHODS
from .interface import ForecastResult
from .lookback import asked_season
from .series_traits import default_seasonality

_DAY = 86_400
_FEWEST_DAYS = 3
# The hours have to make the squared errors smaller by at least this share.
_LEAST_GAIN = 0.02
# Bars' worth of the average mixed into each hour. Volatility, which is noisier, has 10. With 3, the errors of theta on
# volume were 4% smaller on H1 and 3% on M15, and the same on true ranges.
_PRIOR_BARS = 3
# Whatever is zero more often has no usual size, like the spread of many currencies.
_MOST_ZEROS = 0.05
# Within 1,000 bars, real volumes were at most 925 times the median, and true ranges 951 times.
_BROKEN = 10_000
# A forecast this many times the largest value of the history comes from a failed model.
_TOO_LARGE = 10


def is_size(series: pd.Series, target: Dict[str, Any]) -> bool:
    """Whether a custom target is never negative, such as volume, the spread or a true range."""
    return target["mode"] == "custom" and target["transform"] == "none" and float(series.min()) >= 0


def without_broken_values(series: pd.Series) -> Tuple[pd.Series, Optional[str]]:
    """Replace values that no market can have by the usual one, and say so.

    A broker stored volumes of 1e16 for a few months of an index that has 30,000. One of them is enough to bend the
    trend line of theta to a forecast of trillions, or of zero.
    """
    usual = float(series.median())
    broken = series > _BROKEN * usual
    if not usual > 0 or not broken.any():
        return series, None
    return series.mask(broken, usual), (
        f"{int(broken.sum())} of {len(series):,} values are more than {_BROKEN:,} times as large as usual, up to "
        f"{series.max():.3g}. This looks like broken data, so they count as the usual {usual:.4g}."
    )


def possible_sizes(
    path: np.ndarray, bounds: Optional[np.ndarray], history: pd.Series,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[str]]:
    """Raise a forecast and its range to zero where they fall below it, and say so if it is the forecast.

    Raises ValueError if the forecast has nothing to do with the history.
    """
    largest = float(history.max())
    farthest = path[np.argmax(np.abs(path))]
    if farthest < -largest or farthest > (_TOO_LARGE * largest or np.inf):
        raise ValueError(f"forecast {farthest:.3g}, but the history has only values from {history.min():.3g} to {largest:.3g}")
    below = int(np.sum(path < -1e-9 * largest))  # less is only rounding
    warning = f"{below} of {len(path)} values came out below 0, where the history never was, so they count as 0." if below else None
    return np.maximum(path, 0), None if bounds is None else np.maximum(bounds, 0), warning


class LearnedSeries(NamedTuple):
    """What a method learns from. If its hours were taken out, ``ahead`` has the usual sizes of the coming bars."""

    values: pd.Series
    seasonality: int
    ahead: Optional[np.ndarray] = None
    pattern: str = "time_of_day"

    def restore(self, result: ForecastResult) -> ForecastResult:
        """Put the usual sizes back into the forecast."""
        if self.ahead is None:
            return result
        bounds = None if result.ci_values is None else np.asarray(result.ci_values) * self.ahead
        used = {**(result.params_used or {}), self.pattern: True}
        return replace(result, forecast=np.asarray(result.forecast) * self.ahead, ci_values=bounds, params_used=used)


def learned_series(
    series: pd.Series, times: Any, coming: Any, *,
    method: str, params: Dict[str, Any], seasonality: int, timeframe: str, target: Optional[Dict[str, Any]],
) -> LearnedSeries:
    """Take the usual size of each hour out of a target, if it is a size and shows such a pattern.

    ``coming`` says when the bars to forecast open. Prices, returns and other changes stay as they are, and so does
    everything if the request or its method insists on a season, or asks for none. Pretrained models see more bars and
    find patterns themselves: on 67 points, TimesFM 2.5 did not clearly gain. An ensemble asks for each of its methods.
    """
    unchanged = LearnedSeries(series, seasonality)
    if target is None or not is_size(series, target) or target["quantity"] == "price" or seasonality < 2:
        return unchanged
    if method in ("ensemble", *PRETRAINED_METHODS) or asked_season(method, params, seasonality) is not None:
        return unchanged
    usual = usual_by_hour(
        series.to_numpy(dtype=float), np.asarray(times, dtype=float), np.asarray(coming, dtype=float), timeframe,
    )
    if usual is None:
        return unchanged
    return LearnedSeries(series / usual[0], 1, usual[1], "weekday" if timeframe == "D1" else "time_of_day")


def usual_by_hour(
    values: np.ndarray, times: np.ndarray, coming: np.ndarray, timeframe: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """How large each past and each coming value usually is at its hour. 1 is the average of a day.

    On daily bars, weekdays take the place of hours. The result is None if the hour says too little: the average of
    that hour on the other days has to come at least 2% closer to a value than the average of all hours.
    """
    # The day comes from the bars, because an ensemble can ask some of its methods for another season.
    seconds, season = TIMEFRAME_SECONDS[timeframe], default_seasonality(timeframe, times)
    if seconds > _DAY or len(values) < _FEWEST_DAYS * season:
        return None
    if np.mean(values == 0) > _MOST_ZEROS:
        return None
    # Relative to the day around it, a value says the same about its hour in calm and in busy weeks.
    around = pd.Series(values).rolling(season, center=True, min_periods=1).mean().to_numpy()
    shares = np.divide(values, around, out=np.ones(len(values)), where=around > 0)
    days = (broker_clock(times) // _DAY).astype(int)
    slots = (days + 3) % 7 if seconds == _DAY else bar_slots(np.append(times[0] - seconds, times[:-1]), times, seconds)
    average = _average_on_other_days(shares, days, np.zeros_like(days))
    at_that_hour = _average_on_other_days(shares, days, slots)
    at_that_hour = np.where(np.isnan(at_that_hour), average, at_that_hour)
    if not np.sum((shares - at_that_hour) ** 2) < (1 - _LEAST_GAIN) * np.sum((shares - average) ** 2):
        return None
    week = full_week(times, coming[0])
    if week is None:  # less than a week of history
        ahead = bar_slots(np.append(times[-1], coming[:-1]), coming, seconds)
    else:
        ahead = np.resize(slots[week], len(coming))
    profile = slot_profile(shares, slots, prior=_PRIOR_BARS)
    return profile[slots], profile[ahead]


def _average_on_other_days(values: np.ndarray, days: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """For each value, the average of its group on all days but its own. NaN if there is no other day."""
    same_day = np.unique(np.column_stack((groups, days)), axis=0, return_inverse=True)[1].ravel()
    count = np.bincount(groups)[groups] - np.bincount(same_day)[same_day]
    total = np.bincount(groups, values)[groups] - np.bincount(same_day, values)[same_day]
    return np.divide(total, count, out=np.full(len(values), np.nan), where=count > 0)
