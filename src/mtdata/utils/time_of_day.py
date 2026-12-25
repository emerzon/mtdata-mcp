"""How much price usually moves at each time of day, learned from recent bars.

Hours, days and weeks are those of the broker's clock. Most sessions never move on it, while in UTC those of New York
move by an hour twice a year.
"""

from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from .freshness import forex_closure_window
from .time import _broker_calendar_timezone, _broker_offset_seconds, present

_DAY = 86_400
_WEEK = 7 * _DAY
_HOURS = 24
# Each kind of bar has a slot for every hour. The first bar after a pause contains the price gap, which grows with the
# pause. So the kinds are: ordinary bars, bars after a break of up to 30 minutes, after a night, and after 36 hours or
# more, such as a weekend. Ordinary bars on Saturday and Sunday come last.
_KINDS = 5
_WEEKEND = 4 * _HOURS
# Bars' worth of the average mixed into each hour, which keeps a rarely seen one close to normal.
_PRIOR_BARS = 10
# Four weeks have only four weekends. So nights and weekends share some evidence: this many bars' worth of all pauses
# at that hour. Between 1 and 8 made no difference on past prices of an index and two stocks.
_PRIOR_PAUSES = 2
# A squared return counts at most this many times the average of the smaller 99% of its kind. Shares are split while the
# market is closed, so bars that contain a gap have the lower limit. Inside a session, news really move prices by that
# much: with 80, forecasts for the time after such moves had 18 to 39% larger errors (QLIKE) on M1 and 3 to 13% on M5
# than without a limit, and with 300 at most 3%.
_LIMIT_WITH_GAP, _LIMIT_IN_SESSION = 80, 300


@lru_cache(maxsize=50_000)
def _ahead_of_utc(zone: Any, hour: float) -> int:
    """Seconds that a zone is ahead of UTC in an hour since 1970. Tests on past prices ask for the same hours often."""
    return _broker_offset_seconds(zone, 3_600 * hour)


def broker_clock(times: Any) -> np.ndarray:
    """What the broker's clock shows at UTC times, in seconds. That is UTC as long as the clock is unknown."""
    times = np.asarray(times, dtype=float)
    zone = _broker_calendar_timezone(present())
    hours, places = np.unique(np.maximum(times, 0) // 3_600, return_inverse=True)  # Windows knows no time before 1970.
    return times + np.array([_ahead_of_utc(zone, hour) for hour in hours.tolist()])[places]


def bar_slots(previous: Any, times: Any, seconds: int) -> np.ndarray:
    """Slot of each bar by its kind and hour. ``previous`` says when the bar before it opened."""
    times = np.asarray(times, dtype=float)
    pauses, opened = times - np.asarray(previous, dtype=float), broker_clock(times)
    weekend = (opened // _DAY + 3) % 7 >= 5  # Monday is 0
    ordinary = np.where(weekend & (seconds <= _DAY), _KINDS - 1, 0)
    kinds = np.select([pauses <= 1.5 * seconds, pauses <= 1_800, pauses < 1.5 * _DAY], [ordinary, 1, 2], 3)
    return (kinds * _HOURS + opened % _DAY // max(3_600, seconds)).astype(int)


def limit_extremes(squares: np.ndarray, previous: Any, times: Any, seconds: int) -> np.ndarray:
    """Cut squared returns that are far larger than usual for their kind of bar.

    A stock split or a wrong price would otherwise raise estimates for years. Bars after a night or weekend are compared
    with each other, because their price gaps are large by nature. That has to happen before the hours are learned: a
    weekend is so rare that one split would seem to be usual for it.
    """
    kinds, limited = bar_slots(previous, times, seconds) // _HOURS, squares.copy()
    for kind in np.unique(kinds):
        alike = kinds == kind
        moves = np.sort(squares[alike & (squares > 0)])
        smaller = moves[:int(0.99 * len(moves))]
        if len(smaller) >= 3:  # Fewer say little about what is usual.
            in_session = kind in (0, _KINDS - 1) and seconds < _DAY
            most = _LIMIT_IN_SESSION if in_session else _LIMIT_WITH_GAP
            limited[alike] = np.minimum(squares[alike], most * smaller.mean())
    return limited


def full_week(times: np.ndarray, start: float) -> Optional[slice]:
    """The past bars that show what comes after ``start``, or None with less than a week of history.

    These are the bars of last week, because they reflect the symbol's sessions, breaks and weekend. If a holiday or a
    hole in the history has left fewer of them than usual, an older week serves: one of the last four that have bars.
    """
    starts = start - _WEEK * np.arange(1 + max(0, start - times[0]) // _WEEK)
    ahead = broker_clock(starts) - starts
    first = np.searchsorted(times, starts + ahead[0] - ahead)
    bars = -np.diff(first)
    traded = np.flatnonzero(bars)[:4]
    if not traded.size:
        return None
    week = traded[np.argmax(bars[traded] >= 0.99 * bars[traded].max())]
    return slice(first[week + 1], first[week])


def week_ahead(times: np.ndarray, seconds: int) -> Optional[slice]:
    """The past bars that stand for the coming ones, or None with less than a week of history.

    If the market closes after the last bar, they begin when it opens again. This matters for Christmas and New Year's
    Day, which last week does not show: the first bar after them stood for an ordinary one. In the middle of a week, only
    74% of these ended inside their 90% range that way, and now 89% do.
    """
    start = times[-1] + 1
    recent = times[np.searchsorted(times, start - _WEEK):]
    if seconds <= _DAY and np.mean((broker_clock(recent) // _DAY + 3) % 7 >= 5) < 0.05:  # Others trade on weekends, too.
        closure = forex_closure_window(datetime.fromtimestamp(times[-1] + seconds, timezone.utc))
        start = start if closure is None else closure[1].timestamp()
    return full_week(times, start)


def slots_ahead(slots: np.ndarray, times: Any, horizon: int, seconds: int) -> Optional[np.ndarray]:
    """Slots of the coming bars, or None with less than a week of history."""
    times = np.asarray(times, dtype=float)
    week = week_ahead(times, seconds)
    if week is None:
        return None
    coming = np.resize(slots[week], horizon)
    # The pause before the first one can be another than a week ago, if there was a holiday then or if there is one now.
    pause = np.diff(broker_clock([times[-1], times[week][0]])) % _WEEK
    coming[0] = bar_slots(times[-1:], times[-1] + pause, seconds)[0]
    return coming


def slot_profile(sizes: np.ndarray, slots: np.ndarray, *, prior: float = _PRIOR_BARS) -> np.ndarray:
    """Typical move in each slot relative to the average move. ``prior`` bars' worth of the average is mixed into each."""
    average = float(np.mean(sizes))
    if not average > 0:
        return np.ones(_KINDS * _HOURS)
    totals = np.bincount(slots, sizes, _KINDS * _HOURS).reshape(_KINDS, _HOURS) / average
    counts = np.bincount(slots, minlength=_KINDS * _HOURS).reshape(_KINDS, _HOURS)
    any_pause = (totals[1:4].sum(axis=0) + 1) / (counts[1:4].sum(axis=0) + 1)
    after_pause = (totals[1:4] + _PRIOR_PAUSES * any_pause) / (counts[1:4] + _PRIOR_PAUSES)
    usual = (totals[0] + totals[4] + prior) / (counts[0] + counts[4] + prior)
    # Crypto moves less on weekends. That is one factor, because hours of their own would rest on few bars: on past
    # prices they made volatility forecasts 5 to 9% worse on M5, and no better on H1.
    week, weekend = ((totals[kind].sum() + prior) / (counts[kind] @ usual + prior) for kind in (0, 4))
    return np.concatenate((week * usual, after_pause.ravel(), weekend * usual))


def usual_sizes(
    sizes: np.ndarray, previous: Any, times: Any, horizon: int, seconds: int,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Usual size of the move in each past and each coming bar, relative to the average bar.

    ``previous`` and ``times`` say when the bar before each past bar and that bar itself opened. The result is None if
    nothing can be said: with less than a week of history, for bars longer than a day, and for daily bars of markets
    that rest on weekends. (Slots for their Mondays made volatility forecasts no better.)
    """
    if seconds > _DAY:
        return None
    slots = bar_slots(previous, times, seconds)
    coming = slots_ahead(slots, times, horizon, seconds)
    if coming is None or (seconds == _DAY and slots.max() < _WEEKEND):
        return None
    profile = slot_profile(sizes, slots)
    return profile[slots], profile[coming]


def usual_at_that_hour(sizes: pd.Series, times: pd.Series, seconds: int) -> Optional[pd.Series]:
    """Usual size at the time of day of each bar, relative to the average bar. Sizes can be missing.

    It is None for daily and longer bars, and with less than a week of history.
    """
    known = sizes.notna()
    if seconds >= _DAY or not known.any():
        return None
    opened, previous = times[known].to_numpy(dtype=float), times.shift()[known].to_numpy(dtype=float)
    previous = np.where(np.isnan(previous), opened - seconds, previous)
    limited = np.sqrt(limit_extremes(sizes[known].to_numpy(dtype=float) ** 2, previous, opened, seconds))
    usual = usual_sizes(limited, previous, opened, 1, seconds)
    return None if usual is None else pd.Series(usual[0], index=sizes.index[known]).reindex(sizes.index)
