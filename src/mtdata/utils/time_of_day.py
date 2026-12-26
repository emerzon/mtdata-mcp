"""How much price usually moves at each time of day, learned from recent bars.

Hours, days and weeks are those of the broker's clock. Most sessions never move on it, while in UTC those of New York
move by an hour twice a year.
"""

from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from .freshness import forex_is_closed, forex_opens_again
from .time import _broker_calendar_timezone, _broker_offset_seconds, present

_DAY = 86_400
_WEEK = 7 * _DAY
_HOURS = 24
# Each kind of bar has a slot for every hour. The first bar after a pause contains the price gap, which grows with the
# pause. So the kinds are: ordinary bars, bars after a break of up to 30 minutes, after a night, and after 36 hours or
# more, such as a weekend. Ordinary bars on Saturday and Sunday come last.
_KINDS = 5
_AFTER_WEEKEND, _WEEKEND = 3, 4 * _HOURS
# Bars' worth of the average mixed into each hour, which keeps a rarely seen one close to normal.
_PRIOR_BARS = 10
# Four weeks have only four weekends. So nights and weekends share some evidence: this many bars' worth of all pauses
# at that hour. Between 1 and 8 made no difference on past prices of an index and two stocks.
_PRIOR_PAUSES = 2
# The hours of a market show in so many weeks. A holiday or a hole in one of them hides nothing then.
_WEEKS_WITH_HOURS = 4
# If a minute has no bar in any of these weeks, but others within five minutes do, it had no quote. Brokers pause longer.
_QUIET_MINUTES = 300
# Four weeks also say little about how large the gap over the next weekend is, so it varies more than their average tells.
# After n of them, its variance counts 1 + 3 / (n + 1) times. Of 2,500 first bars after a weekend in 12 markets from M5 to
# H1, 81 to 83% ended inside their 90% range without that, and 84 to 87% with it. The errors of volatility forecasts for
# them (QLIKE) are 9 to 16% smaller, and after only one or two weekends about half as large.
_DOUBT_ABOUT_WEEKENDS = 3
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


def next_openings(
    times: Any, horizon: int, seconds: int, *, last: Optional[float] = None, now: Optional[float] = None,
) -> Optional[np.ndarray]:
    """When the bars after ``last``, by default the newest one, will open.

    That is at each time of the week at which one of the last four weeks had a bar. So it finds the daily pause of an
    index or of gold, which no list here knows: all of the next 12 openings of US500 on H1 were right at 96% of 150
    moments, and at 50% of them if only weekends were left out.

    ``now`` is the moment up to which all bars are known. Those that would be over by then have never come: the market has
    closed early, or rests for a holiday. Markets that rest on weekends also rest on 25 December and 1 January. If they do
    ``now``, nothing opens before the end of that. The result is None with less than a week of history up to ``last``, and
    for bars that are longer than a day.
    """
    times = np.asarray(times, dtype=float)
    last = float(times[-1] if last is None else last)
    weeks_ago = ((last - times[times <= last]) // _WEEK).astype(int)
    if seconds > _DAY or not len(weeks_ago) or weeks_ago[-1] > 0 or last - times[0] < _WEEK:
        return None
    recent = times[:len(weeks_ago)][np.isin(weeks_ago, np.unique(weeks_ago)[:_WEEKS_WITH_HOURS])]  # There can be holes.
    clock, open_at = float(broker_clock([last])[0]), broker_clock(recent)
    open_at = np.unique(((open_at - clock) // seconds * seconds + clock) % _WEEK)  # Shorter bars show the hours, too.
    quiet = [
        np.arange(first + seconds, second, seconds)
        for first, second in zip(open_at[:-1], open_at[1:]) if seconds < second - first <= _QUIET_MINUTES
    ] if seconds < _QUIET_MINUTES else []
    open_at = np.sort(np.concatenate([open_at, *quiet]))

    # A holiday with a weekend takes three days, and long bars can have one time a week that is a weekend by now.
    missed = now - last if now is not None and 0 < now - last < _WEEK else 0
    most = 2 * horizon + (5 * _DAY + int(missed)) // seconds
    weeks_ahead = np.arange(most // len(open_at) + 2)
    coming = (clock // _WEEK * _WEEK + _WEEK * weeks_ahead[:, None] + open_at).ravel()
    coming = coming[coming > clock][:most]
    opens = last + coming - clock
    opens += (clock - last) - (broker_clock(opens) - opens)  # The broker may change its clock on the way.
    opens = np.unique(opens[opens > last])  # The hour that clocks skip in spring would come after the next one.
    # Others trade on weekends, too, and have a seventh of their bars there at least.
    if np.mean(forex_is_closed(recent[::max(1, 3_600 // seconds)], seconds)) < 0.1:
        # A bar can begin before the market opens, as that of Sunday 20:00 with a broker that keeps UTC.
        opens = opens[~forex_is_closed(opens, seconds) & (opens + seconds > (forex_opens_again(last, now) or last))]
    if missed:
        opens = opens[opens + seconds > now]
    return opens[:horizon]


def slots_ahead(times: Any, horizon: int, seconds: int, opens: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Slots of the coming bars, or None with less than a week of history. ``opens`` says when they open, if known.

    The first bar after Christmas or New Year's Day once had the slot of an ordinary one. In the middle of a week, only
    74% of these ended inside their 90% range that way, and now 89% do.
    """
    if opens is None:
        opens = next_openings(times, horizon, seconds)
    if opens is None or times[-1] - times[0] < _WEEK:
        return None
    before = times[np.searchsorted(times, opens[0]) - 1]  # The history can reach into the first of longer bars.
    return bar_slots(np.append(before, opens[:-1]), opens, seconds)


def weekend_doubt(slots: np.ndarray, coming: np.ndarray) -> np.ndarray:
    """How much larger than on average the variance of each coming bar can be, because few weekends show its size."""
    weekends = np.count_nonzero(slots // _HOURS == _AFTER_WEEKEND)
    return np.where(coming // _HOURS == _AFTER_WEEKEND, 1 + _DOUBT_ABOUT_WEEKENDS / (1 + weekends), 1.0)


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
    sizes: np.ndarray, previous: Any, times: Any, horizon: int, seconds: int, opens: Optional[np.ndarray] = None,
    *, squared: bool = False,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Usual size of the move in each past and each coming bar, relative to the average bar.

    ``previous`` and ``times`` say when the bar before each past bar and that bar itself opened, and ``opens`` when the
    coming ones will, if that is known. ``squared`` says that the sizes are squared returns. The result is None if nothing
    can be said: with less than a week of history, for bars longer than a day, and for daily bars of markets that rest on
    weekends. (Slots for their Mondays made volatility forecasts no better.)
    """
    if seconds > _DAY:
        return None
    slots = bar_slots(previous, times, seconds)
    coming = slots_ahead(times, horizon, seconds, opens)
    if coming is None or (seconds == _DAY and slots.max() < _WEEKEND):
        return None
    profile = slot_profile(sizes, slots)
    return profile[slots], profile[coming] * weekend_doubt(slots, coming) ** (1 if squared else 0.5)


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
