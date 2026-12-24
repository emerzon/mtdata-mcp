"""How much price usually moves at each time of day, learned from recent bars."""

from typing import Any, Optional

import numpy as np

_DAY = 86_400
_HOURS = 24
# Slots hold the hours of a day, then the first bar after a pause at each hour, then the
# hours of a weekend.
_WEEKEND = 2 * _HOURS
# Bars' worth of the overall average mixed into each slot, which keeps a rarely seen
# hour close to normal. Bars after a pause are rare as well, but truly larger.
_PRIOR_BARS = np.repeat([10.0, 1.0], _HOURS)


def hour_slots(times: Any, seconds: int) -> np.ndarray:
    """Hour in which each bar opens, or its place in the day for longer bars.

    Weekend bars get slots of their own in markets that trade on Saturdays.
    """
    opened = np.asarray(times, dtype=float)
    slots = (opened % _DAY // max(3_600, seconds)).astype(int)
    weekday = (opened // _DAY + 3) % 7  # Monday is 0
    return slots + _WEEKEND * (weekday >= 5) if (weekday == 5).any() else slots


def bar_slots(previous: Any, times: Any, seconds: int) -> np.ndarray:
    """Hour slots that keep the first bar after a night or weekend apart.

    That bar includes the price gap, so it moves far more than others at its hour.
    """
    pauses = np.asarray(times, dtype=float) - np.asarray(previous, dtype=float)
    slots = hour_slots(times, seconds)
    return np.where(pauses > 1.5 * seconds, slots % _HOURS + _HOURS, slots)


def slots_ahead(slots: np.ndarray, times: Any, horizon: int) -> Optional[np.ndarray]:
    """Slots of the coming bars, or None with less than a week of history.

    The bars that followed the same moment last week already reflect the symbol's
    sessions, breaks and weekend, so they are repeated.
    """
    opened = np.asarray(times, dtype=float)
    first = int(np.searchsorted(opened, opened[-1] - 7 * _DAY, side="right"))
    return np.resize(slots[first:], horizon) if first else None


def slot_profile(sizes: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Typical move in each slot relative to the average move."""
    average = float(np.mean(sizes))
    if not average > 0:
        return np.ones(3 * _HOURS)
    weekend = slots >= _WEEKEND
    hours = np.where(weekend, slots - _WEEKEND, slots)
    totals = np.bincount(hours, sizes, _PRIOR_BARS.size) + _PRIOR_BARS * average
    profile = totals / ((np.bincount(hours, minlength=_PRIOR_BARS.size) + _PRIOR_BARS) * average)
    calm = busy = 1.0
    if weekend.any() and not weekend.all():
        # One factor for the whole weekend. Slots of their own rest on few bars: on past
        # crypto prices they made volatility forecasts 5 to 9% worse on M5, and no better on H1.
        usual = sizes / profile[hours]
        calm, busy = usual[weekend].mean() / usual.mean(), usual[~weekend].mean() / usual.mean()
    return np.concatenate((profile * busy, profile[:_HOURS] * calm))
