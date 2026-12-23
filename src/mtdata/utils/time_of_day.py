"""How much price usually moves at each time of day, learned from recent bars."""

from typing import Any, Optional

import numpy as np

_DAY = 86_400
_HOURS = 24
# Bars' worth of the overall average mixed into each slot, which keeps a rarely seen
# hour close to normal. Bars after a pause are rare as well, but truly larger.
_PRIOR_BARS = np.repeat([10.0, 1.0], _HOURS)


def hour_slots(times: Any, seconds: int) -> np.ndarray:
    """Hour in which each bar opens, or its place in the day for longer bars."""
    return (np.asarray(times, dtype=float) % _DAY // max(3_600, seconds)).astype(int)


def bar_slots(previous: Any, times: Any, seconds: int) -> np.ndarray:
    """Hour slots that keep the first bar after a night or weekend apart.

    That bar includes the price gap, so it moves far more than others at its hour.
    """
    pauses = np.asarray(times, dtype=float) - np.asarray(previous, dtype=float)
    return hour_slots(times, seconds) + _HOURS * (pauses > 1.5 * seconds)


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
        return np.ones(_PRIOR_BARS.size)
    totals = np.bincount(slots, sizes, _PRIOR_BARS.size) + _PRIOR_BARS * average
    return totals / ((np.bincount(slots, minlength=_PRIOR_BARS.size) + _PRIOR_BARS) * average)
