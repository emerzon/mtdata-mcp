"""Find out whether a series repeats after a fixed number of bars."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.signal import periodogram
from scipy.stats import rankdata

SIGNIFICANCE = 0.05
# Each frequency is compared with this many on either side of it.
_NEIGHBOURS = 20
# A longer period must match better than its parts by this many standard errors to take their place.
_CLEARLY = 3.0


def _chances(ranks: np.ndarray, shortest: int, longest: int) -> Tuple[np.ndarray, np.ndarray]:
    """The power of 1, 2, 3 ... waves in the series, and how likely chance alone would let one stand out so far.

    This is the first term of Fisher's test for a peak in a spectrum. It compares each frequency with its neighbours, not
    with all others, because volatility also changes slowly. Compared with all, 67% of random series with such changes
    seemed to have a cycle, and 80% after dividing by a rolling median. Compared with the neighbours, it is 1%.
    """
    power = periodogram(ranks)[1][1:(len(ranks) + 1) // 2]
    waves, most = np.arange(1, len(power) + 1), len(power)
    width = np.minimum(_NEIGHBOURS, waves - 1)
    last = np.minimum(waves + width, most)
    first = np.maximum(last - 2 * width, 1)
    # A period between two frequencies raises both. So the two nearest ones do not count as neighbours.
    after, before = np.minimum(waves + 1, most), np.maximum(waves - 1, 1)
    total = np.r_[0.0, np.cumsum(power)]
    others = (total[last] - total[first - 1]) - (total[after] - total[before - 1])
    count = (last - first) - (after - before)
    period = len(ranks) / waves
    tested = (count > 0) & (period >= shortest) & (period <= longest)
    chances = np.ones(most)
    share = power[tested] / np.maximum(power[tested] + others[tested], np.finfo(float).tiny)
    chances[tested] = np.minimum(1.0, tested.sum() * (1.0 - share) ** count[tested])
    return power, chances


def calendar_periods(times: np.ndarray) -> List[int]:
    """How many bars a day and a week usually have."""
    here = np.arange(len(times))
    lengths = (
        np.median((np.searchsorted(times, times + seconds) - here)[times <= times[-1] - seconds])
        for seconds in (86_400, 604_800) if times[-1] - times[0] >= 2 * seconds
    )
    return [int(length) for length in lengths if length >= 2]


def duration(times: np.ndarray, bars: int) -> str:
    """How long so many bars usually take. In 23 hourly bars, an index can trade for a day."""
    seconds = float(np.median(times[bars:] - times[:-bars]))
    length, name = next(unit for unit in ((86_400, "day"), (3_600, "hour"), (60, "minute")) if seconds >= unit[0])
    number = round(seconds / length, 1)
    return f"{number:g} {name}" + ("s" if number != 1 else "")


def find_cycles(
    values: Sequence[float], *, shortest: int, longest: int, calendar: Sequence[int] = (), most: int = 5,
) -> List[Dict[str, Any]]:
    """Periods after which the values repeat, more regularly than chance explains. The strongest one comes first.

    Missing values count as ordinary ones. Ranks are used, so that a few extreme bars cannot hide or feign a cycle.
    """
    from statsmodels.tsa.stattools import acf

    values = np.asarray(values, dtype=float)
    values = values[len(values) % 2 == 0:]  # With an even number, a period of two bars cannot be tested.
    ranks = rankdata(values, nan_policy="omit")
    ranks = np.where(np.isnan(ranks), np.nanmean(ranks), ranks)
    if ranks.min() == ranks.max():
        return []
    n = len(ranks)
    power, chances = _chances(ranks, shortest, longest)
    alike = acf(ranks, nlags=longest, fft=True)
    margin = _CLEARLY / np.sqrt(n)

    def holds_whole(waves: int, period: int) -> bool:
        """Whether the period consists of a whole number of these waves, as far as n bars can tell."""
        parts = waves * period / n
        return round(parts) >= 1 and abs(parts - round(parts)) <= period / n

    rows: List[Dict[str, Any]] = []
    candidates = np.flatnonzero(chances < SIGNIFICANCE)
    for waves in (1 + candidates[np.argsort(-power[candidates])]).tolist():
        if any(holds_whole(waves, row["period_bars"]) for row in rows):
            continue
        # Two busy times a day are strongest as a wave of half a day. Then the day is the period that repeats best.
        periods = {}
        for parts in (1, 2, 3, 4):
            lags = np.arange(
                max(shortest, math.ceil(parts * n / (waves + 1))), min(longest, parts * n // max(waves - 1, 1)) + 1,
            )
            if len(lags):
                periods[parts] = int(lags[np.argmax(alike[lags])])
        periods.update(
            {round(waves * length / n): length for length in calendar if length <= longest and holds_whole(waves, length)}
        )
        if not periods:
            continue
        best = max(periods, key=lambda parts: alike[periods[parts]])
        period = next(
            periods[parts] for parts in sorted(periods)
            if best % parts == 0 and alike[periods[parts]] >= alike[periods[best]] - margin
        )
        if alike[period] > 0:
            rows.append({
                "period_bars": period, "autocorrelation": float(alike[period]), "p_value": float(chances[waves - 1]),
                "cycles_observed": n / period,
            })
        if len(rows) == most:
            break
    return rows
