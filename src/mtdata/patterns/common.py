from typing import Any, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..utils.freshness import find_holes
from ..utils.swings import (  # noqa: F401 (the detectors take them from here)
    DEFAULT_SWING_ATR,
    WINDOW_BARS,
    Prices,
    Swing,
    find_swings,
    median_atr_share,
)
from ..utils.time import format_epoch_utc

# In shorter legs the wave rules and Fibonacci ratios would compare single bars.
MIN_LEG_BARS = 5


def bar_count_problems(settings: Any, *names: str) -> List[str]:
    """What is wrong with settings that count bars, in words."""
    counts = {name: getattr(settings, name) for name in names}
    return [f"{name} must be between 1 and 1,500, got {count:,}" for name, count in counts.items() if not 1 <= count <= 1500]


# Columns such as close_smooth decide which shapes there are. All prices, breaks and distances come from the real ones.
SMOOTHED = "_smooth"


def smoothed_arrays(df: pd.DataFrame) -> Optional[Prices]:
    """Smoothed open, high, low and close of the bars, if there are any."""
    return ohlc_arrays(df, SMOOTHED) if f"close{SMOOTHED}" in df.columns else None


def ohlc_arrays(df: pd.DataFrame, suffix: str = "") -> Prices:
    """Open, high, low and close of the bars."""
    prices = df[[f"{name}{suffix}" for name in ("open", "high", "low", "close")]].to_numpy(dtype=float)
    if not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("Some bars have no price above zero. Choose a time range without them.")
    open_, high, low, close = prices.T
    return open_, high, low, close


def swing_runs(swings: Sequence[Swing], count: int) -> Iterator[Tuple[Swing, ...]]:
    """Every ``count`` swings in a row whose legs last at least ``MIN_LEG_BARS`` bars."""
    for first in range(len(swings) - count + 1):
        run = tuple(swings[first : first + count])
        if all(b.index - a.index >= MIN_LEG_BARS for a, b in zip(run, run[1:])):
            yield run


def first_event(reached: np.ndarray, void: np.ndarray) -> Optional[str]:
    """Whether the target or the end of a pattern came first, from one flag per bar for each. A bar with both counts
    as the end. None if neither came."""
    touched = np.flatnonzero(reached | void)
    if not touched.size:
        return None
    return "invalidated" if void[touched[0]] else "target_reached"


def interval_overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Return the inclusive overlap ratio between two index intervals."""
    lo = max(int(a_start), int(b_start))
    hi = min(int(a_end), int(b_end))
    inter = max(0, hi - lo + 1)
    union = max(int(a_end), int(b_end)) - min(int(a_start), int(b_start)) + 1
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def interval_containment_ratio(
    a_start: int, a_end: int, b_start: int, b_end: int
) -> float:
    """Return how much of the shorter interval lies inside the longer one.

    Complements :func:`interval_overlap_ratio`, which is an
    intersection-over-union and therefore scores a short interval nested inside
    a long one very low even though they describe the same region.
    """
    lo = max(int(a_start), int(b_start))
    hi = min(int(a_end), int(b_end))
    inter = max(0, hi - lo + 1)
    shorter = min(
        int(a_end) - int(a_start) + 1,
        int(b_end) - int(b_start) + 1,
    )
    if shorter <= 0:
        return 0.0
    return float(inter) / float(shorter)


def data_quality_warnings(df: pd.DataFrame, *, symbol: str, timeframe_seconds: float, first: int = 0) -> List[str]:
    """What makes the patterns of these bars unreliable: closes that repeat each other, and missing bars from bar
    ``first`` on. The bars before it only show when the market usually pauses."""
    if len(df) < 3:
        return []
    warnings = []
    if np.mean(np.diff(df["close"].to_numpy(dtype=float)) == 0) >= 0.6:
        warnings.append("Data quality warning: repeated close prices dominate the sample.")
    times = df["time"].to_numpy(dtype=float)
    holes = [hole for hole in find_holes(times, timeframe_seconds, symbol) if hole[2] > times[first]]
    # A single missing bar in a hundred changes no pattern
    if sum(bars for bars, *_ in holes) > 0.01 * (len(df) - first):
        start, end = (format_epoch_utc(epoch, timespec="minutes") for epoch in max(holes)[1:])
        elsewhere = f" and in {len(holes) - 1} other place(s)" if len(holes) > 1 else ""
        warnings.append(
            f"Data quality warning: bars are missing from {start} to {end}{elsewhere}. "
            "Patterns across a hole are unreliable."
        )
    return warnings
