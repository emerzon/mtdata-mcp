from dataclasses import dataclass
from typing import Any, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..utils.freshness import find_holes
from ..utils.time import format_epoch_utc


def compute_atr_sma(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int,
) -> np.ndarray:
    """SMA of true range over ``period`` (min_periods = max(2, period//2))."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = min(h.size, l.size, c.size)
    if n <= 0:
        return np.asarray([], dtype=float)
    h = h[:n]
    l = l[:n]
    c = c[:n]
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    win = max(2, int(period))
    try:
        return (
            pd.Series(tr)
            .rolling(win, min_periods=max(2, win // 2))
            .mean()
            .to_numpy(dtype=float)
        )
    except (TypeError, ValueError):
        return tr.astype(float)


# The size of a usual bar comes from the newest bars, so many of them, and the tool gives the detectors so many bars
# before the period whose patterns it lists. So a pattern does not depend on the look-back: of 855 recent chart
# patterns on 15 markets, 23% were the same with 150 and 300 bars before, and 99% are now.
WINDOW_BARS = 300
# Smallest swing, in median ATR(14) of the bars. 3 ATR give 6 to 7 swings per 100 bars and legs of 5 ATR on every
# timeframe from M5 to D1 (second half of 13 markets, chosen on the first half); 1.5 ATR give 22 to 24 wiggles.
DEFAULT_SWING_ATR = 3.0
# In shorter legs the wave rules and Fibonacci ratios would compare single bars.
MIN_LEG_BARS = 5


@dataclass(frozen=True)
class Swing:
    """A turning point of the price."""

    index: int
    kind: Literal["high", "low"]
    price: float
    confirmed_at: Optional[int] = None  # bar that proved the turn; None while the point can still move


Prices = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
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


def median_atr_share(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """Median ATR(14) of the newest bars as a share of the price: the unit for swing sizes and distances. 0 with too
    few bars. Measured in price, it would be too small for the latest bars of a market that has doubled."""
    atr = compute_atr_sma(*(np.log(prices[-WINDOW_BARS:]) for prices in (high, low, close)), 14)
    atr = atr[np.isfinite(atr)]
    return float(np.median(atr)) if atr.size else 0.0


def find_swings(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    min_move: float,
    smoothed: Optional[Prices] = None,
) -> List[Swing]:
    """Turning points with a move of at least ``min_move``, a share of the price, on both sides. Highs and lows
    follow each other in turn. ``smoothed`` prices can decide which legs there are; the turning points stay real.

    A bar counts as two prices, its low first if it closed up, else its high first. The last swing is the
    extreme of the leg that is still running, so nothing has confirmed it yet.
    """
    if not min_move > 0:
        return []
    if smoothed is not None:
        return _real_turns(find_swings(*smoothed, min_move), high, low)
    rising = close >= open_
    path = np.empty(2 * close.size)
    path[0::2] = np.where(rising, low, high)
    path[1::2] = np.where(rising, high, low)
    logs = np.log(path)
    found = sorted(
        [(int(at), "high") for at in find_peaks(logs, prominence=min_move)[0]]
        + [(int(at), "low") for at in find_peaks(-logs, prominence=min_move)[0]]
    )
    # Two highs or two lows in a row are the same price twice: keep the first.
    turns = [turn for before, turn in zip([(0, "")] + found, found) if turn[1] != before[1]]
    if not turns:
        return []

    swings: List[Swing] = []
    for (at, kind), (until, _) in zip(turns, turns[1:] + [(path.size - 1, "")]):
        away = np.abs(logs[at : until + 1] - logs[at])
        confirmed = at + int(np.argmax(away >= min_move))
        swings.append(Swing(at // 2, kind, float(path[at]), confirmed // 2))
    at, kind = turns[-1]
    rest = path[at:]
    at += int(np.argmin(rest) if kind == "high" else np.argmax(rest))
    swings.append(Swing(at // 2, "low" if kind == "high" else "high", float(path[at])))
    return swings


def _real_turns(swings: Sequence[Swing], high: np.ndarray, low: np.ndarray) -> List[Swing]:
    """Swings of smoothed prices, moved to the highest or lowest real price between their neighbours. A filter lags
    behind it, and its own prices were never traded."""
    real: List[Swing] = []
    for swing, following in zip(swings, [*swings[1:], None]):
        # A bar can hold a high and a low, but not two highs
        begin = max([other.index + step for step, other in enumerate(reversed(real[-2:]))], default=0)
        end = high.size if following is None else following.index + 1
        if begin >= end:
            break  # the last leg has no bar of its own
        prices, find = (high, np.argmax) if swing.kind == "high" else (low, np.argmin)
        index = begin + int(find(prices[begin:end]))
        confirmed_at = None if swing.confirmed_at is None else max(index, swing.confirmed_at)
        real.append(Swing(index, swing.kind, float(prices[index]), confirmed_at))
    return real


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


def data_quality_warnings(  # noqa: C901
    df: Any,
    *,
    symbol: Optional[str] = None,
    timeframe_seconds: Optional[float] = None,
) -> list[str]:
    warnings: list[str] = []
    if not isinstance(df, pd.DataFrame) or len(df) < 3:
        return warnings

    close_col = "close" if "close" in df.columns else ("Close" if "Close" in df.columns else None)
    if close_col is not None:
        try:
            close = pd.to_numeric(df[close_col], errors="coerce").to_numpy(dtype=float, copy=False)
        except Exception:
            close = np.asarray([], dtype=float)
        close = close[np.isfinite(close)]
        if close.size >= 3:
            steps = np.abs(np.diff(close))
            if steps.size > 0:
                zero_share = float(np.mean(steps <= 1e-12))
                if zero_share >= 0.6:
                    warnings.append("Data quality warning: repeated close prices dominate the sample.")
                elif float(np.nanmax(steps)) <= 1e-12:
                    warnings.append("Data quality warning: close prices are nearly flat across the sample.")

    if timeframe_seconds is not None and float(timeframe_seconds) > 0:
        time_col = "time" if "time" in df.columns else ("Time" if "Time" in df.columns else None)
        if time_col is not None:
            try:
                times = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float, copy=False)
            except Exception:
                times = np.asarray([], dtype=float)
            holes = find_holes(times[np.isfinite(times)], float(timeframe_seconds), symbol)
            # A single missing bar in a hundred changes no pattern
            if sum(bars for bars, *_ in holes) > 0.01 * len(df):
                start, end = (format_epoch_utc(epoch, timespec="minutes") for epoch in max(holes)[1:])
                elsewhere = f" and in {len(holes) - 1} other place(s)" if len(holes) > 1 else ""
                warnings.append(
                    f"Data quality warning: bars are missing from {start} to {end}{elsewhere}. "
                    "Patterns across a hole are unreliable."
                )

    return warnings
