"""Turning points of a price, and the size of its usual bar."""

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

# The size of a usual bar comes from the newest bars, so many of them, and the tool gives the detectors so many bars
# before the period whose patterns it lists. So a pattern does not depend on the look-back: of 855 recent chart
# patterns on 15 markets, 23% were the same with 150 and 300 bars before, and 99% are now.
WINDOW_BARS = 300
# Smallest swing, in median ATR(14) of the bars. 3 ATR give 6 to 7 swings per 100 bars and legs of 5 ATR on every
# timeframe from M5 to D1 (second half of 13 markets, chosen on the first half); 1.5 ATR give 22 to 24 wiggles.
DEFAULT_SWING_ATR = 3.0


@dataclass(frozen=True)
class Swing:
    """A turning point of the price."""

    index: int
    kind: Literal["high", "low"]
    price: float
    confirmed_at: Optional[int] = None  # bar that proved the turn; None while the point can still move


Prices = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def median_atr_share(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """Median ATR(14) of the newest bars as a share of the price: the unit for swing sizes and distances. 0 with too
    few bars. Measured in price, it would be too small for the latest bars of a market that has doubled."""
    high, low, close = (np.log(prices[-WINDOW_BARS:]) for prices in (high, low, close))
    before = np.r_[close[:1], close[:-1]]
    ranges = pd.Series(np.maximum(high, before) - np.minimum(low, before))
    usual = ranges.rolling(14, min_periods=7).mean().dropna().median()
    return 0.0 if np.isnan(usual) else float(usual)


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
