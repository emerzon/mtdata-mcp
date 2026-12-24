"""Made-up price bars for the pattern tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mtdata.shared.constants import TIMEFRAME_SECONDS

START = 1_704_067_200  # a Monday, 00:00 UTC

# An impulse up from bar 12 to bar 74, then the three waves of a correction down to bar 120
WAVES = [
    (0, 100.0), (12, 90.0), (24, 102.0), (32, 95.0), (50, 118.0), (60, 108.0), (74, 125.0),
    (90, 110.0), (102, 119.0), (120, 100.0), (130, 108.0),
]


def bars_through(points: list[tuple[int, float]], *, timeframe: str = "H1") -> pd.DataFrame:
    """Bars that walk in a straight line from one ``(bar, price)`` point to the next."""
    index, prices = zip(*points)
    close = np.interp(np.arange(index[0], index[-1] + 1), index, prices)
    return bars(np.r_[close[0], close[:-1]], close, timeframe=timeframe)


def random_bars(count: int, seed: int, *, timeframe: str = "H1") -> pd.DataFrame:
    """Bars of a random walk, with wicks."""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.4, count))
    frame = bars(np.r_[close[0], close[:-1]], close, timeframe=timeframe)
    frame["high"] += np.abs(rng.normal(0.0, 0.2, count))
    frame["low"] -= np.abs(rng.normal(0.0, 0.2, count))
    return frame


def bars(open_: np.ndarray, close: np.ndarray, *, wick: float = 0.0, timeframe: str = "H1") -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "time": START + TIMEFRAME_SECONDS[timeframe] * np.arange(close.size, dtype=float),
            "open": open_,
            "high": np.maximum(open_, close) + wick,
            "low": np.minimum(open_, close) - wick,
            "close": close,
            "tick_volume": np.full(close.size, 100.0),
        }
    )
    frame.attrs["timeframe"] = timeframe
    return frame
