"""Made-up price bars for the pattern tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOUR = 3600
START = 1_700_000_000 // HOUR * HOUR


def bars_through(points: list[tuple[int, float]], *, wick: float = 0.0, timeframe: str = "H1") -> pd.DataFrame:
    """Bars that walk in a straight line from one ``(bar, price)`` point to the next."""
    index, prices = zip(*points)
    close = np.interp(np.arange(index[0], index[-1] + 1), index, prices)
    return bars(np.r_[close[0], close[:-1]], close, wick=wick, timeframe=timeframe)


def random_bars(count: int, seed: int, *, timeframe: str = "H1") -> pd.DataFrame:
    """Bars of a random walk, with wicks."""
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.4, count))
    return bars(np.r_[close[0], close[:-1]], close, wick=np.abs(rng.normal(0.0, 0.2, (2, count))), timeframe=timeframe)


def bars(open_: np.ndarray, close: np.ndarray, *, wick=0.0, timeframe: str = "H1") -> pd.DataFrame:
    above, below = np.broadcast_to(np.asarray(wick, dtype=float), (2, close.size)) if np.ndim(wick) else (wick, wick)
    frame = pd.DataFrame(
        {
            "time": START + HOUR * np.arange(close.size, dtype=float),
            "open": open_,
            "high": np.maximum(open_, close) + above,
            "low": np.minimum(open_, close) - below,
            "close": close,
            "tick_volume": np.full(close.size, 100.0),
        }
    )
    frame.attrs["timeframe"] = timeframe
    return frame
