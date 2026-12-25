"""Bars for the tests of forecast methods."""

from functools import partial

import numpy as np
import pandas as pd

MINUTE, HOUR, DAY = 60, 3_600, 86_400
MONDAY = 1_796_601_600  # 2026-12-07


def bars_every(seconds: int, closes, volume=500.0) -> pd.DataFrame:
    """Bars without a pause until Monday at midnight, each with one price only."""
    closes = np.asarray(closes, dtype=float)
    bars = pd.DataFrame({
        "time": MONDAY - seconds * np.arange(len(closes), 0, -1.0), "open": closes, "high": closes, "low": closes,
        "close": closes, "tick_volume": volume,
    })
    bars.attrs["volume_source"] = "tick_volume"
    return bars


hourly = partial(bars_every, HOUR)


def random_walk(count: int = 400, *, price: float = 1.1, size: float = 1e-3, seed: int = 1) -> np.ndarray:
    return price * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, size, count)))
