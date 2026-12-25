"""Bars for the tests of forecast methods."""

import numpy as np
import pandas as pd

HOUR = 3600
MONDAY = 1_796_601_600  # 2026-12-07


def hourly(closes, volume=500.0) -> pd.DataFrame:
    """One bar per hour without a pause, each with one price only."""
    closes = np.asarray(closes, dtype=float)
    bars = pd.DataFrame({
        "time": MONDAY - HOUR * np.arange(len(closes), 0, -1.0), "open": closes, "high": closes, "low": closes,
        "close": closes, "tick_volume": volume,
    })
    bars.attrs["volume_source"] = "tick_volume"
    return bars


def random_walk(count: int = 400, *, price: float = 1.1, size: float = 1e-3, seed: int = 1) -> np.ndarray:
    return price * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, size, count)))
