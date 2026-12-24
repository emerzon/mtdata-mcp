"""Prices for the barrier tests, and the places where the tools look for them."""

import numpy as np
import pandas as pd

SHARED = "mtdata.forecast.barriers_shared"
SIMULATORS = "mtdata.forecast.barrier_paths"
RESEARCH = {"as_of": "2025-01-01"}
START = 1_700_006_400  # midnight UTC
FREE = {"spread_bps": 0, "commission_bps": 0, "slippage_bps": 0}


def bars(closes, *, seconds=3600, candles=False):
    """Bars with these closes. ``candles`` adds an open, a high and a low."""
    closes = np.asarray(closes, dtype=float)
    frame = pd.DataFrame({"time": START + float(seconds) * np.arange(len(closes)), "close": closes})
    if candles:
        opens = np.r_[closes[0], closes[:-1]]
        frame["open"], frame["high"], frame["low"] = opens, np.maximum(opens, closes), np.minimum(opens, closes)
    return frame


def walk(count=600, *, seed=3, sigma=0.002, growth=0.0, last=100.0, **shape):
    """Bars of a random walk whose average price grows by ``growth`` per bar and that ends at ``last``."""
    returns = np.random.default_rng(seed).normal(growth - sigma**2 / 2, sigma, count)
    closes = np.exp(np.cumsum(returns))
    return bars(closes / closes[-1] * last, **shape)


def climb(count=500, *, step=0.002, **shape):
    """Bars that rise by the same rate every time."""
    return bars(np.exp(np.arange(count) * step), **shape)


def pair_table(result):
    """The pairs of an answer as a table."""
    return pd.DataFrame(result["ranked_candidates"])
