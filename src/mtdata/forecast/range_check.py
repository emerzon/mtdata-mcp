"""Did the range of a method hold in the past, and how wide should it have been?

On past prices of 15 markets, correcting the width with the errors of past forecasts made the 90%
ranges of ordinary methods a little worse, because the errors are partly chance: 1 to 2.5% with 50
forecasts, 0 to 0.6% with 200. For a method that errs much more than prices move, it paid off:
the ranges of the seasonal naive method got 1 to 9% better with 50 forecasts, and 1 to 11% with 200.
"""

import math
from typing import Any, Dict, Iterable

import numpy as np

from ..shared.constants import DEFAULT_FORECAST_METHOD
from .forecast_registry import QUICK_METHODS

# Corrections from 10 past forecasts made ranges 8% worse, from 20 forecasts 3.5%.
FEWEST_TESTS = 20
_USUAL_TESTS, _MOST_TESTS = 50, 200
# Old bars take time to load, so tests of long horizons cover no more than this many, or 50 forecasts.
_TESTED_BARS = 10_000


def how_many_tests(method: str, params: Any, spacing: int) -> int:
    """Past forecasts that show how well a range holds. 200 of them take a few seconds with a fast method."""
    if method in QUICK_METHODS or (method == DEFAULT_FORECAST_METHOD and not params):
        return min(_MOST_TESTS, max(_USUAL_TESTS, _TESTED_BARS // spacing))
    return _USUAL_TESTS


def check_range(tests: Iterable[Dict[str, Any]], alpha: float) -> Dict[str, Any]:
    """Compare past prices with the range that each forecast had at the time.

    ``width_factor`` is what the width has to be multiplied with, so that prices would
    have ended outside with a chance of ``alpha``. It is missing if there are too few tests.
    """
    tests = list(tests)
    out: Dict[str, Any] = {"past_forecasts": len(tests)}
    if not tests:
        return out
    forecast, actual, lower, upper = (
        np.log([test[key] for test in tests]) for key in ("forecast", "actual", "lower_price", "upper_price")
    )
    missed = actual - forecast
    with np.errstate(divide="ignore", invalid="ignore"):
        needed = np.abs(missed) / np.where(missed < 0, forecast - lower, upper - forecast)
    needed = np.sort(np.where(missed == 0, 0.0, needed), axis=None)
    out["past_prices"] = needed.size
    out["inside_pct"] = round(100 * float(np.mean(needed <= 1)), 1)
    out["expected_pct"] = round(100 * (1 - alpha), 1)
    rank = math.ceil((needed.size + 1) * (1 - alpha))
    if len(tests) >= FEWEST_TESTS and rank <= needed.size and np.isfinite(needed[rank - 1]):
        out["width_factor"] = round(float(needed[rank - 1]), 3)
    return out


def corrected_range(payload: Dict[str, Any], factor: float) -> Dict[str, Any]:
    """The same forecast with a range that is ``factor`` times as wide."""
    forecast = np.asarray(payload["forecast_price"], dtype=float)
    bounds = {
        key: (forecast * (np.asarray(payload[key], dtype=float) / forecast) ** factor).tolist()
        for key in ("lower_price", "upper_price")
    }
    return {**payload, **bounds, "interval_method": "past_errors"}
