"""Translate annual public GBM inputs into log returns per simulation step."""

import math
from typing import Any

import numpy as np

from .barrier_constants import GBM_CALIBRATION_KEYS
from .common import annualization_context


def gbm_inputs(
    method: str, params: dict[str, Any], prices: np.ndarray, symbol: str, timeframe: str,
    times: Any = None,
) -> dict[str, float]:
    if not GBM_CALIBRATION_KEYS.intersection(params):
        return {}
    if method not in {"mc_gbm", "mc_gbm_bb"}:
        raise ValueError("GBM calibration requires method=mc_gbm or mc_gbm_bb.")
    bars, _ = annualization_context(timeframe, symbol, observed_times=times, observed_timeframe=timeframe)
    inputs = {}
    for name, scale in (("mu", bars), ("sigma", math.sqrt(bars))):
        if name in params:
            value = float(params[name])
            if not math.isfinite(value) or (name == "sigma" and value <= 0):
                raise ValueError("Annual GBM drift must be finite and volatility must be finite and positive.")
            inputs[name] = value / scale
    return inputs
