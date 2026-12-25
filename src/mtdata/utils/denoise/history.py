"""How many earlier bars a filter needs, so that its values do not depend on where the loaded data begin."""

import math
from typing import Any, Dict

import numpy as np
from scipy.signal import butter

from .base import USUAL_BARS
from .filters.moving_average import ema_alpha
from .filters.specialized import kalman_weight

# The first loaded value may keep this share of its weight.
_SEED_WEIGHT = 1e-8


def _settling_bars(loss: float) -> int:
    """Return when nothing is left of a start value that loses this share of its weight with each bar."""
    return math.ceil(math.log(_SEED_WEIGHT) / math.log1p(-loss)) if loss < 1 else 0


def filter_history(method: str, params: Dict[str, Any], causality: str) -> tuple[int, int]:  # noqa: C901
    """Return how many bars a filter needs before the first value that counts, and how many it needs to run at all.

    ``params`` are normalized.
    """
    centered = causality == "zero_phase"
    if method == "ema":
        return _settling_bars(ema_alpha(params)), 0
    if method == "supersmoother":
        return _settling_bars(-math.expm1(-math.sqrt(2) * math.pi / params["period"])), 0
    if method == "butterworth":
        poles = butter(params["order"], params["cutoff"], btype=params["btype"], output="zpk")[1]
        padding = 0
        if centered:
            padding = 1 + (3 * (len(poles) + 1) if params["padlen"] is None else params["padlen"])
        return max(_settling_bars(1 - float(np.abs(poles).max())), padding), padding
    if method == "kalman":
        return _settling_bars(kalman_weight(params)), 0
    if method == "kalman_robust":  # Off by 1e-4 bar ranges at most in 206 stored windows, compared with 3,200 bars.
        return _settling_bars(kalman_weight(params)) + USUAL_BARS, 0
    if method == "kama":
        return 10 * params["window"], 0
    if method == "whittaker":
        # An order-d difference needs d+1 observations.
        return params["order"], params["order"] + 1
    if method == "hampel":
        return params["window"] + USUAL_BARS, 0
    if method in {"sma", "median", "beta"}:
        return params["window"] // 2 if centered else params["window"] - 1, 0
    if method == "savgol":
        width = params["window"] | 1
        return (width - 1, width) if centered else (params["window"], 0)
    if method == "gaussian":
        return int(params["sigma"] * params["truncate"] + 0.5), 0
    if method == "bilateral":
        return max(1, round(params["sigma_s"] * params["truncate"])) + USUAL_BARS, 0
    if method in {"stl", "ssa"}:
        # Aim for two cycles (STL) or a full-width trajectory (SSA). Both
        # backends need more history than the requested period/window.
        width = params["period"] if method == "stl" else params["window"]
        return 2 * width - 1, max(4 if method == "ssa" else 3, width + 1)
    return 0, 0
