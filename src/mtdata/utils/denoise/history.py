"""How many earlier bars a filter needs, so that its values do not depend on where the loaded data begin."""

import math
from typing import Any, Dict

import numpy as np
from scipy.signal import butter

from .filters.moving_average import ema_alpha

# The first loaded value may keep this share of its weight.
_SEED_WEIGHT = 1e-8
# These filters estimate the noise from all bars before a value, so they settle slowly after price jumps. With half as
# many bars or fewer, 11% and 12% of 64 windows were off by more than 0.05 average bar ranges, measured against 6,000
# bars. With these numbers it was 3%, and none of 54 windows of 7 other markets.
_KALMAN_BARS = {"kalman": 800, "kalman_robust": 3000}


def _settling_bars(loss: float) -> int:
    """Return when nothing is left of a start value that loses this share of its weight with each bar."""
    return math.ceil(math.log(_SEED_WEIGHT) / math.log1p(-loss)) if loss < 1 else 0


def filter_history(method: str, params: Dict[str, Any], causality: str) -> tuple[int, int]:  # noqa: C901
    """Return how many bars a filter needs before the first value that counts, and how many it needs to run at all.

    ``params`` are normalized. ``preaverage`` never settles: its first bars shift all later values.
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
    if method in _KALMAN_BARS:
        return _KALMAN_BARS[method], 0
    if method == "kama":
        return 10 * params["window"], 0
    if method in {"lms", "rls", "whittaker"}:
        # The adaptive predictor needs a full lag vector before its first
        # estimate. An order-d difference also needs d+1 observations.
        order = params["order"]
        settled = 0
        if method == "lms":
            settled = max(50, 10 * order)
        elif method == "rls":
            settled = _settling_bars(1 - (0.99 if params["lambda_"] == "auto" else params["lambda_"]))
        return max(order, settled), order + 1
    if method in {"sma", "median", "hampel", "beta"}:
        return params["window"] // 2 if centered else params["window"] - 1, 0
    if method in {"savgol", "preaverage"}:
        width = params["window"] | 1
        return (width - 1, width) if method == "savgol" and centered else (params["window"], 0)
    if method == "gaussian":
        return int(params["sigma"] * params["truncate"] + 0.5), 0
    if method == "bilateral":
        return max(1, round(params["sigma_s"] * params["truncate"])), 0
    if method in {"stl", "ssa"}:
        # Aim for two cycles (STL) or a full-width trajectory (SSA). Both
        # backends need more history than the requested period/window.
        width = params["period"] if method == "stl" else params["window"]
        return 2 * width - 1, max(4 if method == "ssa" else 3, width + 1)
    return 0, 0
