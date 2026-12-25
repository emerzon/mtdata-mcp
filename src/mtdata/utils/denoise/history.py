"""How many bars a filter needs, so that its values do not depend on where the loaded data begin."""

import math
from typing import Any, Dict, NamedTuple

import numpy as np
from scipy.signal import butter

from .base import USUAL_BARS
from .filters.moving_average import ema_alpha
from .filters.specialized import kalman_weight

# The first loaded value may keep this share of its weight.
_SEED_WEIGHT = 1e-8
# These filters judge their window as a whole, for example by the noise in it. With 1,000 bars instead of 4,000, the
# newest 20 values of wavelet, emd, tv and l1_trend differed by up to 2 average bar ranges in 95 stored windows. So they
# always get the same window up to the last bar.
_WHOLE_WINDOW = {"emd", "l1_trend", "lowpass_fft", "ssa", "stl", "tv", "wavelet", "wavelet_packet"}
WINDOW_BARS = 2000


class History(NamedTuple):
    """Bars that a filter needs before the first value that counts, and at least to run at all.

    ``window`` is set for filters that have to get the same number of bars each time, counted from the last one.
    """

    before: int
    least: int = 0
    window: int = 0


def _settling_bars(loss: float) -> int:
    """Return when nothing is left of a start value that loses this share of its weight with each bar."""
    return math.ceil(math.log(_SEED_WEIGHT) / math.log1p(-loss)) if loss < 1 else 0


def _curve_memory(params: Dict[str, Any]) -> int:
    """How far a change of one price reaches along Whittaker's curve."""
    order = params.get("order", 2)
    return math.ceil(
        -math.log(_SEED_WEIGHT) * params["lamb"] ** (1 / (2 * order)) / math.sin(math.pi / (2 * order))
    ) + order


def filter_history(method: str, params: Dict[str, Any], causality: str) -> History:  # noqa: C901
    """Say how many bars a filter needs. ``params`` are normalized."""
    centered = causality == "zero_phase"
    if method in _WHOLE_WINDOW or method == "loess" and params["it"]:
        least, whole = 0, WINDOW_BARS
        if method == "stl":  # It averages each season over ``seasonal`` periods, half of them later ones.
            least = params["period"] + 1
            whole = max(whole, 2 * (params["seasonal"] or 7) * params["period"])
        elif method == "ssa":
            least, whole = params["window"] + 1, max(whole, 2 * params["window"])
        elif method == "loess":
            whole = max(whole, 2 * params["window"])
        return History(0, least, whole)
    if method == "ema":
        return History(_settling_bars(ema_alpha(params)))
    if method == "kalman":
        return History(_settling_bars(kalman_weight(params)))
    if method == "kalman_robust":  # Off by 1e-4 bar ranges at most in 206 stored windows, compared with 3,200 bars.
        return History(_settling_bars(kalman_weight(params)) + USUAL_BARS)
    if method == "supersmoother":
        return History(_settling_bars(-math.expm1(-math.sqrt(2) * math.pi / params["period"])))
    if method == "butterworth":
        poles = butter(params["order"], params["cutoff"], btype=params["btype"], output="zpk")[1]
        padding = 0
        if centered:
            padding = 1 + (3 * (len(poles) + 1) if params["padlen"] is None else params["padlen"])
        return History(max(_settling_bars(1 - float(np.abs(poles).max())), padding), padding)
    if method == "kama":  # It hardly moves while a price goes back and forth, and then forgets nothing.
        return History(10 * max(params["window"], params["slow"]))
    if method in {"hp", "whittaker"}:
        return History(_curve_memory(params), params.get("order", 2) + 1)
    if method == "savgol":
        width = params["window"] | 1
        return History(width - 1, width) if centered else History(params["window"])
    if method == "gaussian":
        return History(int(params["sigma"] * params["truncate"] + 0.5))
    if method == "bilateral":
        return History(max(1, round(params["sigma_s"] * params["truncate"])) + USUAL_BARS)
    return History(params["window"] + (USUAL_BARS if method in {"beta", "hampel"} else 0))
