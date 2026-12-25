"""Curves fitted to nearby prices: Savitzky-Golay, LOESS and STL."""
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.ndimage import correlate1d

from ..base import DenoiseExecutionError, _series_like, register_filter


def _polynomial_basis(length: int, degree: int) -> np.ndarray:
    """Orthonormal basis for a polynomial fit on equally spaced samples."""
    # Raw sample-index powers cause numerical rank loss even at moderate
    # window sizes. Only the projection onto the polynomial space matters.
    time = np.linspace(-1.0, 1.0, length)
    design = np.polynomial.legendre.legvander(time, degree)
    return np.linalg.qr(design, mode="reduced")[0]


def _savgol_causal(x: np.ndarray, window: int, order: int) -> np.ndarray:
    """Fit a polynomial to the last ``window`` prices, or as many as there are, and take its value at the newest."""
    y = x.copy()
    for bar in range(order + 1, min(len(x), window - 1)):
        basis = _polynomial_basis(bar + 1, order)
        y[bar] = basis[-1] @ (basis.T @ x[:bar + 1])
    if len(x) >= window:
        basis = _polynomial_basis(window, order)
        y[window - 1:] = np.lib.stride_tricks.sliding_window_view(x, window) @ (basis @ basis[-1])
    return y


@register_filter('savgol')
def _denoise_savgol_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    order, mode = params['polyorder'], params['mode']
    if causality != 'zero_phase':
        return _series_like(s, _savgol_causal(x, params['window'], order))
    window = params['window'] | 1
    if window > len(x):
        raise DenoiseExecutionError(f"savgol needs at least {window} bars for this window, got {len(x)}.")
    half = window // 2
    basis = _polynomial_basis(window, order)
    y = correlate1d(x, basis @ basis[half], mode="constant" if mode == "interp" else mode)
    if mode == "interp":
        y[:half] = basis[:half] @ (basis.T @ x[:window])
        y[-half:] = basis[-half:] @ (basis.T @ x[-window:])
    return _series_like(s, y)


@register_filter('loess')
def _denoise_loess_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    from statsmodels.nonparametric.smoothers_lowess import lowess

    share = min(1.0, params['window'] / len(x))
    y = lowess(x, np.arange(len(x), dtype=float), frac=share, it=params['it'], delta=params['delta'], return_sorted=False)
    return _series_like(s, y)


@register_filter('stl')
def _denoise_stl_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    from statsmodels.tsa.seasonal import STL

    if params['period'] >= len(x):
        raise DenoiseExecutionError(f"stl needs more bars than its period of {params['period']}, got {len(x)}.")
    given = {name: params[name] for name in ("seasonal", "trend", "low_pass") if params[name] is not None}
    # With lines between every tenth of a period, as in R, the day on M1 takes 0.2 s instead of 20. On 14 markets the
    # newest value moved by 0.03 usual one-bar moves at most, and no other by more than 0.4.
    step = max(1, params['period'] // 10)
    parts = STL(x, period=params['period'], robust=params['robust'], trend_jump=step, low_pass_jump=step, **given).fit()
    # Such as trend, or trend+resid. An underscore is as good as a plus.
    return _series_like(s, sum(getattr(parts, name) for name in params['component'].replace("_", "+").split("+")))
