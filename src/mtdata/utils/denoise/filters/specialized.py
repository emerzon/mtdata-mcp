"""Specialized filters: Kalman, Hampel, bilateral, TV denoising."""
import math
from typing import Any, Dict

import numpy as np
import pandas as pd

try:
    from skimage.restoration import denoise_tv_chambolle as _denoise_tv_chambolle
except Exception:
    _denoise_tv_chambolle = None  # type: ignore[assignment]

from ..base import _series_like, register_filter, usual_size, window_batches


def kalman_weight(params: Dict[str, Any]) -> float:
    """The weight of the newest price once the filter has settled. Only the ratio of the two variances matters."""
    return 2 / (1 + math.sqrt(1 + 4 * params['measurement_var'] / params['process_var']))


def _exponential(x: np.ndarray, weight: float) -> np.ndarray:
    return pd.Series(x).ewm(alpha=weight, adjust=False).mean().to_numpy()


@register_filter('kalman')
def _denoise_kalman_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    # With fixed variances, a settled Kalman filter is an exponential average, and its smoother averages back again.
    weight = kalman_weight(params)
    y = _exponential(x, weight)
    if causality == 'zero_phase':
        y = _exponential(y[::-1], weight)[::-1]
    return _series_like(s, y)


def _robust_kalman(x: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """A Kalman filter for prices with Student-t noise: the less a price is expected, the less it counts."""
    weight, nu = kalman_weight(params), params['nu']
    usual = usual_size(np.r_[np.nan, x[1:] - _exponential(x, weight)[:-1]])
    process = params['process_var'] / params['measurement_var']
    variance = weight  # that of the settled filter, in units of the noise like ``process``
    y = np.empty(len(x))
    y[0] = state = x[0]
    for bar in range(1, len(x)):
        surprise = x[bar] - state
        noise = (nu + (surprise / usual[bar]) ** 2) / (nu + 1) if usual[bar] > 0 else 1.0
        variance += process
        gain = variance / (variance + noise)
        variance *= 1 - gain
        y[bar] = state = state + gain * surprise
    return y


@register_filter('kalman_robust')
def _denoise_kalman_robust_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    y = _robust_kalman(x, params)
    if causality == 'zero_phase':
        y = 0.5 * (y + _robust_kalman(x[::-1], params)[::-1])
    return _series_like(s, y)


@register_filter('hampel')
def _denoise_hampel_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    # With the spread of the window itself as measure, 10.5% of ordinary bars counted as spikes, now 3.4%. Of added
    # spikes of 10 usual moves, 88% are found, and 99% of 20 (6 timeframes of 7 markets, the same on 7 others).
    centered = causality == 'zero_phase'
    window = params['window'] | 1 if centered else params['window']
    medians = pd.Series(x).rolling(window, min_periods=1, center=centered).median().to_numpy()
    usual = usual_size(np.diff(x, prepend=np.nan), centered=centered, fewest=20)
    return _series_like(s, np.where(np.abs(x - medians) > params['n_sigmas'] * usual, medians, x))


@register_filter('bilateral')
def _denoise_bilateral_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    """Average nearby bars, with less weight for prices that are far from the present one."""
    centered = causality == 'zero_phase'
    radius = max(1, round(params['sigma_s'] * params['truncate']))
    bars = np.arange(-radius, radius + 1 if centered else 1)
    closeness = np.exp(-0.5 * (bars / params['sigma_s']) ** 2)
    # With 2 usual moves, a change halves as with a plain average, and a jump over 6 moves passes at once: 1% of it is
    # missing, against 69% (6 timeframes of 7 markets, the same on 7 others).
    unit = params['sigma_r'] * usual_size(np.diff(x, prepend=np.nan), centered=centered)
    unit = np.where(unit > 0, unit, np.inf)
    padded = np.pad(x, (radius, radius if centered else 0), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(bars))
    y = np.empty(len(x))
    for batch in window_batches(windows):
        near = windows[batch]
        weights = np.nan_to_num(closeness * np.exp(-0.5 * ((near - x[batch, None]) / unit[batch, None]) ** 2))
        y[batch] = (weights * np.nan_to_num(near)).sum(axis=1) / weights.sum(axis=1)
    return _series_like(s, y)


def _tv_denoise_1d(
    x: np.ndarray,
    weight: float,
    n_iter: int = 50,
    tol: float = 1e-4,
) -> np.ndarray:
    if weight <= 0:
        return x
    n = len(x)
    if n < 3:
        return x
    if _denoise_tv_chambolle is None:
        raise RuntimeError("TV denoise requires scikit-image")
    try:
        y = _denoise_tv_chambolle(
            x,
            weight=float(weight),
            eps=float(max(tol, 1e-12)),
            max_num_iter=max(1, int(n_iter)),
            channel_axis=None,
        )
    except TypeError:
        y = _denoise_tv_chambolle(
            x,
            weight=float(weight),
            eps=float(max(tol, 1e-12)),
            n_iter_max=max(1, int(n_iter)),
        )
    return np.asarray(y, dtype=float)


@register_filter('tv')
def _denoise_tv_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    del causality
    weight = params.get('weight', params.get('lambda', 'auto'))
    if weight == 'auto' or weight is None:
        scale = float(np.std(x))
        weight_val = 0.1 * scale if scale > 0 else 1.0
    else:
        weight_val = float(weight)
    n_iter = int(params.get('n_iter', 50))
    tol = float(params.get('tol', 1e-4))
    y = _tv_denoise_1d(x, weight=weight_val, n_iter=n_iter, tol=tol)
    return _series_like(s, y)
