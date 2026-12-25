"""Slow curves through a price: Whittaker and Hodrick-Prescott, L1 trend, total variation, beta and Gaussian."""
import math
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import factorized, spsolve

from ..base import _series_like, register_filter, usual_size, window_batches


def _differences(length: int, order: int) -> sparse.csc_matrix:
    """The matrix that takes the differences of a series ``order`` times."""
    weights = [(-1.0) ** (order - k) * math.comb(order, k) for k in range(order + 1)]
    return sparse.diags(weights, range(order + 1), shape=(length - order, length), format="csc")


@register_filter('hp')
@register_filter('whittaker')
def _denoise_whittaker_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    """Hodrick and Prescott's trend is Whittaker's curve of order 2 under another name."""
    order = params.get('order', 2)
    if len(x) <= order:
        return s
    bends = _differences(len(x), order)
    curve = spsolve(sparse.eye(len(x), format="csc") + params['lamb'] * (bends.T @ bends), x - x[0])
    return _series_like(s, x[0] + curve)


@register_filter('l1_trend')
def _denoise_l1_trend_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    """Straight lines through the price with few bends (Kim and others, 2009), found by alternating directions."""
    unit, limit = np.abs(np.diff(x)).mean(), params['lamb']
    if len(x) < 4 or unit == 0 or limit == 0:
        return s
    prices = (x - x[0]) / unit
    # On 4 markets with 200 to 5,000 bars, 1,000 steps with this weight come within 0.01% of the best result, and the
    # newest value within 0.004 usual moves. 50 steps with a weight of 1 left a bend at nearly every bar.
    weight = 3 * limit if params['rho'] == 'auto' else params['rho']
    bends = _differences(len(x), 2)
    solve = factorized(sparse.eye(len(x), format="csc") + weight * (bends.T @ bends))
    kept = rest = np.zeros(len(x) - 2)
    for _ in range(params['n_iter']):
        y = solve(prices + weight * (bends.T @ (kept - rest)))
        rest = rest + bends @ y
        kept = np.sign(rest) * np.maximum(np.abs(rest) - limit / weight, 0)
        rest = rest - kept
    return _series_like(s, x[0] + unit * y)


@register_filter('tv')
def _denoise_tv_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    from skimage.restoration import denoise_tv_chambolle

    unit = np.abs(np.diff(x)).mean()
    if unit == 0:
        return s
    y = denoise_tv_chambolle((x - x[0]) / unit, params['weight'], eps=params['tol'], max_num_iter=params['n_iter'])
    return _series_like(s, x[0] + unit * y)


@register_filter('beta')
def _denoise_beta_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    """The value with the least sum of distances to the prices of a window, each to the power of ``beta``.

    That is the mean for 2 and the median for 1.
    """
    centered, power = causality == 'zero_phase', params['beta']
    before, after = (params['window'] // 2,) * 2 if centered else (params['window'] - 1, 0)
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (before, after), constant_values=np.nan), before + after + 1,
    )
    near = params['eps'] * usual_size(np.diff(x, prepend=np.nan), centered=centered)
    near = np.where(near > 0, near, params['eps'])
    y = np.empty(len(x))
    for batch in window_batches(windows):
        prices, tolerance = windows[batch], near[batch]
        known = np.isfinite(prices)
        best = np.nanmean(prices, axis=1) if power > 1 else np.nanmedian(prices, axis=1)
        moving = np.ones(len(best), dtype=bool)
        for _ in range(params['n_iter']):
            weights = np.where(known, (np.abs(prices - best[:, None]) + tolerance[:, None]) ** (power - 2), 0.0)
            better = (weights * np.where(known, prices, 0.0)).sum(axis=1) / weights.sum(axis=1)
            better, step = np.where(moving, better, best), np.abs(better - best)
            best, moving = better, moving & (step > tolerance)
        y[batch] = best
    return _series_like(s, y)


@register_filter('gaussian')
def _denoise_gaussian_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _series_like(s, gaussian_filter1d(x, params['sigma'], mode=params['mode'], truncate=params['truncate']))
