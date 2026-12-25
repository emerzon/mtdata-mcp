"""Filters that split a price into parts and drop the fast ones: EMD and SSA."""
import math
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from ..base import DenoiseExecutionError, _series_like, register_filter
from ..parameters import validate_ssa_workspace


def _ssa(x: np.ndarray, window: int, components: Union[int, float]) -> np.ndarray:
    """Rebuild the prices from the strongest patterns of ``window`` bars: so many, or those that explain a share."""
    if window >= len(x) or np.ptp(x) == 0:
        return x
    validate_ssa_workspace(len(x), window)
    # The level of a price is nearly all of its energy: with it, a share of 0.999 kept one pattern in 82 of 84 windows.
    level = float(x.mean()) if isinstance(components, float) else 0.0
    x = x - level
    # Powers of two change no digit, and keep the squares of tiny and huge prices within the range of numbers.
    exponent = math.frexp(float(np.max(np.abs(x))))[1]
    patterns = np.lib.stride_tricks.sliding_window_view(np.ldexp(x, -exponent), window).T
    if isinstance(components, int) and components < min(patterns.shape):
        left, strength, right = svds(patterns, k=components, rng=0)
    else:
        left, strength, right = np.linalg.svd(patterns, full_matrices=False)
        if isinstance(components, float):
            energy = np.cumsum(strength ** 2)
            components = int(np.searchsorted(energy, components * energy[-1])) + 1
        left, strength, right = left[:, :components], strength[:components], right[:components]
    total = sum(np.convolve(a * size, b) for a, size, b in zip(left.T, strength, right))
    return level + np.ldexp(total / np.convolve(np.ones(window), np.ones(len(x) - window + 1)), exponent)


@register_filter('ssa')
def _denoise_ssa_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _series_like(s, _ssa(x, params['window'], params['components']))


def _positions(requested: List[int], count: int) -> List[int]:
    positions = [i + count if i < 0 else i for i in requested]
    if len(set(positions)) != len(positions) or not all(0 <= i < count for i in positions):
        raise DenoiseExecutionError(
            f"The price has {count} wave{'s' * (count > 1)}, numbered from 0. {requested} names one that does not exist, "
            "or the same one twice."
        )
    return positions


@register_filter('emd')
def _denoise_emd_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    from PyEMD import EMD  # It brings matplotlib along, which takes a second.

    unit = np.abs(np.diff(x)).mean()
    if unit == 0:
        return s
    count = params['max_imfs']
    if count == 'auto':
        count = min(10, max(2, round(math.log2(len(x)))))
    emd = EMD()
    emd.emd((x - x[0]) / unit, max_imf=count)  # It has absolute limits for what counts as flat.
    waves, trend = emd.get_imfs_and_residue()
    if not len(waves):
        return s  # A steady price has no waves. The library's plain answer calls the price itself one.
    if params['keep_imfs']:
        kept = _positions(params['keep_imfs'], len(waves))
    else:
        dropped = _positions(params['drop_imfs'] or [0], len(waves))
        kept = [i for i in range(len(waves)) if i not in dropped]
    return _series_like(s, x[0] + unit * (trend + waves[kept].sum(axis=0)))
