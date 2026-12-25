"""Signal decomposition filters: EMD and SSA."""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds as _truncated_svd

from ..base import DenoiseExecutionError, _series_like, register_filter
from ..parameters import mode_indices as _coerce_mode_indices
from ..parameters import validate_ssa_workspace

_SSA_DEFAULT_MAX_WINDOW = 256


# PyEMD brings matplotlib along, which takes a second, so it waits until the filter needs it.
def _EMD(**options: Any) -> Any:
    from PyEMD import EMD

    return EMD(**options)


def _resolve_modes(value: Any, count: int) -> Optional[List[int]]:
    requested = _coerce_mode_indices(value)
    if requested is None:
        return None
    indices = [i + count if i < 0 else i for i in requested]
    if len(set(indices)) != len(indices) or any(i < 0 or i >= count for i in indices):
        raise DenoiseExecutionError(f"Mode indices {requested} must select distinct modes among {count} outputs.")
    return indices


def _ssa_denoise(
    x: np.ndarray,
    window: int,
    components: Optional[Any],
) -> np.ndarray:
    n = len(x)
    if n < 4:
        return x
    if np.all(x == x[0]):
        return x.copy()
    L = max(2, int(window))
    if L >= n:
        return x
    validate_ssa_workspace(n, L)
    K = n - L + 1
    # SSA is homogeneous. Scale before the SVD, energy and diagonal sums;
    # restore the original units only after averaging the anti-diagonals.
    exponent = math.frexp(float(np.max(np.abs(x))))[1]
    trajectory = np.lib.stride_tricks.sliding_window_view(np.ldexp(x, -exponent), L).T
    requested_rank: Optional[int] = None
    if components is None:
        requested_rank = min(2, min(trajectory.shape))
    elif isinstance(components, float) and 0 < components <= 1:
        requested_rank = None
    else:
        requested_rank = max(1, min(int(components), min(trajectory.shape)))

    if requested_rank is not None and requested_rank < min(trajectory.shape):
        try:
            U, s, Vt = _truncated_svd(
                trajectory,
                k=requested_rank,
                which="LM",
                return_singular_vectors=True,
                rng=0,
            )
            order = np.argsort(s)[::-1]
            U, s, Vt = U[:, order], s[order], Vt[order, :]
        except Exception:
            U, s, Vt = np.linalg.svd(trajectory, full_matrices=False)
    else:
        U, s, Vt = np.linalg.svd(trajectory, full_matrices=False)

    if components is None:
        r = min(2, len(s))
    elif isinstance(components, float) and 0 < components <= 1:
        total_energy = float(np.sum(s ** 2))
        if not math.isfinite(total_energy) or total_energy <= 0.0:
            raise DenoiseExecutionError("SSA did not return a positive finite spectrum.")
        energy = np.cumsum(s ** 2) / total_energy
        r = int(np.searchsorted(energy, components) + 1)
    else:
        r = int(components)
    r = max(1, min(r, len(s)))
    y = np.zeros(n, dtype=float)
    for component in range(r):
        y += np.convolve(
            U[:, component] * s[component],
            Vt[component, :],
            mode="full",
        )
    counts = np.convolve(np.ones(L), np.ones(K), mode="full")
    return np.ldexp(y / counts, exponent)


@register_filter('ssa')
def _denoise_ssa_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    del causality
    default_window = min(max(10, len(x) // 3), _SSA_DEFAULT_MAX_WINDOW)
    window = int(params.get('window', default_window))
    components = params.get('components')
    y = _ssa_denoise(x, window=window, components=components)
    return _series_like(s, y)


def _observed_modes(raw: Any, length: int, method: str) -> np.ndarray:
    """Require a real, sample-aligned matrix before selecting or summing modes."""
    modes = np.asarray(raw)
    if modes.ndim == 1:
        modes = modes[None, :]
    if modes.ndim != 2 or not modes.size or modes.dtype.kind not in "fiu" or not np.isfinite(modes).all():
        raise DenoiseExecutionError(f"{method} did not return finite real modes.")
    if modes.shape[1] != length:
        raise DenoiseExecutionError(f"{method} returned incompatible mode dimensions {modes.shape}.")
    return modes.astype(float, copy=False)


@register_filter('emd')
def _denoise_emd_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    del causality
    max_imfs = params.get('max_imfs', 'auto')
    if isinstance(max_imfs, str) and max_imfs == 'auto':
        k = int(max(2, min(10, round(math.log2(len(x))))))
    else:
        k = int(max_imfs)
    imfs = _observed_modes(_EMD().emd(x, max_imf=k), len(x), "EMD")
    resid = x - imfs.sum(axis=0)
    k_all = list(range(imfs.shape[0]))
    keep_imfs = _resolve_modes(params.get('keep_imfs'), len(k_all))
    drop_imfs = _resolve_modes(params.get('drop_imfs'), len(k_all))
    if keep_imfs:
        k_sel = keep_imfs
    else:
        drop = set(drop_imfs or [0])
        k_sel = [idx for idx in k_all if idx not in drop]
    y = resid + imfs[k_sel].sum(axis=0) if len(k_sel) > 0 else resid
    return _series_like(s, y)
