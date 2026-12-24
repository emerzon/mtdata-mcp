"""Signal decomposition filters: EMD, EEMD, CEEMDAN, VMD, SSA."""
import logging
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds as _truncated_svd

_logger = logging.getLogger(__name__)

from ..base import DenoiseExecutionError, _series_like, register_filter
from ..parameters import mode_indices as _coerce_mode_indices
from ..parameters import validate_decomposition_workspace

_SSA_DEFAULT_MAX_WINDOW = 256


# PyEMD brings matplotlib along, which takes a second, so these libraries wait until a filter needs them.
def _EMD(**options: Any) -> Any:
    from PyEMD import EMD

    return EMD(**options)


def _EEMD(**options: Any) -> Any:
    from PyEMD import EEMD

    return EEMD(**options)


def _CEEMDAN(**options: Any) -> Any:
    from PyEMD import CEEMDAN

    return CEEMDAN(**options)


def _VMD(*values: Any) -> Any:
    from vmdpy import VMD

    return VMD(*values)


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
    validate_decomposition_workspace("ssa", n, window=L)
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


def _observed_modes(raw: Any, length: int, method: str, *, count: Optional[int] = None) -> np.ndarray:
    """Require a real, sample-aligned matrix before selecting or summing modes."""
    modes = np.asarray(raw)
    if modes.ndim == 1:
        modes = modes[None, :]
    if modes.ndim != 2 or not modes.size or modes.dtype.kind not in "fiu" or not np.isfinite(modes).all():
        raise DenoiseExecutionError(f"{method} did not return finite real modes.")
    if count is not None and modes.shape == (length, count) and length != count:
        modes = modes.T
    if modes.shape[1] != length or (count is not None and modes.shape[0] != count):
        raise DenoiseExecutionError(f"{method} returned incompatible mode dimensions {modes.shape}.")
    return modes.astype(float, copy=False)


def _vmd_energy_selection(modes: np.ndarray, omega: Any, ratio: float) -> List[int]:
    """Accumulate mode energy in ascending final center-frequency order."""
    count = len(modes)
    frequencies = np.asarray(omega)
    if frequencies.ndim == 2 and frequencies.size:
        # vmdpy returns iterations x modes, including when the matrix is square.
        if frequencies.shape[1] == count:
            frequencies = frequencies[-1]
        elif frequencies.shape[0] == count:
            frequencies = frequencies[:, -1]
    if frequencies.shape != (count,) or frequencies.dtype.kind not in "fiu" or not np.isfinite(frequencies).all():
        raise DenoiseExecutionError("VMD requires one finite final frequency per mode for energy selection.")
    order = np.argsort(frequencies, kind="stable")
    scale = np.abs(modes).max()
    if scale == 0 or ratio == 1:
        return order.tolist()
    energy = np.sum(np.square(modes / scale), axis=1)
    cumulative = np.cumsum(energy[order])
    stop = int(np.searchsorted(cumulative, ratio * cumulative[-1])) + 1
    return order[:stop].tolist()


def _vmd_denoise(
    x: np.ndarray,
    alpha: float,
    tau: float,
    k: int,
    dc: int,
    init: int,
    tol: float,
    keep_modes: Optional[Any],
    drop_modes: Optional[Any],
    keep_ratio: Optional[float],
) -> np.ndarray:
    k_val = max(1, int(k))
    validate_decomposition_workspace("vmd", len(x), k=k_val)
    # vmdpy discards the last sample of odd-length inputs. Extend the
    # boundary before decomposition, then discard only that extension.
    working = np.pad(x, (0, 1), mode="edge") if len(x) % 2 else x
    u, _, omega = _VMD(working, float(alpha), float(tau), k_val, int(dc), int(init), float(tol))
    modes = _observed_modes(u, len(working), "VMD", count=k_val)[:, :len(x)]
    idx_all = list(range(modes.shape[0]))
    keep_modes = _resolve_modes(keep_modes, k_val)
    drop_modes = _resolve_modes(drop_modes, k_val)
    if keep_modes:
        idx_sel = keep_modes
    elif keep_ratio is not None and drop_modes is None:
        idx_sel = _vmd_energy_selection(modes, omega, keep_ratio)
    else:
        drop_set = set(drop_modes if drop_modes is not None else [k_val - 1])
        idx_sel = [i for i in idx_all if i not in drop_set]
    if not idx_sel:
        raise DenoiseExecutionError("VMD requires at least one retained mode.")
    return modes[idx_sel].sum(axis=0)


@register_filter('vmd')
def _denoise_vmd_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    del causality
    alpha = float(params.get('alpha', 2000.0))
    tau = float(params.get('tau', 0.0))
    k = int(params.get('k', params.get('K', 5)))
    dc = int(params.get('dc', 0))
    init = int(params.get('init', 1))
    tol = float(params.get('tol', 1e-7))
    keep_modes = params.get('keep_modes')
    drop_modes = params.get('drop_modes')
    keep_ratio = params.get('keep_ratio', 'auto')
    if keep_ratio in ('auto', None):
        scaled = np.ldexp(x, -math.frexp(float(np.max(np.abs(x))))[1])
        denom = float(np.std(scaled - scaled[0]))
        noise_level = float(np.std(np.diff(scaled))) / denom if denom > 0 else 0.0
        keep_ratio_val = 0.9 - 0.2 * min(1.0, noise_level)
        keep_ratio_val = max(0.7, min(0.95, keep_ratio_val))
    else:
        keep_ratio_val = float(keep_ratio)
    y = _vmd_denoise(
        x,
        alpha=alpha,
        tau=tau,
        k=k,
        dc=dc,
        init=init,
        tol=tol,
        keep_modes=keep_modes,
        drop_modes=drop_modes,
        keep_ratio=keep_ratio_val,
    )
    return _series_like(s, y)


def _denoise_emd_family_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
    *,
    method: str,
) -> pd.Series:
    del causality
    backend = {"emd": _EMD, "eemd": _EEMD, "ceemdan": _CEEMDAN}[method]
    xnp = np.asarray(x, dtype=float)
    max_imfs = params.get('max_imfs', 'auto')
    if isinstance(max_imfs, str) and max_imfs == 'auto':
        k = int(max(2, min(10, round(math.log2(len(xnp))))))
    else:
        k = int(max_imfs)
    if method == 'emd':
        emd = backend()
        imfs = emd.emd(xnp, max_imf=k)
    else:
        noise_strength = float(params.get('noise_strength', 0.2))
        trials = int(params.get('trials', 100))
        validate_decomposition_workspace(method, len(xnp), max_imfs=k, trials=trials)
        random_state = params.get('random_state')
        # PyEMD accepts arbitrary kwargs, but only these method-specific
        # controls change the noise. A seeded run needs a single RNG stream.
        options = {"noise_width" if method == "eemd" else "epsilon": noise_strength}
        if random_state is not None:
            options["parallel"] = False
        ensemble = backend(trials=trials, **options)
        if random_state is not None:
            ensemble.noise_seed(int(random_state))
        imfs = getattr(ensemble, method)(xnp, max_imf=k)
    imfs = _observed_modes(imfs, len(xnp), method)
    resid = xnp - imfs.sum(axis=0)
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


@register_filter('emd')
def _denoise_emd_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _denoise_emd_family_series(s, x, params, causality, method='emd')


@register_filter('eemd')
def _denoise_eemd_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _denoise_emd_family_series(s, x, params, causality, method='eemd')


@register_filter('ceemdan')
def _denoise_ceemdan_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _denoise_emd_family_series(s, x, params, causality, method='ceemdan')
