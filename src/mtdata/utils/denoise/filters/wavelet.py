"""Wavelet-based filters: standard DWT and wavelet packet denoising."""
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pywt

from ..base import (
    DenoiseExecutionError,
    DenoiseParameterError,
    _series_like,
    register_filter,
)
from ..parameters import COUNT_LIMITS


def _max_level(method: str, length: int, wavelet: pywt.Wavelet, level: Optional[int]) -> int:
    maximum = pywt.dwt_max_level(length, wavelet.dec_len)
    maximum = min(maximum, COUNT_LIMITS.get((method, "level"), maximum))
    if level is not None and level > maximum:
        raise DenoiseParameterError(
            method, "level", level, f"level <= {maximum} for this wavelet and {length} samples",
        )
    return maximum


def _noise(details: np.ndarray) -> float:
    """The noise in the finest details, if most of them hold nothing else."""
    return float(np.median(np.abs(details))) / 0.6745


def _usual_threshold(noise: float, length: int) -> float:
    return noise * np.sqrt(2 * np.log(length))


@register_filter('wavelet_packet')
def _denoise_wavelet_packet_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    maximum = _max_level("wavelet_packet", len(x), pywt.Wavelet(params['wavelet']), params['level'])
    level = params['level'] or min(3, maximum)
    if level < 1:
        return s
    packets = pywt.WaveletPacket(data=x, wavelet=params['wavelet'], mode="symmetric", maxlevel=level)
    nodes = packets.get_level(level, order="freq")
    noise, spread = _noise(packets["d"].data), float(np.std(x))
    scale = params['threshold_scale']
    if scale == "auto":
        scale = 1.2 + 0.8 * min(1.0, noise / spread) if spread > 0 else 1.2
    threshold = params['threshold']
    threshold = scale * (_usual_threshold(noise, len(x)) if threshold == "auto" else threshold)
    # Soft and garrote shrinkage divide by the coefficient magnitude.
    # At a zero threshold they are identity, even for zero coefficients.
    if threshold == 0 and params['mode'] not in {"greater", "less"}:
        return s
    for node in nodes[1:]:  # Frequency order puts the approximation first.
        node.data = pywt.threshold(node.data, threshold, mode=params['mode'])
    y = np.asarray(packets.reconstruct(update=False))
    if y.shape != x.shape:
        raise DenoiseExecutionError("Wavelet packet reconstruction does not match the input length.")
    return _series_like(s, y)


@register_filter('wavelet')
def _denoise_wavelet_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    wavelet, threshold = params['wavelet'], params['threshold']
    _max_level("wavelet", len(x), pywt.Wavelet(wavelet), params['level'])
    trend, *details = pywt.wavedec(x, wavelet, mode='symmetric', level=params['level'])
    if threshold == 'auto':
        threshold = _usual_threshold(_noise(details[-1]), len(x)) if details else 0
    if threshold == 0 and params['mode'] not in {"greater", "less"}:
        return s
    kept = [pywt.threshold(part, threshold, mode=params['mode']) for part in details]
    y = np.asarray(pywt.waverec([trend, *kept], wavelet, mode='symmetric'))
    # Symmetric DWT may reconstruct one extension sample for odd input.
    if y.shape not in {x.shape, (len(x) + len(x) % 2,)}:
        raise DenoiseExecutionError("Wavelet reconstruction does not match the input length.")
    return _series_like(s, y[:len(x)])
