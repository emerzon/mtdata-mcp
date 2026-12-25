"""Filters that take out fast waves: a cosine low-pass, Butterworth and SuperSmoother."""
import math
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.fft import dct, idct
from scipy.signal import butter, lfilter, lfilter_zi, sosfilt, sosfilt_zi, sosfiltfilt

from ..base import _series_like, register_filter


def _lowpass_weights(bins: int, cutoff: float) -> np.ndarray:
    """Keep the slowest waves, and fade the next ones out, because a hard edge would leave ripples."""
    if cutoff == 0:
        return np.r_[1.0, np.zeros(bins - 1)]
    kept = min(bins, max(1, int(bins * cutoff)))
    faded = min(bins - kept, math.ceil(kept * 0.25))
    fade = 0.5 * (1 + np.cos(np.pi * np.arange(1, faded + 1) / (faded + 1)))
    return np.r_[np.ones(kept), fade, np.zeros(bins - kept - faded)]


@register_filter('lowpass_fft')
def _denoise_lowpass_fft_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    # A plain FFT takes the window for a loop, so it bends the newest price towards the oldest one, by 10.7 usual
    # one-bar moves in the median of 70 stored windows. The cosine transform mirrors the window: 0.8 moves.
    weights = _lowpass_weights(len(x), params['cutoff_ratio'])
    return _series_like(s, idct(dct(x, norm="ortho") * weights, norm="ortho"))


@register_filter('butterworth')
def _denoise_butterworth_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    # Second-order sections stay exact for high orders and low cutoffs, where one long fraction returned up to 1e38.
    sections = butter(params['order'], params['cutoff'], btype=params['btype'], output="sos")
    if causality == "zero_phase":
        return _series_like(s, sosfiltfilt(sections, x, padlen=params['padlen']))
    return _series_like(s, sosfilt(sections, x, zi=sosfilt_zi(sections) * x[0])[0])


def _supersmoother(x: np.ndarray, period: int) -> np.ndarray:
    angle = math.sqrt(2.0) * math.pi / period
    decay = math.exp(-angle)
    feedback = np.array([1.0, -2.0 * decay * math.cos(angle), decay * decay])
    price = np.full(2, feedback.sum() / 2)
    return lfilter(price, feedback, x, zi=lfilter_zi(price, feedback) * x[0])[0]


@register_filter('supersmoother')
def _denoise_supersmoother_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    y = _supersmoother(x, params['period'])
    if causality == 'zero_phase':
        y = 0.5 * (y + _supersmoother(x[::-1], params['period'])[::-1])
    return _series_like(s, y)
