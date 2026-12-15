"""Scale-free numerical preparation for time-series statistics."""

import math
from statistics import mean

import numpy as np


def sample_mean(values: np.ndarray) -> float:
    """Mean of nonempty finite observations, even when their sum overflows."""
    try:
        return math.fsum(values) / len(values)
    except OverflowError:
        # Exact ratios also preserve small residuals after cancellation.
        return float(mean(map(float, values)))


def sample_median(values: np.ndarray) -> float:
    """Avoid overflow averaging an even sample's two central observations."""
    left, right = (len(values) - 1) // 2, len(values) // 2
    middle = np.partition(values, (left, right))[left:right + 1]
    return sample_mean(middle)


def population_std(values: np.ndarray) -> float:
    """Scale before squaring and remove any large common price offset."""
    exponent = math.frexp(float(np.max(np.abs(values))))[1]
    scaled = np.ldexp(values, -exponent)
    deviation = float(np.std(scaled - scaled[0], ddof=0))
    return math.ldexp(min(deviation, float(np.max(np.abs(scaled)))), exponent)


def centered_observations(values: np.ndarray) -> np.ndarray:
    """Center a finite sample without overflow or an absolute variance floor."""
    if not values.size:
        return values.copy()
    # A power of two preserves adjacent representable prices. Remove the
    # offset before averaging so a large common level cannot absorb the mean.
    exponent = math.frexp(float(np.max(np.abs(values))))[1]
    scaled = np.ldexp(values, -exponent)
    shifted = scaled - scaled[0]
    centered = shifted - shifted.mean()
    scale = np.max(np.abs(centered))
    return centered / scale if scale else centered
