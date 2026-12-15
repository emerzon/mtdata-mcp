"""Scale-free numerical preparation for time-series statistics."""

import math

import numpy as np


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
