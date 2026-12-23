"""Scale-free numerical preparation for time-series statistics."""

import math
from collections.abc import Iterable, Sequence
from decimal import Decimal
from statistics import mean
from typing import List, Optional

import numpy as np


def decimal_weighted_mean(values: Iterable[float], weights: Iterable[float]) -> Decimal:
    """Average paired observations with positive total weight in decimal units."""
    total = Decimal(0)
    weighted = Decimal(0)
    for value, weight in zip(values, weights, strict=True):
        volume = Decimal(str(weight))
        total += volume
        weighted += Decimal(str(value)) * volume
    return weighted / total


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


def mean_confidence_interval(
    values: np.ndarray, confidence: float = 0.95
) -> Optional[tuple[float, float]]:
    """Student t interval for the mean of independent observations."""
    from scipy.stats import t

    if len(values) < 2:
        return None
    center = sample_mean(values)
    margin = t.ppf((1.0 + confidence) / 2.0, len(values) - 1) * np.std(values, ddof=1) / math.sqrt(len(values))
    return float(center - margin), float(center + margin)


def positive_mean_p_value(values: np.ndarray) -> Optional[float]:
    """One-sided t-test: how likely is a mean this high if the true mean is zero."""
    from scipy.stats import t

    if len(values) < 2:
        return None
    center, spread = sample_mean(values), float(np.std(values, ddof=1))
    if spread == 0:
        return 0.0 if center > 0 else 1.0
    return float(t.sf(center * math.sqrt(len(values)) / spread, len(values) - 1))


def holm_adjusted(p_values: Sequence[float]) -> List[float]:
    """Raise p-values for the number of tests, among which some look good by luck."""
    from statsmodels.stats.multitest import multipletests

    return [float(value) for value in multipletests(p_values, method="holm")[1]] if len(p_values) else []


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
