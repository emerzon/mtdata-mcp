"""Statistics that several tools share, and tests of whether a result could be chance."""

import math
import warnings
from collections.abc import Sequence
from statistics import mean
from typing import Any, List, NamedTuple, Optional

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


def _t_test(values: np.ndarray, alternative: str = "two-sided") -> Any:
    from scipy.stats import ttest_1samp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Equal values leave no doubt about their mean.
        return ttest_1samp(values, 0.0, alternative=alternative)


def mean_confidence_interval(
    values: np.ndarray, confidence: float = 0.95
) -> Optional[tuple[float, float]]:
    """Student t interval for the mean of independent observations."""
    if len(values) < 2:
        return None
    low, high = _t_test(values).confidence_interval(confidence)
    return float(low), float(high)


def positive_mean_p_value(values: np.ndarray) -> Optional[float]:
    """One-sided t-test: how likely is a mean this high if the true mean is zero."""
    if len(values) < 2:
        return None
    p_value = float(_t_test(values, "greater").pvalue)
    return 1.0 if math.isnan(p_value) else p_value  # All values are zero.


class MeanTest(NamedTuple):
    """A mean, the interval that holds the true one, and the chance that the true one is above zero."""

    value: float
    low: float
    high: float
    chance_above_zero: float


def lopsided_mean_test(values: np.ndarray, confidence: float = 0.95) -> Optional[MeanTest]:
    """Test the mean of values such as results of trades, which are often small gains and few large losses, or the reverse.

    A t-test expects both sides to look alike. On random prices, it called the trades of our built-in rules profitable in
    0.1 to 7.4% of cases and unprofitable in 0.7 to 6.7%, instead of 2.5% each. This test allows for skewness and fat
    tails (Bailey and Lopez de Prado call it the probabilistic Sharpe ratio): 1.6 to 4.1% and 1.9 to 2.9%. Without at
    least four values that differ, there is nothing to test.
    """
    from scipy.stats import kurtosis, norm, skew

    count, spread = len(values), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if count < 4 or spread <= 1e-12:
        return None
    mean = float(values.mean())
    ratio = mean / spread
    lopsided = skew(values, bias=False) * ratio
    tails = (kurtosis(values, fisher=False, bias=False) - 1.0) / 4.0 * ratio**2
    error = spread * math.sqrt(max(1.0 - lopsided + tails, 1e-12) / (count - 1))
    margin = float(norm.isf((1.0 - confidence) / 2.0)) * error
    return MeanTest(mean, mean - margin, mean + margin, float(norm.cdf(mean / error)))


class Correlation(NamedTuple):
    """A correlation, the interval that holds the true one, and how likely chance alone gives such a value."""

    value: float
    low: float
    high: float
    p_value: float


def correlation_test(x: np.ndarray, y: np.ndarray, confidence: float = 0.95) -> Optional[Correlation]:
    """Correlate series whose volatility changes, as that of markets does. None if one of them never moves.

    Fisher's interval assumes a constant volatility. With volatility in waves, it missed true correlations from 0.5 to
    0.9 in a fifth of cases instead of 5%. This one takes the error on his scale from the observations, like the HC3
    errors of a regression, and missed them in about 5%. Give it ranks for a rank correlation.
    """
    from scipy.stats import t

    n = len(x)
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    a, b = ((values - values.mean()) / values.std() for values in (x, y))
    r = min(1.0, max(-1.0, float((a * b).mean())))
    sizes = (a * a + b * b) / 2
    others = 1 - (1 + sizes) / n  # The weight of all others. Each observation pulls the estimate toward itself.
    nothing_known = Correlation(r, -1.0, 1.0, 1.0)
    if others.min() < 1e-9:
        return nothing_known  # One observation holds all of the movement.
    if 1 - abs(r) < 1e-12:
        return Correlation(*[math.copysign(1.0, r)] * 3, 0.0)
    error = math.sqrt((((a * b - r * sizes) / others) ** 2).sum()) / n / (1 - r * r)
    if error == 0:
        return nothing_known
    center, margin = math.atanh(r), float(t.isf((1 - confidence) / 2, n - 2)) * error
    p_value = float(2 * t.sf(abs(center) / error, n - 2))
    return Correlation(r, math.tanh(center - margin), math.tanh(center + margin), p_value)


def holm_adjusted(p_values: Sequence[float]) -> List[float]:
    """Raise p-values for the number of tests, among which some look good by luck."""
    if len(p_values) < 2:
        return [float(value) for value in p_values]
    from statsmodels.stats.multitest import multipletests

    return [float(value) for value in multipletests(p_values, method="holm")[1]]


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
