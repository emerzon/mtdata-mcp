"""Features of the last returns before each bar, by which clustering tells kinds of markets apart."""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

# The names and definitions of tsfresh.
_FEATURES = (
    "value__variance",
    "value__autocorrelation__lag_1",
    "value__autocorrelation__lag_3",
    "value__approximate_entropy__m_2__r_0.5",
    'value__linear_trend__attr_"slope"',
    'value__linear_trend__attr_"stderr"',
    "value__mean_abs_change",
    "value__skewness",
    "value__kurtosis",
)


def _rolling_approximate_entropy(windows: np.ndarray, *, m: int, r: float) -> np.ndarray:
    """Approximate entropy of every window, as tsfresh defines it."""
    row_count = len(windows)
    tolerance = r * np.std(windows, axis=1)

    def _phi(template_width: int) -> np.ndarray:
        templates = np.lib.stride_tricks.sliding_window_view(windows, template_width, axis=1)
        template_count = templates.shape[1]
        out = np.empty(row_count, dtype=float)
        # Bound the pairwise temporary to roughly tens of MB on long inputs.
        chunk_size = max(1, 1_000_000 // (template_count**2 * template_width))
        for start in range(0, row_count, chunk_size):
            stop = min(row_count, start + chunk_size)
            chunk = templates[start:stop]
            distances = np.max(np.abs(chunk[:, :, None, :] - chunk[:, None, :, :]), axis=3)
            counts = np.sum(distances <= tolerance[start:stop, None, None], axis=1)
            out[start:stop] = np.mean(np.log(counts / float(template_count)), axis=1)
        return out

    return np.abs(_phi(m) - _phi(m + 1))


def extract_rolling_features(series: np.ndarray, window_size: int = 20) -> pd.DataFrame:
    """Describe the window that ends at each value of a series by nine features of its size, shape and dynamics.

    Rows before the first full window are NaN, and so are features that a window of equal values does not have. The
    answer is empty if the series is shorter than one window. A window has at least five values.
    """
    values = np.asarray(series, dtype=float)
    if len(values) < window_size:
        return pd.DataFrame()
    windows = np.lib.stride_tricks.sliding_window_view(values, window_size)
    means = np.mean(windows, axis=1)
    centered = windows - means[:, None]
    variances = np.mean(centered**2, axis=1)
    varies = ~np.isclose(variances, 0.0)

    def _autocorrelation(lag: int) -> np.ndarray:
        products = np.mean(centered[:, :-lag] * centered[:, lag:], axis=1)
        return np.divide(products, variances, out=np.full(len(windows), np.nan), where=varies)

    places = np.arange(window_size, dtype=float)
    places -= places.mean()
    spread = float(np.sum(places**2))
    slopes = (windows @ places) / spread
    residuals = centered - slopes[:, None] * places
    slope_errors = np.sqrt(np.sum(residuals**2, axis=1) / (window_size - 2) / spread)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skewness = scipy_skew(windows, axis=1, bias=False)
        kurtosis = scipy_kurtosis(windows, axis=1, fisher=True, bias=False)

    table = np.full((len(values), len(_FEATURES)), np.nan)
    table[window_size - 1:] = np.column_stack((
        variances,
        _autocorrelation(1),
        _autocorrelation(3),
        _rolling_approximate_entropy(windows, m=2, r=0.5),
        slopes,
        slope_errors,
        np.mean(np.abs(np.diff(windows, axis=1)), axis=1),
        skewness,
        kurtosis,
    ))
    return pd.DataFrame(table, columns=_FEATURES)
