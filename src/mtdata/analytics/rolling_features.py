"""Features of the last returns before each bar, by which clustering tells kinds of markets apart."""

import numbers
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

_MINIMAL_FEATURE_COLUMNS = (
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


def _normalize_window_size(window_size: int) -> int:
    if isinstance(window_size, (bool, np.bool_)):
        raise ValueError("window_size must be a positive integer")
    if isinstance(window_size, numbers.Integral):
        window_size_i = int(window_size)
    elif isinstance(window_size, float):
        if not window_size.is_integer():
            raise ValueError("window_size must be a positive integer")
        window_size_i = int(window_size)
    else:
        try:
            window_size_f = float(window_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("window_size must be a positive integer") from exc
        if not window_size_f.is_integer():
            raise ValueError("window_size must be a positive integer")
        window_size_i = int(window_size_f)
    if window_size_i <= 0:
        raise ValueError("window_size must be a positive integer")
    return window_size_i


def _rolling_approximate_entropy(windows: np.ndarray, *, m: int, r: float) -> np.ndarray:
    """Approximate entropy of every window, as tsfresh defines it."""
    row_count, width = windows.shape
    if width <= m + 1:
        return np.zeros(row_count, dtype=float)

    tolerance = float(r) * np.std(windows, axis=1)

    def _phi(template_width: int) -> np.ndarray:
        templates = np.lib.stride_tricks.sliding_window_view(
            windows,
            template_width,
            axis=1,
        )
        template_count = templates.shape[1]
        out = np.empty(row_count, dtype=float)
        # Bound the pairwise temporary to roughly tens of MB on long inputs.
        chunk_size = max(1, 1_000_000 // max(1, template_count**2 * template_width))
        for start in range(0, row_count, chunk_size):
            stop = min(row_count, start + chunk_size)
            chunk = templates[start:stop]
            distances = np.max(
                np.abs(chunk[:, :, None, :] - chunk[:, None, :, :]),
                axis=3,
            )
            counts = np.sum(
                distances <= tolerance[start:stop, None, None],
                axis=1,
            )
            out[start:stop] = np.mean(
                np.log(counts / float(template_count)),
                axis=1,
            )
        return out

    return np.abs(_phi(m) - _phi(m + 1))


def _extract_minimal_rolling_features(
    series: np.ndarray,
    *,
    window_size: int,
) -> pd.DataFrame:
    """Compute the fixed regime feature set without exploding rolling rows."""
    values = np.asarray(series, dtype=float).reshape(-1)
    n = values.size
    if n < window_size:
        return pd.DataFrame()

    windows = np.lib.stride_tricks.sliding_window_view(values, window_size)
    valid_rows = np.isfinite(windows).all(axis=1)
    valid_windows = windows[valid_rows]
    features = np.full((windows.shape[0], len(_MINIMAL_FEATURE_COLUMNS)), np.nan)
    if valid_windows.size:
        width = valid_windows.shape[1]
        means = np.mean(valid_windows, axis=1)
        centered = valid_windows - means[:, None]
        variances = np.mean(centered**2, axis=1)

        def _autocorrelation(lag: int) -> np.ndarray:
            if width < lag:
                return np.full(valid_windows.shape[0], np.nan)
            numerator = np.sum(
                centered[:, : width - lag] * centered[:, lag:],
                axis=1,
            )
            result = np.full(valid_windows.shape[0], np.nan)
            usable = ~np.isclose(variances, 0.0)
            result[usable] = numerator[usable] / (
                float(width - lag) * variances[usable]
            )
            return result

        time_values = np.arange(width, dtype=float)
        centered_time = time_values - np.mean(time_values)
        time_sum_squares = float(np.sum(centered_time**2))
        if time_sum_squares > 0.0:
            slopes = (valid_windows @ centered_time) / time_sum_squares
        else:
            slopes = np.full(valid_windows.shape[0], np.nan)
        if width > 2 and time_sum_squares > 0.0:
            fitted = means[:, None] + slopes[:, None] * centered_time[None, :]
            residual_sum_squares = np.sum((valid_windows - fitted) ** 2, axis=1)
            slope_stderr = np.sqrt(
                residual_sum_squares / float(width - 2) / time_sum_squares
            )
        elif width == 2:
            slope_stderr = np.zeros(valid_windows.shape[0], dtype=float)
        else:
            slope_stderr = np.full(valid_windows.shape[0], np.nan)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            skewness = scipy_skew(valid_windows, axis=1, bias=False)
            kurtosis = scipy_kurtosis(
                valid_windows,
                axis=1,
                fisher=True,
                bias=False,
            )

        computed = np.column_stack(
            (
                variances,
                _autocorrelation(1),
                _autocorrelation(3),
                _rolling_approximate_entropy(valid_windows, m=2, r=0.5),
                slopes,
                slope_stderr,
                np.mean(np.abs(np.diff(valid_windows, axis=1)), axis=1),
                skewness,
                kurtosis,
            )
        )
        features[valid_rows] = computed

    full = np.full((n, len(_MINIMAL_FEATURE_COLUMNS)), np.nan)
    full[window_size - 1 :] = features
    return pd.DataFrame(full, columns=_MINIMAL_FEATURE_COLUMNS)


def extract_rolling_features(series: np.ndarray, window_size: int = 20) -> pd.DataFrame:
    """Describe the window that ends at each row of a 1D series by nine features of its size, shape and dynamics.

    Rows before the first full window are NaN. The answer is empty if the series is shorter than one window.
    """
    window_size = _normalize_window_size(window_size)
    if len(series) < window_size:
        return pd.DataFrame()
    return _extract_minimal_rolling_features(series, window_size=window_size)
