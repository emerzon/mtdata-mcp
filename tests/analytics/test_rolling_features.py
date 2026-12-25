from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.rolling_features import extract_rolling_features


def test_extract_rolling_features_returns_empty_for_short_series():
    out = extract_rolling_features(np.array([1.0, 2.0, 3.0]), window_size=5)

    assert isinstance(out, pd.DataFrame)
    assert out.empty


def test_equal_values_have_no_autocorrelation():
    values = np.random.default_rng(1).normal(size=60)
    values[20:40] = 0.3
    out = extract_rolling_features(values, window_size=10)

    assert out["value__autocorrelation__lag_1"].isna().sum() == 9 + 11
    assert out["value__variance"].isna().sum() == 9


def test_rolling_features_match_tsfresh_reference_values():
    series = np.arange(30, dtype=float) + np.sin(np.arange(30, dtype=float))

    out = extract_rolling_features(series, window_size=10)

    assert out.shape == (30, 9)
    assert out.iloc[:9].isna().all(axis=None)
    expected = {
        "value__variance": 8.884218201371812,
        "value__autocorrelation__lag_1": 0.7481041656494541,
        "value__autocorrelation__lag_3": 0.1405876012176145,
        "value__approximate_entropy__m_2__r_0.5": 0.2404008900485699,
        'value__linear_trend__attr_"slope"': 1.0122363318861707,
        'value__linear_trend__attr_"stderr"': 0.08081811516396234,
        "value__mean_abs_change": 1.0457909428046397,
        "value__skewness": 0.32050226884165134,
        "value__kurtosis": -1.0110468216353956,
    }
    for column, value in expected.items():
        assert out.loc[9, column] == pytest.approx(value, rel=1e-10, abs=1e-12)
