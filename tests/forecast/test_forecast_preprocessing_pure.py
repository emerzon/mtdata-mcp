"""Tests for src/mtdata/forecast/forecast_preprocessing.py — pure preprocessing helpers."""
import math
import re

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.exceptions import UnknownFeatureColumnError
from mtdata.forecast.forecast_preprocessing import (
    _create_dow_features,
    _create_fourier_features,
    _create_hour_features,
    _process_include_specification,
    prepare_features,
)
from mtdata.forecast.requests import ForecastGenerateRequest


def _make_ohlcv_df(n: int = 10) -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame for testing."""
    return pd.DataFrame({
        "time": np.arange(n, dtype=float) * 3600,
        "open": np.random.default_rng(0).uniform(1.0, 2.0, n),
        "high": np.random.default_rng(1).uniform(1.0, 2.0, n),
        "low": np.random.default_rng(2).uniform(1.0, 2.0, n),
        "close": np.random.default_rng(3).uniform(1.0, 2.0, n),
        "volume": np.random.default_rng(4).integers(100, 1000, n),
    })


class TestProcessIncludeSpecification:
    def test_ohlcv_default(self):
        df = _make_ohlcv_df()
        cols = _process_include_specification(df, {"include": "ohlcv"})
        assert "open" in cols
        assert "high" in cols
        assert "low" in cols
        assert "volume" in cols
        assert "close" not in cols  # close excluded (it's the target)

    def test_comma_separated(self):
        df = _make_ohlcv_df()
        cols = _process_include_specification(df, {"include": "open,volume"})
        assert cols == ["open", "volume"]

    def test_list_input(self):
        df = _make_ohlcv_df()
        cols = _process_include_specification(df, {"include": ["open", "high"]})
        assert cols == ["open", "high"]

    def test_explicit_close_is_selected(self):
        df = _make_ohlcv_df()
        cols = _process_include_specification(df, {"include": ["close", "open"]})
        assert cols == ["close", "open"]

    def test_time_is_rejected_instead_of_silently_discarded(self):
        df = _make_ohlcv_df()
        with pytest.raises(ValueError, match="time.*cannot be used"):
            _process_include_specification(df, {"include": ["time", "open"]})

    def test_nonexistent_columns_are_rejected(self):
        df = _make_ohlcv_df()
        with pytest.raises(UnknownFeatureColumnError) as exc_info:
            _process_include_specification(df, {"include": "nonexistent"})
        assert exc_info.value.error_code == "unknown_feature_column"
        assert exc_info.value.unknown_columns == ["nonexistent"]
        assert "open" in exc_info.value.available_columns
        assert "volume" in exc_info.value.available_columns

    def test_mixed_known_and_unknown_columns_are_rejected(self):
        df = _make_ohlcv_df()
        with pytest.raises(UnknownFeatureColumnError) as exc_info:
            _process_include_specification(df, {"include": "open nonexistent"})
        assert exc_info.value.unknown_columns == ["nonexistent"]

    def test_empty_config_does_not_implicitly_enable_observed_features(self):
        df = _make_ohlcv_df()
        cols = _process_include_specification(df, {})
        assert cols == []


class TestCreateFourierFeatures:
    def test_basic(self):
        t_train = np.arange(24, dtype=float)
        t_future = np.arange(24, 30, dtype=float)
        tr_feats, tf_feats, col_names = _create_fourier_features("fourier:24", t_train, t_future)
        assert len(tr_feats) == 2  # sin and cos
        assert len(tf_feats) == 2
        assert len(col_names) == 2
        assert tr_feats[0].shape == (24,)
        assert tf_feats[0].shape == (6,)
        assert "fx_sin_24" in col_names
        assert "fx_cos_24" in col_names

    def test_bad_period_is_rejected(self):
        t_train = np.arange(10, dtype=float)
        t_future = np.arange(5, dtype=float)
        with pytest.raises(ValueError, match="positive integer period"):
            _create_fourier_features("fourier:abc", t_train, t_future)


class TestCreateHourFeatures:
    def test_basic(self):
        # Epoch timestamps for hours 0-23 on a known day
        base = 1704067200  # 2024-01-01 00:00 UTC
        t_train = np.array([base + i * 3600 for i in range(24)])
        t_future = np.array([base + 24 * 3600])
        hrs_tr, hrs_tf = _create_hour_features(t_train, t_future)
        assert hrs_tr is not None
        assert hrs_tr[0] == 0.0
        assert hrs_tr[12] == 12.0
        assert hrs_tf[0] == 0.0  # next day hour 0


class TestCreateDowFeatures:
    def test_basic(self):
        # 2024-01-01 is Monday (dow=0)
        base = 1704067200
        t_train = np.array([base + i * 86400 for i in range(7)])
        t_future = np.array([base + 7 * 86400])
        dow_tr, dow_tf = _create_dow_features(t_train, t_future)
        assert dow_tr is not None
        assert dow_tr[0] == 0.0  # Monday
        assert dow_tr[6] == 6.0  # Sunday


def test_prepare_features_rejects_unknown_explicit_include():
    df = _make_ohlcv_df(20)
    future_times = [float(df["time"].iloc[-1]) + 3600]
    with pytest.raises(UnknownFeatureColumnError) as exc_info:
        prepare_features(
            df,
            {"include": "rsi_14"},
            future_times,
            1,
            parse_kv_or_json=lambda value: value,
        )
    assert "rsi_14" in exc_info.value.unknown_columns


def test_prepare_features_uses_explicit_close_with_causal_lag():
    df = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0],
            "close": [100.0, 101.0, 102.0],
        }
    )

    training, future, info = prepare_features(
        df,
        {
            "include": ["close"],
            "observed_future_policy": "carry_forward",
        },
        [4.0, 5.0],
        2,
        parse_kv_or_json=lambda value: value,
    )

    # Nothing is known before the first bar, so it gets the average instead of a zero.
    assert training[:, 0].tolist() == [100.5, 100.0, 101.0]
    assert future[:, 0].tolist() == [102.0, 102.0]
    assert info["include_columns"] == ["close"]
    assert info["selected_columns"] == ["close"]
    assert info["observed_feature_lag_bars"] == 1


@pytest.fixture
def bars():
    rng = np.random.default_rng(4)
    close = 1.1 * np.exp(rng.normal(0, 1e-3, 300).cumsum())
    return pd.DataFrame({
        "time": 1_700_000_000.0 + 3600 * np.arange(300), "open": close, "high": close * 1.001, "low": close * 0.999,
        "close": close, "tick_volume": rng.integers(500, 4000, 300), "real_volume": 0,
    })


def _prepare(bars, features, **settings):
    return prepare_features(bars.copy(), features, [2e9, 2e9 + 3600], 2, target=bars["close"], **settings)


def test_the_shorthand_has_one_volume(bars):
    """It had the number of ticks twice, and a traded volume of zero."""
    for volumes, name in (
        (bars, "tick_volume"), (bars.assign(volume=bars["tick_volume"]), "volume"), (bars.assign(real_volume=7.0), "real_volume"),
    ):
        assert _prepare(volumes, {"include": "ohlcv"})[2]["selected_columns"] == ["open", "high", "low", name]


def test_bars_before_the_first_value_of_an_indicator_teach_nothing(bars):
    """They had zeros, which look like real values: 200 of 500 for ema(200) at a price of 1.08."""
    training, future, info = _prepare(bars, {"indicators": "ema(100),rsi(14)"})
    average = bars["close"].ewm(span=100, adjust=False).mean()
    assert np.ptp(training[:99, 0]) == 0 and abs(training[0, 0] / average[100:].mean() - 1) < 0.001
    assert training[150:, 0].std() > 0 and training[150, 0] != training[0, 0]
    assert future[0, 0] == future[1, 0] and future[0, 0] != training[-1, 0]
    assert "100 of 300 bars come before the first value of an indicator" in info["warnings"][0]
    assert "warnings" not in _prepare(bars, {"indicators": "rsi(14)", "observed_future_policy": "carry_forward"})[2]


def test_a_reduction_learns_from_complete_rows_only(bars):
    features = {"indicators": "ema(100),rsi(14)", "include": "tick_volume"}
    training, future, info = _prepare(bars, features, dimred_method="pca", dimred_params={"n_components": 2})
    assert (training.shape, future.shape, info["dimred_n_features"]) == ((300, 2), (2, 2), 2)
    np.testing.assert_allclose(training[0], 0, atol=1e-9)  # Nothing is known yet: the average row.
    np.testing.assert_allclose(training[100:].mean(axis=0), 0, atol=1e-9)
    assert abs(training[1:100].mean(axis=0)).max() > 0.01
    assert info["selected_columns"] == ["pca0", "pca1"] and info["dimred_params"] == {"n_components": 2}
    kept = _prepare(bars, features, dimred_method="selectkbest", dimred_params={"k": 1})[2]
    assert kept["selected_columns"] == ["ema_100"] or kept["selected_columns"] == ["EMA_100"]


def test_a_reduction_needs_columns(bars):
    with pytest.raises(ValueError, match="dimred reduces the columns of include and indicators, and there are none"):
        _prepare(bars, {"future_covariates": "hour"}, dimred_method="pca")


def test_features_without_any_value_are_named(bars):
    with pytest.raises(ValueError, match="EMA_300 has values on 0 of 300 bars.*Raise lookback or shorten the indicator"):
        _prepare(bars, {"indicators": "ema(300)"})


@pytest.mark.parametrize(("features", "problem"), [
    ({"indicator": "rsi(14)"}, "features has no setting 'indicator'. Do you mean indicators?"),
    ({"include": "open", "xyz": 1}, "features has no setting 'xyz'. There are indicators, ti, include"),
    ({"include": "open", "observed_future_policy": "zero"}, "observed_future_policy can only be carry_forward, not 'zero'"),
    ("nonsense", "use JSON or complete key=value pairs"),
])
def test_wrong_settings_of_features_are_named(bars, features, problem):
    """A misspelled name led to an error about something else, and extra ones were ignored."""
    with pytest.raises(ValueError, match=re.escape(problem)):
        _prepare(bars, features)
    if isinstance(features, dict):
        with pytest.raises(ValueError, match=re.escape(problem)):
            ForecastGenerateRequest(symbol="EURUSD", method="mlf_lightgbm", features=features)

