"""Extended coverage tests for forecast/forecast_preprocessing.py targeting uncovered lines."""
import math
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.forecast_preprocessing import (
    _add_technical_indicators,
    _build_calendar_features,
    _coerce_feature_config,
    _create_dow_features,
    _create_fourier_features,
    _create_hour_features,
    _prepare_base_data,
    _process_include_specification,
    prepare_features,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_df(n=50, seed=42):
    rng = np.random.RandomState(seed)
    epoch_start = 1_700_000_000
    return pd.DataFrame({
        "time": np.arange(epoch_start, epoch_start + n * 3600, 3600, dtype=float),
        "open": rng.uniform(1.0, 2.0, n),
        "high": rng.uniform(2.0, 3.0, n),
        "low": rng.uniform(0.5, 1.0, n),
        "close": rng.uniform(1.0, 2.0, n),
        "volume": rng.randint(100, 1000, n).astype(float),
        "tick_volume": rng.randint(10, 100, n).astype(float),
    })



# ===== _coerce_feature_config (lines 134-138) =============================

# ===== _add_technical_indicators (lines 193-199) ==========================

class TestAddTechnicalIndicators:
    def test_no_specs_returns_empty(self):
        df = _make_df(10)
        assert _add_technical_indicators(df, {}) == []

    def test_specs_parse_failure_is_rejected(self):
        df = _make_df(10)
        with pytest.raises(ValueError, match="could not be parsed"):
            _add_technical_indicators(
                df, {"indicators": "bad"},
                parse_ti_specs=MagicMock(side_effect=RuntimeError("boom")),
                apply_ta_indicators=MagicMock(),
            )

    def test_specs_apply_failure_is_rejected(self):
        df = _make_df(10)
        with pytest.raises(ValueError, match="could not be applied.*boom"):
            _add_technical_indicators(
                df, {"indicators": "rsi"},
                parse_ti_specs=MagicMock(return_value=[("rsi", [], {})]),
                apply_ta_indicators=MagicMock(side_effect=RuntimeError("boom")),
            )

    def test_fourier_future_continues_phase(self):
        tr, tf, cols = _create_fourier_features("fourier:4", np.arange(4), np.arange(2))
        assert cols == ["fx_sin_4", "fx_cos_4"]
        assert tf[0][0] == pytest.approx(0.0)
        assert tf[1][0] == pytest.approx(1.0)


# ===== _create_hour_features / _create_dow_features (282-283, 295-296) ====

class TestHourDowFeatures:
    def test_hour_features_valid(self):
        t = np.array([1_700_000_000, 1_700_003_600], dtype=float)
        hr_tr, hr_tf = _create_hour_features(t, t)
        assert hr_tr is not None
        assert hr_tf is not None

    def test_hour_features_exception(self):
        """Lines 282-283: exception → (None, None)."""
        hr_tr, hr_tf = _create_hour_features("bad", "bad")
        assert hr_tr is None and hr_tf is None

    def test_dow_features_valid(self):
        t = np.array([1_700_000_000, 1_700_086_400], dtype=float)
        d_tr, d_tf = _create_dow_features(t, t)
        assert d_tr is not None

    def test_dow_features_exception(self):
        """Lines 295-296: exception → (None, None)."""
        d_tr, d_tf = _create_dow_features("bad", "bad")
        assert d_tr is None and d_tf is None


# ===== _build_calendar_features (lines 311-314, 324-330, 349-408, 413-429)

class TestBuildCalendarFeatures:
    def _df_with_time(self, n=20):
        epoch = 1_700_000_000
        return pd.DataFrame({
            "time": np.arange(epoch, epoch + n * 3600, 3600, dtype=float),
            "close": np.random.RandomState(0).uniform(1, 2, n),
        })

    def test_no_future_covariates(self):
        df = self._df_with_time()
        cal, fut, cols = _build_calendar_features(df, {}, [])
        assert cal is None and fut is None and cols == []

    def test_fourier_token(self):
        """Lines 340-345: fourier:N token."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        cal, fut, cols = _build_calendar_features(df, {"future_covariates": "fourier:12"}, ft)
        assert cal is not None
        assert "fx_sin_12" in cols and "fx_cos_12" in cols

    def test_hour_token(self):
        """Lines 351-358."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        cal, fut, cols = _build_calendar_features(df, {"future_covariates": "hour"}, ft)
        assert "hr_sin" in cols

    def test_dow_token(self):
        """Lines 359-366."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        cal, _, cols = _build_calendar_features(df, {"future_covariates": "dow"}, ft)
        assert "dow_sin" in cols

    def test_month_token(self):
        """Lines 367-373."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "month"}, ft)
        assert "mo_sin" in cols

    def test_day_token(self):
        """Lines 374-380."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "day"}, ft)
        assert "dom_sin" in cols

    def test_doy_token(self):
        """Lines 381-387."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "doy"}, ft)
        assert "doy_sin" in cols

    def test_week_token(self):
        """Lines 388-394."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "week"}, ft)
        assert "woy_sin" in cols

    def test_minute_token(self):
        """Lines 395-401."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "minute"}, ft)
        assert "min_sin" in cols

    def test_mod_token(self):
        """Lines 402-408."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "mod"}, ft)
        assert "mod_sin" in cols

    def test_is_weekend_token(self):
        """Lines 409-412."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": "is_weekend"}, ft)
        assert "is_weekend" in cols

    def test_is_holiday_token_no_holidays_lib(self):
        """An explicitly requested holiday feature must fail if unavailable."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        with patch.dict("sys.modules", {"holidays": None}):
            with pytest.raises(ValueError, match="is_holiday.*could not be built"):
                _build_calendar_features(
                    df,
                    {"future_covariates": "is_holiday"},
                    ft,
                )

    def test_unknown_token_is_rejected(self):
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600]
        with pytest.raises(ValueError, match="Unknown future covariate.*hours"):
            _build_calendar_features(df, {"future_covariates": "hours"}, ft)

    def test_malformed_fourier_token_is_rejected(self):
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600]
        with pytest.raises(ValueError, match="Unknown future covariate.*fourier:daily"):
            _build_calendar_features(
                df,
                {"future_covariates": "fourier:daily"},
                ft,
            )

    def test_holiday_country_failure_is_rejected(self):
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600]
        with patch("holidays.country_holidays", side_effect=ValueError("unknown country")):
            with pytest.raises(ValueError, match="country 'XX'.*unknown country"):
                _build_calendar_features(
                    df,
                    {"future_covariates": "is_holiday", "country": "XX"},
                    ft,
                )

    def test_list_tokens(self):
        """Lines 311-312: list/tuple future_covariates."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        _, _, cols = _build_calendar_features(df, {"future_covariates": ["hour", "dow"]}, ft)
        assert "hr_sin" in cols and "dow_sin" in cols

    def test_empty_tokens_returns_none(self):
        """Lines 313-314: empty tokens → None, None, []."""
        df = self._df_with_time()
        cal, fut, cols = _build_calendar_features(df, {"future_covariates": ""}, [])
        assert cal is None and cols == []

    def test_all_calendar_aliases(self):
        """Test alternate token names."""
        df = self._df_with_time()
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 6)]
        for alias, expected in [("hr", "hr_sin"), ("wday", "dow_sin"), ("mo", "mo_sin"),
                                 ("dom", "dom_sin"), ("dayofyear", "doy_sin"),
                                 ("woy", "woy_sin"), ("min", "min_sin"),
                                 ("minute_of_day", "mod_sin"), ("weekend", "is_weekend")]:
            _, _, cols = _build_calendar_features(df, {"future_covariates": alias}, ft)
            assert expected in cols, f"alias {alias!r} should produce {expected}"




# ===== prepare_features (lines 548, 580, 588, 594) ========================

class TestPrepareFeatures:
    def test_empty_config(self):
        """Line 548: no fcfg → (None, None, {})."""
        df = _make_df(20)
        tr, tf, info = prepare_features(df, None, [1.0, 2.0], 2)
        assert tr is None and tf is None

    def test_calendar_only_no_cols(self):
        """Lines 587-588, 593-594: only calendar features, no include cols."""
        df = _make_df(20)
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 4)]
        tr, tf, info = prepare_features(
            df, {"future_covariates": "hour"}, ft, 3,
            parse_kv_or_json=lambda x: x,
        )
        assert tr is not None

    def test_combined_cols_and_calendar(self):
        """Lines 589-590, 595-596: hstack exog + calendar."""
        df = _make_df(20)
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 4)]
        tr, tf, info = prepare_features(
            df, {"include": "ohlcv", "future_covariates": "hour", "observed_future_policy": "carry_forward"}, ft, 3,
            parse_kv_or_json=lambda x: x,
        )
        assert tr.shape[1] > 2

    def test_indicator_failure_rejects_feature_preparation(self):
        df = _make_df(20)
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 3)]
        with pytest.raises(ValueError, match="could not be parsed.*boom"):
            prepare_features(
                df,
                {"indicators": "bad"},
                ft,
                2,
                parse_kv_or_json=lambda x: x,
                parse_ti_specs=MagicMock(side_effect=RuntimeError("boom")),
            )

    def test_future_covariate_attestation_records_requested_and_built(self):
        df = _make_df(20)
        ft = [float(df["time"].iloc[-1]) + 3600 * i for i in range(1, 3)]
        training, future, info = prepare_features(
            df,
            {"future_covariates": ["hr", "dow"]},
            ft,
            2,
            parse_kv_or_json=lambda x: x,
        )

        assert training.shape == (20, 4)
        assert future.shape == (2, 4)
        assert info["requested_future_covariates"] == ["hour", "dow"]
        assert info["built_future_covariates"] == ["hour", "dow"]
        assert info["failed_future_covariates"] == []


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (
            {"indicators": "definitely_not_an_indicator"},
            "Requested technical indicators could not be applied",
        ),
        (
            {"future_covariates": ["definitely_not_a_covariate"]},
            "Unknown future covariate token",
        ),
    ],
)
def test_forecast_engine_rejects_unbuilt_requested_features(
    monkeypatch,
    features,
    message,
):
    from mtdata.forecast import forecast_engine as engine_module
    from mtdata.forecast.methods.classical import NaiveMethod

    class FeatureAdapter(NaiveMethod):
        supports_historical_exog = True
        supports_future_exog = True

    monkeypatch.setattr(
        engine_module,
        "_get_available_methods",
        lambda: ("feature_model",),
    )
    monkeypatch.setattr(
        engine_module.ForecastRegistry,
        "get",
        staticmethod(lambda _name: FeatureAdapter()),
    )

    result = engine_module.forecast_engine(
        symbol="EURUSD",
        timeframe="H1",
        method="feature_model",
        horizon=2,
        features=features,
        prefetched_df=_make_df(40),
        ci_alpha=None,
    )

    assert result["error_code"] == "feature_build_error"
    assert message in result["error"]
    assert result.get("success") is not True
