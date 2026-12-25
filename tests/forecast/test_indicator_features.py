"""Indicators as inputs of a forecast: calculated once, and usable as the target too."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine
from mtdata.forecast.interface import ForecastMethod, ForecastResult

FEATURES = {"indicators": "rsi(14),roc(12)", "future_covariates": ["hour"]}


class _Recorder(ForecastMethod):
    """A method that keeps what the engine gives it and repeats the last value."""

    name = "recorder"
    PARAMS: list = []
    supports_historical_exog = True
    supports_future_exog = True

    def forecast(self, series, horizon, seasonality, params, exog_future=None, **kwargs):
        self.series, self.inputs, self.future = series, kwargs["exog_used"], exog_future
        consumed = {
            "status": "consumed", "historical_consumed": True, "future_consumed": True,
            "historical_rows": len(series), "future_rows": horizon, "n_features": self.inputs.shape[1],
            "adapter_columns": [f"x{index}" for index in range(self.inputs.shape[1])],
        }
        return ForecastResult(
            forecast=np.full(horizon, series.iloc[-1]), ci_values=None,
            metadata={"diagnostics": {"feature_consumption": consumed}},
        )


@pytest.fixture
def bars():
    close = 100 * np.exp(np.random.default_rng(3).normal(0, 0.002, 300).cumsum())
    times = pd.Timestamp("2026-03-02", tz="UTC").timestamp() + 3600.0 * np.arange(300)
    return pd.DataFrame({
        "time": times, "open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "tick_volume": 50.0,
    })


@pytest.fixture
def method(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(forecast_engine, "_get_available_methods", lambda: ("recorder",))
    monkeypatch.setattr(forecast_engine.ForecastRegistry, "get", staticmethod(lambda _name: recorder))
    return recorder


def _forecast(bars, **changes):
    return forecast_engine.forecast_engine(
        "EURUSD", timeframe="H1", method="recorder", prefetched_df=bars, **{"horizon": 3, "features": FEATURES, **changes}
    )


def test_a_method_gets_each_indicator_one_bar_late(bars, method):
    answer = _forecast(bars)
    assert "error" not in answer
    prepared = answer["diagnostics"]["feature_preparation"]
    assert prepared["indicator_columns"] == ["RSI_14", "ROC_12"]
    change = 100 * (bars["close"] / bars["close"].shift(12) - 1)
    np.testing.assert_allclose(method.inputs[20:, 1], change.shift(1)[20:])
    np.testing.assert_allclose(method.future[:, 1], change.iloc[-1])


def test_the_latest_values_stand_in_for_the_coming_bars_and_the_answer_says_so(bars, method):
    """Every horizon above one bar was refused until the only possible policy was named."""
    answer = _forecast(bars)
    assert any(text.startswith("RSI_14, ROC_12: unknown for the bars to forecast") for text in answer["warnings"])
    assert answer["diagnostics"]["feature_preparation"]["observed_future_policy"] == "carry_forward"
    for quiet in ({"horizon": 1}, {"features": {**FEATURES, "observed_future_policy": "carry_forward"}}):
        assert not any("unknown for the bars" in text for text in _forecast(bars, **quiet).get("warnings", []))


def test_a_reduction_gives_the_method_fewer_inputs(bars, method):
    settings = {"features": {"indicators": "rsi(14),roc(12),ema(20)"}, "dimred_method": "selectkbest", "dimred_params": {"k": 2}}
    prepared = _forecast(bars, **settings)["diagnostics"]["feature_preparation"]
    assert prepared["dimred_method"] == "selectkbest" and len(prepared["selected_columns"]) == 2
    assert set(prepared["selected_columns"]) < {"RSI_14", "ROC_12", "EMA_20"} and method.inputs.shape == (300, 2)
    impossible = _forecast(bars, **{**settings, "dimred_method": "pca", "dimred_params": {"n_components": 9}})
    assert impossible["error_code"] == "feature_build_error"
    assert "The dimred method pca cannot use these settings or features: n_components=9 must be between" in impossible["error"]


@pytest.mark.parametrize("target", [
    {"column": "ROC_12"}, {"column": "roc_12"}, {"column": "roc_12", "indicators": "roc(12)"},
])
def test_an_indicator_can_be_input_and_target(bars, method, target):
    """Candles call it roc_12, which was not found, and naming the same indicator twice was an error."""
    assert "error" not in _forecast(bars, target_spec=target)
    assert method.series.iloc[-1] == pytest.approx(100 * (bars["close"].iloc[-1] / bars["close"].iloc[-13] - 1))
    assert len(method.inputs) == len(method.series) == 288


def test_an_unknown_target_is_answered_with_the_known_columns(bars, method):
    answer = _forecast(bars, target_spec={"column": "rsi_15"})
    assert "has no column 'rsi_15'. Available: " in answer["error"] and "rsi_14, roc_12" in answer["error"]


@pytest.mark.parametrize("indicators, problem", [("rsii(14)", "rsii"), ("rsi(-3)", "rsi")])
def test_a_wrong_indicator_is_reported(bars, method, indicators, problem):
    answer = _forecast(bars, features={"indicators": indicators})
    assert answer["error_code"] == "feature_build_error"
    assert answer["error"].startswith("Requested features could not be prepared") and problem in answer["error"]


def test_models_are_trained_with_the_same_inputs(bars, method):
    context = forecast_engine.build_training_spec(
        "EURUSD", method="recorder", horizon=3, features=FEATURES, prefetched_df=bars.copy()
    )
    _forecast(bars)
    np.testing.assert_allclose(context.exog, method.inputs)
