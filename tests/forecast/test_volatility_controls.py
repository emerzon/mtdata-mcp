from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.forecast import volatility as vol
from mtdata.forecast.exceptions import ForecastError
from mtdata.forecast.forecast import execute_forecast
from mtdata.forecast.requests import (
    ForecastGenerateRequest,
    ForecastVolatilityEstimateRequest,
)


@pytest.mark.parametrize("key", ["horizon", "lookback"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.2, "3.00000000000000001"])
def test_invalid_forecast_window_rejected_before_reads(key, value):
    for request in (ForecastGenerateRequest, ForecastVolatilityEstimateRequest):
        with pytest.raises(ValidationError):
            request(symbol="TEST", **{key: value})
    with patch.object(vol, "_fetch_mt5_rates_guarded") as fetch:
        result = vol.forecast_volatility("TEST", **{key: value})
        assert key in result["error"]
        fetch.assert_not_called()


@pytest.mark.parametrize("nested", [80.1, "80.00000000000000001", True])
def test_volatility_lookback_cannot_be_truncated_away_at_any_entrypoint(nested):
    kwargs = {"symbol": "TEST", "lookback": 80, "params": {"lookback": nested}}
    with pytest.raises(ValidationError, match="lookback"):
        ForecastVolatilityEstimateRequest(**kwargs)
    with patch.object(vol, "_fetch_mt5_rates_guarded") as fetch:
        with pytest.raises(ForecastError, match="lookback"):
            execute_forecast(**kwargs, quantity="volatility", method="ewma")
        assert "lookback" in vol.forecast_volatility(**kwargs)["error"]
        fetch.assert_not_called()


@pytest.mark.parametrize("method,key,value", [
    ("rolling_std", "window", True), ("parkinson", "window", 20.4),
    ("realized_kernel", "bandwidth", "auto"), ("realized_kernel", "window", 0),
    ("realized_kernel", "kernel", "typo"), ("ewma", "halflife", True),
    ("garch", "fit_bars", 99), ("garch", "fit_bars", 0), ("garch", "mean", "unknown"),
    ("garch", "p", False), ("egarch", "q", -1), ("gjr_garch", "o", 1.2),
    ("har_rv", "window_m", 5), ("har_rv", "window_w", 1), ("har_rv", "window_w", 2.2),
    ("har_rv", "days", "30.000000000000001"), ("har_rv", "maximum_missing_bars_per_gap", True),
])
def test_estimator_controls_cannot_silently_change_the_fit(method, key, value):
    with patch.object(vol, "_ARCH_AVAILABLE", True), patch.object(vol, "_fetch_mt5_rates_guarded") as fetch:
        result = vol.forecast_volatility("TEST", method=method, params={key: value})
        assert key in result["error"]
        fetch.assert_not_called()


def _history(count):
    close = 100.0 + np.sin(np.arange(count))
    return pd.DataFrame({
        "time": 1704067200 + np.arange(count) * 3600,
        "open": close, "high": close + 1, "low": close - 1, "close": close,
    })


@pytest.mark.parametrize("method", ["rolling_std", "realized_kernel"])
@pytest.mark.parametrize("frame", [_history(20), _history(60).drop(index=56)])
def test_rolling_estimate_requires_complete_latest_window(method, frame):
    with patch.object(vol, "_fetch_mt5_rates_guarded", return_value=(frame, None)):
        result = vol.forecast_volatility("TEST", method=method, params={"window": 20})
    assert "error" in result
    assert "volatility_horizon" not in result


def test_nested_lookback_drives_the_same_fetch_as_top_level():
    with patch.object(vol, "_fetch_mt5_rates_guarded", return_value=(_history(200), None)) as fetch:
        result = vol.forecast_volatility("TEST", method="rolling_std", params={"lookback": 150})
        assert fetch.call_args.args[2] >= 150
        assert result["data_window"]["bars_used"] == 150


def test_rolling_standard_deviation_is_independent_of_outliers_before_the_window():
    frame = _history(120)
    frame.loc[2, "close"] = 1e12
    with patch.object(vol, "_fetch_mt5_rates_guarded", return_value=(frame, None)):
        result = vol.forecast_volatility("TEST", method="rolling_std", params={"window": 20})
    closes = frame.close.to_numpy()[-21:]
    assert result["volatility_per_bar"] == pytest.approx(np.std(np.diff(closes) / closes[:-1]))


@pytest.mark.parametrize("method", ["egarch", "egarch_t"])
@pytest.mark.parametrize("horizon", [1, 12])
def test_egarch_forecast_path(method, horizon):
    pytest.importorskip("arch")
    frame = _history(1000)
    frame["close"] = 100 * np.exp(np.cumsum(np.random.default_rng(42).normal(0, .01, len(frame))))
    with patch.object(vol, "_fetch_mt5_rates_guarded", return_value=(frame, None)):
        result = vol.forecast_volatility("TEST", timeframe="H1", method=method, horizon=horizon, detail="full")
    assert result.get("success"), result.get("error")
    assert 0 < result["volatility_horizon"] < np.inf
    if horizon > 1:
        assert result["params_used"]["forecast_method"] == "simulation"
