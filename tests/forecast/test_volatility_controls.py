from unittest.mock import patch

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
