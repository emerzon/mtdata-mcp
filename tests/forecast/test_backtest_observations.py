from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.backtest import forecast_backtest


def _replay(forecast, *, actual=109.0):
    times = 1699999980 + np.arange(80) * 3600
    close = np.linspace(100, 110, 80)
    close[-1] = actual
    frame = pd.DataFrame({"time": times, "close": close})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast", return_value={"forecast_price": forecast},
    ):
        return forecast_backtest(
            symbol="EURUSD", timeframe="H1", horizon=2, methods=["naive"],
            steps=1,
        )


@pytest.mark.parametrize("forecast,actual", [
    ([[108], [109]], 109), ([108, "bad"], 109), ([108, 109], np.nan),
])
def test_invalid_paths_cannot_enter_the_method_comparison(forecast, actual):
    result = _replay(forecast, actual=actual)
    assert result["success"] is False
    assert result.get("error_code") == "forecast_backtest_no_successful_methods", result
    assert result["results"]["naive"]["failed_tests"] == 1


@pytest.mark.parametrize("sigma", [None, -0.1, float("inf")])
def test_bad_sigma_only_invalidates_its_own_anchor(sigma):
    frame = pd.DataFrame({"time": 1699999980 + np.arange(80) * 3600, "close": 100.0})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast_volatility",
        side_effect=[{"volatility_horizon": sigma}, {"volatility_horizon": 0.01}],
    ):
        result = forecast_backtest(
            symbol="EURUSD", timeframe="H1", horizon=1, methods=["ewma"],
            steps=2, spacing=1, quantity="volatility",
        )
    aggregate = result["results"]["ewma"]
    assert aggregate["status"] == "partial"
    assert aggregate["failed_tests"] == 1
    assert aggregate["avg_rmse"] == 0.01
