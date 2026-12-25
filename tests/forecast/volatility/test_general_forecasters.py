"""ARIMA, SARIMA, ETS and Theta predict the size of returns instead of a price."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from mtdata.forecast import volatility as vol

from ._helpers import GENERAL_METHODS, PriceHistory


@pytest.fixture
def forecaster(monkeypatch):
    """A forecaster that expects the usual size of returns, and remembers what it was asked."""
    fake = MagicMock(PARAMS=[
        {"name": "p", "type": "int", "description": "AR order."},
        {"name": "seasonal_order", "type": "tuple", "description": "(P,D,Q,m) order."},
    ])
    fake.forecast.side_effect = lambda series, horizon, seasonality, **_: SimpleNamespace(
        forecast=np.ones(horizon), params_used={"fitted": True, "seasonality": seasonality},
    )
    monkeypatch.setattr(vol.ForecastRegistry, "get", lambda _method: fake)
    return fake.forecast


@pytest.mark.parametrize("method", GENERAL_METHODS)
def test_absolute_returns_are_the_default_proxy(forecaster, method):
    result = PriceHistory(30).forecast(horizon=3, method=method)
    assert (result["success"], result["proxy"]) == (True, "abs_return")
    assert forecaster.call_args.args[0].mean() == pytest.approx(1)


@pytest.mark.parametrize("proxy", ["squared_return", "abs_return", "log_r2"])
@pytest.mark.parametrize("method", ["theta", "ets"])
def test_every_proxy_leads_to_the_same_volatility_in_a_steady_market(method, proxy):
    found = PriceHistory(100).usual_volatility("H1", 6, method, proxy=proxy)
    assert found == pytest.approx(1e-3 * math.sqrt(12), rel=0.12)


def test_unknown_proxies_are_refused():
    result = PriceHistory(30).forecast(method="theta", proxy="close")
    assert result["error_code"] == "invalid_volatility_proxy"
    assert result["valid_proxies"] == ["squared_return", "abs_return", "log_r2"]
    assert "--proxy" in result["remediation"]


def test_direct_methods_refuse_a_proxy():
    assert "does not accept proxy" in PriceHistory(30).forecast(method="ewma", proxy="abs_return")["error"]
    assert "Unknown ewma params key(s): proxy" in PriceHistory(30).forecast(method="ewma", params={"proxy": "abs_return"})["error"]


@pytest.mark.parametrize("params", [{"methods": ["theta"]}, {}])
def test_the_proxy_can_be_one_of_the_params(params):
    # Tuning recommends its settings in this form.
    market, method = PriceHistory(30), "ensemble" if params else "theta"
    within = market.forecast(horizon=3, method=method, params={**params, "proxy": "log_r2"})
    beside = market.forecast(horizon=3, method=method, params=params, proxy="log_r2")
    assert within["proxy"] == "log_r2"
    assert within["volatility_horizon"] == beside["volatility_horizon"] != market.forecast(
        horizon=3, method=method, params=params, proxy="abs_return",
    )["volatility_horizon"]
    both = market.forecast(method=method, params={**params, "proxy": "log_r2"}, proxy="abs_return")
    assert (both["error_code"], both["error"]) == (
        "invalid_volatility_proxy", "proxy=abs_return contradicts the proxy=log_r2 in params. Give it once.",
    )


@pytest.mark.parametrize(("method", "timeframe", "params", "season"), [
    ("theta", "H1", {}, 0), ("ets", "M15", {}, 0), ("sarima", "H1", {}, 0), ("ets", "D1", {"time_of_day": False}, 0),
    ("theta", "H1", {"time_of_day": False}, 24), ("ets", "M15", {"time_of_day": False}, 96),
    ("sarima", "H1", {"time_of_day": False}, 24), ("sarima", "M15", {"time_of_day": False}, 4),
    ("ets", "H1", {"seasonality": 48}, 48), ("ets", "H1", {"seasonality": 1}, 0), ("theta", "H1", {"seasonality": 0}, 0),
    ("sarima", "H1", {"seasonal_order": [0, 1, 1, 12]}, 12),
])
def test_seasons_are_off_unless_they_are_needed_or_requested(forecaster, method, timeframe, params, season):
    # The hours of the day are already allowed for, and a second correction makes forecasts worse.
    result = PriceHistory(60).forecast(timeframe, 2, method, params=params)
    assert result["success"] is True, result
    assert forecaster.call_args.kwargs["seasonality"] == season
    assert result["params_used"]["seasonality"] == season


@pytest.mark.parametrize(("method", "params", "code"), [
    ("sarima", {"seasonality": 61}, "volatility_season_too_long"),
    ("sarima", {"seasonal_order": [0, 1, 1, 288]}, "volatility_season_too_long"),
    ("ets", {"seasonality": -1}, None), ("ets", {"seasonality": 1.5}, None),
])
def test_impossible_seasons_are_refused(forecaster, method, params, code):
    result = PriceHistory(30).forecast(method=method, params=params)
    assert result["success"] is False
    assert result.get("error_code") == code
    assert "season" in result["error"]
    forecaster.assert_not_called()


@pytest.mark.parametrize(("method", "params", "returns"), [
    ("arima", {}, 2_000), ("theta", {}, 2_000), ("sarima", {}, 2_000), ("sarima", {"seasonality": 24}, 300),
    ("ets", {"seasonality": 1_000}, 3_000), ("arima", {"lookback": 5_001}, 5_000), ("sarima", {"lookback": 501}, 500),
])
def test_fits_are_limited_to_what_they_need(forecaster, method, params, returns):
    # SARIMA with a season takes seconds for a few hundred returns, and minutes for thousands.
    result = PriceHistory(40).forecast("M5", 2, method, params=params)
    assert len(forecaster.call_args.args[0]) == returns
    assert result["params_used"]["fit_bars"] == returns


@pytest.mark.parametrize(("method", "params", "trend"), [
    ("arima", {}, "n"), ("arima", {"trend": None}, "n"), ("arima", {"d": 0}, "c"), ("sarima", {"order": [1, 0, 1]}, "c"),
    ("arima", {"d": 0, "trend": "n"}, "n"), ("ets", {}, None),
])
def test_no_lasting_trend_is_expected_in_volatility(method, params, trend):
    result = PriceHistory(30).forecast(method=method, params=params)
    assert result["success"] is True, result
    assert result["params_used"]["trend"] == trend


def test_ets_says_if_the_history_shows_no_season():
    result = PriceHistory(30).forecast(method="ets", params={"seasonality": 24})
    assert (result["params_used"]["seasonal"], result["params_used"]["seasonality"]) == (None, 0)


def test_settings_of_the_tool_are_not_passed_to_the_forecaster(forecaster):
    result = PriceHistory(30).forecast(method="sarima", params={"p": 2, "lookback": 200, "seasonality": 6})
    passed = forecaster.call_args.kwargs
    # The season is passed on, because the forecaster would only use another one if the history shows it.
    assert passed["params"] == {"p": 2, "seasonality": 6}
    assert (passed["horizon"], passed["seasonality"], passed["timeframe"]) == (1, 6, "H1")
    assert result["params_used"]["fitted"] is True
    assert result["params_used"]["lookback"] == 200


@pytest.mark.parametrize(("path", "clipped"), [([1.0, -0.5, 1.0], 1), ([-1.0, -1.0, -1.0], 3)])
def test_negative_sizes_count_as_zero_and_are_reported(forecaster, path, clipped):
    forecaster.side_effect = None
    forecaster.return_value = SimpleNamespace(forecast=np.array(path), params_used={})
    result = PriceHistory(30).forecast(horizon=3, method="ets")
    assert result["success"] is True
    assert result["clipped_forecast_steps"] == clipped
    assert (result.get("trust_level") == "unusable") is (clipped == 3)
    assert any("negative and clipped" in text for text in result["warnings"])


def test_errors_of_the_forecaster_are_passed_on(forecaster):
    forecaster.side_effect = RuntimeError("singular")
    result = PriceHistory(30).forecast(method="arima")
    assert result["error_code"] == "volatility_proxy_forecast_error"
    assert "ARIMA proxy forecast error: singular" in result["error"]
    assert result["fit_diagnostics"]["exception_type"] == "RuntimeError"


def test_a_handful_of_returns_is_not_enough():
    result = PriceHistory(9).forecast("D1", method="theta")
    assert result["error_code"] == "insufficient_history"
    assert result["details"]["required_minimum_returns"] == 10


def test_sarima_accepts_a_season():
    result = PriceHistory(12).forecast(horizon=2, method="sarima", params={"seasonality": 6, "lookback": 120})
    assert result["success"] is True, result
    assert result["params_used"]["seasonal_order"] == (0, 1, 1, 6)
