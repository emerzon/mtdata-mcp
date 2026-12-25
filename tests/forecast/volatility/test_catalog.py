"""The list of volatility methods, and how requests for them are checked."""

from unittest.mock import patch

import pytest

from mtdata.forecast import volatility as vol
from mtdata.forecast.requests import (
    DEFAULT_VOLATILITY_PROXY,
    VOLATILITY_METHODS,
    ForecastVolatilityEstimateRequest,
)
from mtdata.forecast.volatility_catalog import method_settings, unknown_method_error

from ._helpers import DIRECT_METHODS, GARCH_METHODS, GENERAL_METHODS, PriceHistory


def _rows():
    return {row["method"]: row for row in vol.get_volatility_methods_data()["methods"]}


def _refused(method="adaptive", **request):
    """Error of a request that must fail before any price is read."""
    with patch.object(vol, "fetch_history_frame") as fetch, patch.object(vol, "_ARCH_AVAILABLE", True):
        result = vol.forecast_volatility("EURUSD", "H1", 4, method, **request)
    fetch.assert_not_called()
    assert result["success"] is False
    return result


def test_catalogue_describes_every_method():
    rows = _rows()
    assert tuple(rows) == VOLATILITY_METHODS
    assert set(rows) == {*DIRECT_METHODS, *GARCH_METHODS, *GENERAL_METHODS, "ensemble"}
    for row in rows.values():
        assert row["description"]
        assert all(param["name"] and param["type"] and param["description"] for param in row["params"])


def test_catalogue_names_the_proxies_of_general_forecasters_only():
    for method, row in _rows().items():
        if method in GENERAL_METHODS:
            assert row["valid_proxies"] == ["squared_return", "abs_return", "log_r2"]
            assert row["default_proxy"] == DEFAULT_VOLATILITY_PROXY == "abs_return"
        else:
            assert not {"valid_proxies", "default_proxy"} & set(row)


def test_garch_is_listed_as_unavailable_without_arch(monkeypatch):
    monkeypatch.setattr(vol, "_ARCH_AVAILABLE", False)
    rows = _rows()
    for method in GARCH_METHODS:
        assert rows[method]["available"] is False
        assert rows[method]["requires"] == ["arch"]
    assert rows["adaptive"]["available"] is True
    result = vol.forecast_volatility("EURUSD", method="garch")
    assert result["error_code"] == "missing_dependency"
    assert result["requires"] == ["arch"]


def test_listed_defaults_are_the_ones_in_use():
    history = PriceHistory(100)
    for method in DIRECT_METHODS:
        listed = {param["name"]: param.get("default") for param in _rows()[method]["params"]}
        used = history.forecast(method=method)["params_used"]
        shared = {key for key in listed.keys() & used.keys() if listed[key] is not None}
        assert {key: used[key] for key in shared} == {key: listed[key] for key in shared}
        assert "time_of_day" in shared


def test_default_request_uses_the_default_method():
    assert ForecastVolatilityEstimateRequest(symbol="EURUSD").method == "adaptive"
    assert PriceHistory(10).forecast()["method"] == "adaptive"


@pytest.mark.parametrize("params", [{"lookback": 300, "lambda_": 0.9}, '{"lookback": 300, "lambda_": 0.9}',
                                    "lookback=300 lambda_=0.9", "lookback=300,lambda_=0.9"])
def test_params_can_be_a_mapping_json_or_key_value_text(params):
    used = PriceHistory(30).forecast(method="ewma", params=params)["params_used"]
    assert (used["lookback"], used["lambda_"]) == (300, 0.9)


@pytest.mark.parametrize("params", ["{lookback=200}", "{extra:}", "{stray}", "{,,}", "{lookback=300, extra: 5}"])
def test_malformed_json_params_are_refused(params):
    assert "Malformed JSON mapping" in _refused(params=params)["error"]


@pytest.mark.parametrize(("method", "key", "similar"), [
    ("rolling_std", "windwo", "window"), ("garch", "fit_barz", "fit_bars"), ("ewma", "lambda", "lambda_"),
    ("har_rv", "minimum_daily_coverage_fraction", None), ("theta", "alpha", None), ("arima", "seasonality", None),
])
def test_unknown_params_are_refused_with_suggestions(method, key, similar):
    result = _refused(method, params={key: 1})
    assert result["error_code"] == "unknown_parameter"
    assert result["unknown_keys"] == [key]
    if similar:
        assert similar in result["suggestions"][key]


@pytest.mark.parametrize(("text", "value"), [("no", False), ("false", False), (0, False), ("yes", True), (True, True)])
def test_yes_no_params_accept_text(text, value):
    # Text such as "no" used to count as true.
    assert method_settings("adaptive", {"time_of_day": text})["time_of_day"] is value
    assert method_settings("ensemble", {"expose_components": text})["expose_components"] is value


def test_unclear_yes_no_params_are_refused():
    assert "time_of_day must be true or false" in _refused(params={"time_of_day": "maybe"})["error"]


@pytest.mark.parametrize(("name", "suggestion"), [
    ("realized_volatility", "realized_kernel"), ("stddev", "rolling_std"), ("Close-To-Close", "rolling_std"),
    ("gjr_garhc", "gjr_garch"), ("bogus", None),
])
def test_unknown_methods_are_refused_with_a_suggestion(name, suggestion):
    result = _refused(name)
    assert result["error_code"] == "invalid_volatility_method"
    assert result["error"].startswith(f"Invalid volatility method: {name}")
    assert result.get("suggested_method") == suggestion
    assert result["valid_volatility_methods"] == sorted(VOLATILITY_METHODS)


def test_price_methods_are_pointed_to_the_right_tool():
    result = _refused("analog")
    assert result["error_code"] == "unsupported_quantity_method"
    assert "volatility" not in result["supported_quantities"]
    assert "forecast_volatility_estimate" in result["error"]


def test_general_volatility_methods_without_an_estimator_are_explained():
    supports = {"price": True, "return": True, "volatility": True}
    with patch("mtdata.forecast.forecast_methods.get_method_supports", return_value=supports):
        assert unknown_method_error("prophet")["error_code"] == "unsupported_volatility_method"


@pytest.mark.parametrize("request_", [{"lookback": 2160}, {"params": {"lookback": 2160}}, {"params": {"lookback": None}}])
def test_har_rv_measures_its_history_in_days(request_):
    result = _refused("har_rv", **request_)
    assert result["error_code"] == "har_rv_lookback_unsupported"
    assert "params.days" in result["error"]


@pytest.mark.parametrize("params", [
    {"methods": ["ewma", "har_rv"], "lookback": 2160},
    {"methods": "ewma,har_rv", "method_params": {"har_rv": {"lookback": None}}},
])
def test_ensembles_with_har_rv_refuse_a_lookback(params):
    assert _refused("ensemble", params=params)["error_code"] == "har_rv_lookback_unsupported"


@pytest.mark.parametrize(("params", "message"), [
    ({"days": 0}, "days"), ({"days": -1}, "days"), ({"days": True}, "days"), ({"days": 1.5}, "days"),
    ({"days": "bad"}, "days"), ({"days": 10**1000}, "days"), ({"window_w": 22}, "window_w < window_m"),
    ({"rv_timeframe": "XX"}, "Invalid rv_timeframe"), ({"rv_timeframe": "H4"}, "must not be longer"),
    ({"rv_timeframe": "D1"}, "intraday"), ({"rv_timeframe": "MN1"}, "intraday"),
])
def test_har_rv_settings_are_checked_before_prices_are_read(params, message):
    assert message in _refused("har_rv", params=params)["error"]


@pytest.mark.parametrize(("method", "params", "limits"), [
    # One model with 500 past shocks kept a computer busy for minutes, and nobody could cancel it.
    ("garch", {"p": 500}, "garch p must be an integer between 0 and 20."),
    ("egarch_t", {"q": 21}, "egarch_t q must be an integer between 0 and 20."),
    ("gjr_garch", {"o": 10**9}, "gjr_garch o must be an integer between 0 and 20."),
    ("garch", {"fit_bars": 50_000_000}, "garch fit_bars must be an integer between 100 and 100,000."),
    ("rolling_std", {"window": 50_000_000}, "rolling_std window must be an integer between 2 and 100,000."),
])
def test_settings_that_would_block_the_program_are_refused(method, params, limits):
    assert _refused(method, params=params)["error"] == limits
