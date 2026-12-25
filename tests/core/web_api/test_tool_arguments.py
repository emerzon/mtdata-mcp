"""POST /tools/{name}/invoke checks what the tool declares, as the MCP server does."""

import asyncio
import math

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core import web_api, web_api_tools
from mtdata.core._mcp_instance import mcp
from mtdata.core._mcp_tools import get_tool_functions
from mtdata.core.schema_attach import get_public_tool_schema
from mtdata.forecast.requests import ForecastOptimizeHintsRequest
from mtdata.shared.constants import MAX_HISTORY_BARS


def _call(client, name, **arguments):
    return client.post(f"/api/v1/tools/{name}/invoke", json={"arguments": arguments})


@pytest.mark.parametrize(("name", "wrong"), [
    ("forecast_task_list", {"status_filter": "runing"}), ("indicators_list", {"category": "momentun"}),
    ("market_snapshot", {"timeframe": "H5"}), ("market_snapshot", {"horizon": -7}),
    ("regime_detect", {"max_regimes": -3}), ("regime_detect", {"denoise": "emaa"}),
    ("regime_detect", {"denoise": {"method": "emaa"}}), ("stationarity_test", {"lookback": "many"}),
])
def test_a_wrong_choice_or_number_is_refused(broker, client, name, wrong):
    """The first five answered success with an empty or useless result, the next two with the regime of raw prices."""
    symbol = {} if name in {"forecast_task_list", "indicators_list"} else {"symbol": "BTCUSD"}
    response = _call(client, name, **symbol, **wrong)
    assert (response.status_code, response.json()["error_code"]) == (422, "invalid_input"), response.text
    assert next(iter(wrong)) in response.json()["error"]
    over_mcp = asyncio.run(mcp.call_tool(name, {**symbol, **wrong}))
    assert over_mcp.isError and next(iter(wrong)) in over_mcp.content[0].text


@pytest.mark.parametrize(("name", "field"), [
    ("market_scan", "limit"), ("symbols_top_markets", "scan_budget_seconds"), ("options_barrier_price", "volatility"),
    ("market_radar", "limit"), ("forecast_barrier_prob", "sigma"), ("trade_risk_analyze", "entry"),
])
@pytest.mark.parametrize("flag", [True, False])
def test_true_is_no_number(client, name, field, flag):
    """It counted as 1, as in the MCP server."""
    response = _call(client, name, **{field: flag})
    assert (response.status_code, response.json()["error_code"]) == (422, "invalid_input"), response.text
    assert response.json()["error"] == f"{field}: expected a number, not a boolean."


@pytest.mark.parametrize(("name", "arguments", "text"), [
    ("support_resistance_levels", {"symbol": "BTCUSD", "timeframe": "H5"}, "timeframe: Input should be 'M1', "),
    ("trade_stress_test", {}, "Provide shocks as "),
])
def test_the_text_leaves_out_the_jargon_of_pydantic(client, name, arguments, text):
    """It began with "timeframe.literal['M1','M2', ...]:" and with ": Value error, "."""
    response = _call(client, name, **arguments)
    assert response.status_code == 422, response.text
    assert response.json()["error"].startswith(f"Invalid request. {text}")


@pytest.mark.parametrize(("name", "arguments"), [
    ("market_status", {"detail": "FULL"}), ("seasonality_detect", {"timeframe": "h1"}),
    ("temporal_analyze", {"group_by": "HOUR"}), ("stationarity_test", {"lookback": "300", "include_incomplete": "yes"}),
    ("regime_detect", {"method": "Rule_Based", "denoise": {"method": "EMA"}}),
    ("regime_detect", {"method": "rule_based", "params": '{"window_bars": 50}'}),
])
def test_another_spelling_of_a_choice_or_number_works(broker, client, name, arguments):
    response = _call(client, name, symbol="BTCUSD", **arguments)
    assert response.status_code == 200, response.text


def test_a_filter_by_name_is_the_filter_as_an_object(broker, client):
    """As a text the filter was ignored over HTTP, and the answer said that it had been applied."""
    def regime(**denoise):
        answer = _call(client, "regime_detect", symbol="BTCUSD", method="rule_based", **denoise)
        assert answer.status_code == 200, answer.text
        return answer.json()["result"]["current_regime"]

    by_name = regime(denoise="ema")
    assert by_name == regime(denoise={"method": "ema"}) != regime()
    over_mcp = get_tool_functions()["regime_detect"](symbol="BTCUSD", method="rule_based", denoise="ema", json=True)
    assert by_name == over_mcp["current_regime"]


def test_settings_of_a_filter_are_not_dropped(broker, client):
    """The model of the MCP server drops keys that it does not know. A tool must see them, to use or to refuse them."""
    def regime(**denoise):
        return _call(client, "regime_detect", symbol="BTCUSD", method="rule_based", denoise=denoise)

    beside = regime(method="ema", alpha=0.01).json()["result"]["current_regime"]
    assert beside == regime(method="ema", params={"alpha": 0.01}).json()["result"]["current_regime"]
    refused = regime(method="ema", lenght=3)
    assert refused.status_code == 400 and "lenght" in refused.json()["error"]


@pytest.mark.parametrize(("given", "seconds"), [({}, 45), ({"max_search_time_seconds": 200}, 200)])
def test_a_search_for_settings_ends_in_time_unless_the_caller_sets_a_limit(client, monkeypatch, given, seconds):
    """With its defaults, the search still ran after a minute and a half, longer than most clients wait."""
    def forecast_optimize_hints(request: ForecastOptimizeHintsRequest):
        return {"success": True, "seconds": request.max_search_time_seconds, "timeframes": request.timeframes}

    monkeypatch.setattr(web_api_tools, "get_tool_functions", lambda: {"forecast_optimize_hints": forecast_optimize_hints})
    response = _call(client, "forecast_optimize_hints", symbol="BTCUSD", timeframes=["H1"], **given)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"success": True, "seconds": seconds, "timeframes": ["H1"]}


@pytest.mark.parametrize(("path", "body"), [
    ("/tools/stationarity_test/invoke", {"arguments": {"symbol": "BTCUSD", "lookback": MAX_HISTORY_BARS + 1}}),
    ("/tools/forecast_generate/invoke", {"arguments": {"symbol": "BTCUSD", "lookback": MAX_HISTORY_BARS + 1}}),
    ("/forecast/price", {"symbol": "BTCUSD", "lookback": MAX_HISTORY_BARS + 1}),
    ("/forecast/volatility", {"symbol": "BTCUSD", "params": {"lookback": MAX_HISTORY_BARS + 1}}),
])
def test_too_many_bars_are_refused_before_the_terminal_is_asked(broker, client, path, body):
    """One request without a token loaded five million bars, and all programs had to wait for the terminal."""
    response = client.post(f"/api/v1{path}", json=body)
    assert response.status_code == 422 and "lookback" in response.json()["error"]
    assert broker.requests == []


def test_every_number_of_bars_has_an_upper_limit():
    bootstrap_tools()
    unlimited = [
        (name, field)
        for name in get_tool_functions()
        for field, schema in get_public_tool_schema(name)["properties"].items()
        if field in {"lookback", "fetch_limit", "window_bars"}
        for option in schema.get("anyOf", [schema])
        if option["type"] == "integer" and option.get("maximum", math.inf) > MAX_HISTORY_BARS
    ]
    assert unlimited == []


def test_unknown_names_are_refused_before_an_order_runs(broker, client, mt5_module, monkeypatch):
    """An order with sl instead of stop_loss must not run without its stop."""
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(auth_token="secret"))
    arguments = {"symbol": "BTCUSD", "volume": 0.1, "order_type": "BUY", "sl": 1_000.0, "dry_run": False}
    response = client.post(
        "/api/v1/tools/trade_place/invoke", json={"arguments": arguments, "confirm": True},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "Unknown argument: sl (use stop_loss)."
    assert {"symbol", "stop_loss", "comment"} <= set(response.json()["valid_arguments"])
    mt5_module.order_send.assert_not_called()
