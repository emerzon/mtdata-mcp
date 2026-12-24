"""POST /tools/{name}/invoke checks what the tool declares, as the MCP server does."""

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api
from mtdata.core._mcp_tools import get_tool_functions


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
    assert (response.status_code, response.json()["error_code"]) == (422, "tool_param_error"), response.text
    assert next(iter(wrong)) in response.json()["error"]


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


def test_unknown_names_are_refused_before_an_order_runs(broker, client, mt5_module, monkeypatch):
    """An order with sl instead of stop_loss must not run without its stop."""
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(auth_token="secret"))
    arguments = {"symbol": "BTCUSD", "volume": 0.1, "order_type": "BUY", "sl": 1_000.0, "dry_run": False}
    response = client.post(
        "/api/v1/tools/trade_place/invoke", json={"arguments": arguments, "confirm": True},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 422
    assert response.json()["error"].startswith("Unknown parameter: sl. Valid names are: comment, ")
    assert "stop_loss" in response.json()["error"]
    mt5_module.order_send.assert_not_called()
