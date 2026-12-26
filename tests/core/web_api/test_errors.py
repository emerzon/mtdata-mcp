"""All routes with the real tools behind them: a good request, and the same answer for the same failure."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core import web_api, web_api_tools
from mtdata.core._mcp_tools import get_tool_functions
from mtdata.core.web_api_errors import http_status_for_error
from mtdata.forecast.exceptions import ForecastError
from mtdata.utils import mt5
from mtdata.utils.denoise import DenoiseCausalityError
from mtdata.utils.mt5 import MT5ConnectionError

BARRIER = {"unit": "pct", "take_profit": 0.3, "stop_loss": 0.3}
# Routes with the name of the tool behind them.
GET = {
    "/history": None, "/tick": "_market_ticker_tool", "/pivots": "pivot_compute_points",
    "/support-resistance": "support_resistance_levels", "/confluence": "confluence_levels",
    "/volume-profile": "volume_profile_levels", "/exposure": "trade_get_open", "/radar": None,
}
POST = {
    "/forecast/price": "_forecast_generate_tool", "/forecast/volatility": "_forecast_volatility_tool",
    "/backtest": "_forecast_backtest_tool", "/trade-ideas": None,
}
TOOLS = {
    "data_fetch_candles": {}, "data_fetch_ticks": {}, "forecast_barrier_prob": {"barrier": BARRIER},
    "forecast_backtest_run": {}, "forecast_generate": {"method": "theta"}, "labels_triple_barrier": {"barrier": BARRIER},
    "market_status": {}, "market_ticker": {}, "outliers_detect": {}, "patterns_detect": {}, "regime_detect": {},
    "seasonality_detect": {}, "stationarity_test": {}, "symbols_describe": {}, "temporal_analyze": {},
    "trade_get_open": {}, "trade_get_pending": {}, "trade_risk_analyze": {}, "volatility_term_structure": {},
}


def _ask(client, path, symbol="BTCUSD", **more):
    if path in TOOLS:
        arguments = {"symbol": symbol, **TOOLS[path], **more}
        return client.post(f"/api/v1/tools/{path}/invoke", json={"arguments": arguments})
    if path in POST:
        return client.post(f"/api/v1{path}", json={"symbol": symbol, **more})
    return client.get(f"/api/v1{path}", params={"symbols" if path == "/radar" else "symbol": symbol, **more})


CATALOGS = (
    "/timeframes", "/instruments", "/methods", "/models", "/volatility/methods", "/denoise/methods",
    "/denoise/wavelets", "/dimred/methods", "/tools", "/tools/market_status", "/ready",
)


# The profile needs one-minute bars (test_levels.py), and a backtest takes a second (test_answers.py).
@pytest.mark.parametrize("path", sorted({*GET, *POST, *TOOLS} - {"/volume-profile", "/backtest", "forecast_backtest_run"}))
def test_a_good_request_is_answered(broker, client, path):
    broker.open(1, "BUY", 1_020.0, sl=1_000.0, tp=1_100.0)
    details = [{}] if path in {"/confluence", "/exposure", "/radar"} else [{"detail": "compact"}, {"detail": "full"}]
    for detail in details:
        response = _ask(client, path, **detail)
        assert response.status_code == 200, response.text
        assert response.json().get("success", True) is True


@pytest.mark.parametrize("path", CATALOGS)
def test_a_catalog_is_answered(broker, client, path):
    response = client.get(f"/api/v1{path}")
    assert response.status_code == 200, response.text
    assert response.json()


@pytest.mark.parametrize("path", [*GET, *POST, *TOOLS])
def test_an_unknown_symbol_is_not_found(broker, client, path):
    """Half of the routes and tools called it a bad request, with the same error code."""
    response = _ask(client, path, "NOPE")
    assert (response.status_code, response.json()["error_code"]) == (404, "symbol_not_found")


@pytest.mark.parametrize("path", [*GET, "/instruments", *POST, *TOOLS])
def test_a_closed_terminal_is_no_mistake_in_the_request(broker, client, path):
    """With 400 a client looks for its own mistake instead of trying again."""
    broker.up = False
    response = client.get("/api/v1/instruments") if path == "/instruments" else _ask(client, path)
    assert (response.status_code, response.json()["error_code"]) == (503, "mt5_connection_error"), response.text
    assert "Failed to connect to MetaTrader5" in response.json()["error"]


@pytest.mark.parametrize("path", ["/exposure", "trade_get_open", "trade_risk_analyze"])
def test_positions_that_cannot_be_read_are_no_mistake_in_the_request(broker, client, mt5_module, path):
    """MetaTrader hands out nothing while it is busy, and that is over soon."""
    mt5_module.positions_get.side_effect = lambda **_filters: None
    response = _ask(client, path)
    assert (response.status_code, response.json()["error_code"]) == (503, "positions_snapshot_unavailable"), response.text


@pytest.mark.parametrize("zone_in_bars", [None, "UTC"], ids=["setting is wrong", "PC clock is wrong"])
@pytest.mark.parametrize("path", sorted({*GET, *POST, *TOOLS} - {
    # These need only the present quote or the open positions, which can be read all the same.
    "/exposure", "/radar", "/tick", "market_status", "market_ticker", "symbols_describe", "trade_get_open",
    "trade_get_pending", "trade_risk_analyze",
}))
def test_a_wrong_clock_is_named_on_every_route(broker, client, monkeypatch, path, zone_in_bars):
    """Some routes called it a bug of the server without its text, others a mistake in the request."""
    text = mt5._clock_contradiction("The newest MT5 quote is 120 minutes ahead of the PC clock", zone_in_bars)
    monkeypatch.setattr(mt5, "_terminal_mode", Mock(side_effect=mt5.MT5TimestampConfigurationError(text)))
    response = _ask(client, path)
    assert (response.status_code, response.json()["error_code"]) == (503, "mt5_clock_error"), response.text
    assert text in response.json()["error"]
    assert response.json()["remediation"].startswith("Correct the clock that the error names.")


@pytest.mark.parametrize("tool", TOOLS)
def test_a_closed_terminal_has_the_same_code_for_assistants_and_on_the_cli(broker, tool):
    """Nine tools let the exception through, and only the Web API knew what it means."""
    bootstrap_tools()
    broker.up = False
    answer = get_tool_functions()[tool](symbol="BTCUSD", **TOOLS[tool], json=True)
    assert (answer["success"], answer["error_code"]) == (False, "mt5_connection_error")


@pytest.mark.parametrize(("failure", "status", "code"), [
    (MT5ConnectionError("terminal went away"), 503, "mt5_connection_error"),
    (TimeoutError("another process holds the lock"), 504, "timeout"),
    (ForecastError("too few bars"), 400, "forecast_error"),
    (ValueError("window must be positive"), 422, "invalid_input"),
    (DenoiseCausalityError("l1_trend"), 422, "denoise_invalid_configuration"),
])
@pytest.mark.parametrize("path", [path for path, tool in {**GET, **POST}.items() if tool])
def test_an_exception_is_answered_by_its_kind_and_not_by_the_route(client, monkeypatch, path, failure, status, code):
    def fails(**_):
        raise failure

    monkeypatch.setattr(web_api, {**GET, **POST}[path], fails)
    response = _ask(client, path)
    assert (response.status_code, response.json()["error_code"]) == (status, code)
    assert str(failure) in response.json()["error"]


@pytest.mark.parametrize(("failure", "status", "code"), [
    (MT5ConnectionError("terminal went away"), 503, "mt5_connection_error"),
    (ForecastError("too few bars"), 400, "forecast_error"), (ValueError("bad interval"), 422, "invalid_input"),
    (TypeError("bug"), 500, "internal_error"),
])
def test_the_tools_route_uses_the_same_mapping(client, monkeypatch, failure, status, code):
    def fails():
        raise failure

    monkeypatch.setattr(web_api_tools, "get_tool_functions", lambda: {"demo": fails})
    response = client.post("/api/v1/tools/demo/invoke", json={"arguments": {}})
    answer = response.json()
    assert (response.status_code, answer["error_code"], answer["operation"]) == (status, code, "demo")


@pytest.mark.parametrize("path", ["/support-resistance", "/backtest"])
def test_a_bug_is_an_internal_error_without_its_text(client, monkeypatch, caplog, path):
    """One route called every bug a bad request. The text may hold secrets, so only the log has it."""
    def fails(**_):
        raise KeyError("secret")

    monkeypatch.setattr(web_api, {**GET, **POST}[path], fails)
    response = _ask(client, path)
    assert (response.status_code, response.json()["error_code"]) == (500, "internal_error")
    assert "secret" not in response.text
    (record,) = [record for record in caplog.records if record.exc_info]
    assert response.json()["request_id"] in record.getMessage() and record.exc_info[0] is KeyError


@pytest.mark.parametrize(("code", "status"), [
    ("symbol_not_found", 404), ("pivot_levels_missing", 404), ("invalid_date_range", 422), ("too_many_symbols", 422),
    ("history_request_too_large", 422), ("parameter_dependency_missing", 422), ("dependency_missing", 501),
    ("provider_unavailable", 502), ("options_provider_rate_limit", 502), ("all_news_sources_failed", 502),
    ("finviz_upstream_error", 502), ("finviz_timeout", 504), ("mt5_connection_error", 503),
    ("mt5_broker_connection_error", 503), ("data_fetch_candles_stale_data", 503), ("stale_data", 503),
    ("market_ticker_tick_unavailable", 503), ("market_depth_tick_unavailable", 503),
    ("positions_snapshot_unavailable", 503), ("account_snapshot_unavailable", 503),
    ("idempotency_request_in_progress", 409), ("idempotency_store_unavailable", 503), ("insufficient_history", 400),
    ("preview_blocked", 400),
    ("strategy_validation_no_evaluable_candidates", 400), (None, 400),
])
def test_the_code_decides_about_the_status(code, status):
    assert http_status_for_error({"error": "failed", "error_code": code}) == status


@pytest.mark.parametrize(("path", "wrong"), [
    ("/radar", {"symbol": ",".join(f"S{number}" for number in range(21))}),
    ("/volume-profile", {"bucket_size": "nan"}),
    ("/history", {"start": "2026-02-01", "end": "2026-01-01"}),
    ("/history", {"denoise_method": "sma", "denoise_params": "window=-1"}),
    ("/history", {"denoise_method": "l1_trend"}), ("/forecast/price", {"denoise": {"method": "l1_trend"}}),
    ("data_fetch_candles", {"denoise": "l1_trend"}),
    ("/history", {"denoise_params": "window=5"}),
])
def test_wrong_input_is_422(broker, client, path, wrong):
    """21 symbols were called not found, a window of nan an internal error, and settings without a filter ignored.

    A filter that needs the consent to use later bars was a 400 or a 422, depending on the route.
    """
    assert _ask(client, path, **wrong).status_code == 422


@pytest.mark.parametrize("path", ["/history", "/forecast/price", "data_fetch_candles"])
def test_a_removed_filter_names_its_replacement(broker, client, path):
    response = _ask(client, path, **{"denoise_method" if path == "/history" else "denoise": "vmd"})
    assert response.status_code == 422
    assert "The filter vmd was removed; use butterworth or hp." in response.json()["error"]


@pytest.mark.parametrize(("path", "wrong"), [("/radar", "rank_by"), ("/history", "timeframe")])
def test_the_text_names_the_field_and_the_choices(client, path, wrong):
    response = _ask(client, path, **{wrong: "nonsense"})
    assert response.status_code == 422
    answer = response.json()
    assert answer["error"].startswith(f"Invalid request. {wrong}: Input should be '")
    assert answer["details"]["issues"][0]["location"] == [wrong]


@pytest.mark.parametrize(("path", "wrong", "text", "valid"), [
    ("/history", {"tf": "M5", "bars": 500}, "Unknown arguments: tf (use timeframe), bars (use limit).", {"timeframe", "limit"}),
    ("/instruments", {"offset": 10}, "offset", {"limit", "search"}),
    ("/forecast/price", {"horizn": 5}, "horizn: Unknown name. Valid names are: ", None),
])
def test_unknown_names_are_refused_with_the_valid_ones(broker, client, path, wrong, text, valid):
    """tf=M5&bars=500 gave 20 hourly bars with status 200, so the caller took them for what he had asked."""
    response = _ask(client, path, **wrong)
    assert (response.status_code, response.json()["error_code"]) == (422, "invalid_input")
    answer = response.json()
    assert text in answer["error"]
    assert valid <= set(answer["valid_arguments"]) if valid else "horizon" in answer["error"].split("Valid names are: ")[1]


def test_the_tools_route_refuses_unknown_keys_beside_the_arguments(client):
    """{"args": ...} ran the tool with its defaults."""
    path = "/api/v1/tools/symbols_list/invoke"
    response = client.post(path, json={"args": {"limit": 1}})
    assert response.status_code == 422
    assert response.json()["error"] == "Invalid request. args: Unknown name. Valid names are: arguments, confirm."
    response = client.post(path, params={"limit": 1}, json={"arguments": {}})
    assert response.status_code == 422 and "JSON body" in response.json()["error"]


def test_a_health_check_may_carry_anything(client):
    """Some probes add a number to the address so that no cache answers."""
    assert client.get("/api/v1/health", params={"now": 1}).status_code == 200


def test_a_page_on_another_origin_can_read_internal_errors(client, monkeypatch):
    """The answer lacked the CORS header, so the page only saw a network error without the request ID."""
    def fails(**_):
        raise KeyError("bug")

    monkeypatch.setattr(web_api, "confluence_levels", fails)
    origin = "http://localhost:5173"
    response = client.get("/api/v1/confluence", params={"symbol": "BTCUSD"}, headers={"Origin": origin})
    assert response.status_code == 500
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(("asked", "waited"), [(86_400, 60), (1, 1)])
def test_a_task_that_goes_on_after_the_wait_is_no_failure(client, monkeypatch, asked, waited):
    """It was a bad request, and one call could occupy a thread of the server for a day."""
    task = SimpleNamespace(
        task_id="t1", method="nhits", data_scope="BTCUSD_H1", params_hash="h", status="running", stage=None,
        created_at=1.0, started_at=2.0, completed_at=None, heartbeat_at=None, pid=None, cancel_requested=False,
        progress=None, result=None, forecast=None, error=None,
    )
    manager = Mock(runtime_snapshot=dict)
    manager.wait_for_status.return_value = task
    monkeypatch.setattr("mtdata.core.forecast_tasks._get_task_manager", lambda: manager)
    arguments = {"task_id": "t1", "timeout_seconds": asked}
    response = client.post("/api/v1/tools/forecast_task_wait/invoke", json={"arguments": arguments})
    assert response.status_code == 200, response.text
    manager.wait_for_status.assert_called_once_with("t1", timeout_seconds=waited)
    answer = response.json()
    assert answer["success"] is True and answer["result"]["status"] == "running"
    assert "error" not in answer["result"] and "error_code" not in answer["result"]
