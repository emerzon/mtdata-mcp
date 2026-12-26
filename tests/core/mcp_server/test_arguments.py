"""What an MCP client sends reaches the tool as it was sent, or is refused before the tool runs."""

from __future__ import annotations

import functools
import inspect
import json
import re

import pytest

from mtdata.core._mcp_instance import mcp
from mtdata.core._mcp_server import _KNOWN_AS, checked_values
from mtdata.core._mcp_tools import request_model_of
from tests.core._terminal import Terminal, connect, json_answer
from tests.core.mcp_server._client import call, text_of
from tests.core.test_answer_forms import CALLS

_mt5_stub = Terminal()

ORDER = {"symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "dry_run": False}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


def refused(name, **arguments):
    result = call(name, **arguments)
    assert result.isError
    assert "error_code: invalid_input" in text_of(result)
    assert "The tool did not run." in text_of(result)
    return text_of(result)


def test_an_order_with_an_unknown_name_is_not_sent(terminal):
    """The library dropped ``sl`` without a word, and the position was opened without a stop."""
    answer = refused("trade_place", **ORDER, sl=1.05, tp=1.08, require_stop_loss=False)

    assert "sl (use stop_loss), tp (use take_profit)" in answer
    assert terminal.sent == []


def test_a_former_name_does_not_close_the_winners_too(terminal):
    answer = refused("trade_close", symbol="XRPUSD", loss_only=True, dry_run=False, confirm_close_all=True)

    assert "loss_only (use pnl_filter=loss)" in answer
    assert terminal.sent == []


@pytest.mark.parametrize("name, arguments, advice", [
    ("tools_list", {"limt": 2}, "limt (did you mean limit?)"),
    ("strategy_backtest", {"symbol": "XRPUSD", "cost_model": "fixed"}, "cost_model (was removed. Trades are charged the broker's"),
    ("market_ticker", {"symbol": "XRPUSD", "nonsense": 1}, 'error: "Unknown argument: nonsense."'),
    ("trade_risk_analyze", {"risk_pct": 1}, r'risk_pct (use sizing={\"risk_pct\": ...})'),
    ("trade_get_open", {"__cli_raw": True}, "Unknown argument: __cli_raw."),
    ("symbols_list", {"query": "gold"}, "query (use search_term)"),
    ("tools_list", {"query": "gold"}, "query (use search)"),
    ("seasonality_detect", {"symbol": "XRPUSD", "until": "yesterday"}, "until (use as_of)"),
    # limit is the number of rows in these.
    ("outliers_detect", {"symbol": "XRPUSD", "bars": 500}, "bars (use lookback)"),
    ("correlation_matrix", {"symbols": "XRPUSD,ETHUSD", "bars": 500}, "bars (use window_bars)"),
    # Request models explain the names that they had before.
    ("trade_place", {**ORDER, "require_sl_tp": False}, "require_sl_tp (is now called require_stop_loss, and nothing was sent."),
    ("cross_correlation", {"symbols": "XRPUSD,ETHUSD", "bootstrap_samples": 50, "seed": 1}, "bootstrap_samples (was removed. The int"),
    ("causal_discover_signals", {"symbols": "XRPUSD,ETHUSD", "normalize": True}, "normalize (was removed. It never changed a result"),
])
def test_the_message_says_what_to_write_instead(name, arguments, advice):
    assert advice in refused(name, **arguments)


@pytest.mark.parametrize("names", [("as_of", "end"), ("lookback", "window_bars"), ("entry", "price")])
def test_the_name_that_a_neighbouring_tool_uses_leads_to_the_right_one(names):
    """stationarity_test(end=...) was asked whether it meant trend, and most others got no hint at all."""
    asked = 0
    for tool in mcp._tool_manager.list_tools():
        known = tool.parameters["properties"].keys() & set(names)
        if len(known) == 1:
            right, wrong = *known, *(set(names) - known)
            assert f"use {right})" in refused(tool.name, **{wrong: 1})
            asked += 1
    assert asked >= 5


def test_a_client_that_wants_json_gets_the_refusal_as_json():
    answer = json.loads(text_of(call("tools_list", limt=2, json=True)))

    assert (answer["success"], answer["error_code"], answer["operation"]) == (False, "invalid_input", "tools_list")
    assert {"limit", "search", "json", "output_fields"} <= set(answer["valid_arguments"])


def test_every_tool_gets_exactly_what_was_given(monkeypatch):
    """The library filled in all defaults, so that omitted arguments looked as if the caller had set them."""
    async def received(**arguments):
        return arguments

    for tool in mcp._tool_manager.list_tools():
        examples = [arguments for name, arguments in CALLS.items() if name.split(":")[0] == tool.name]
        with monkeypatch.context() as patch:
            patch.setattr(tool, "fn", functools.wraps(inspect.unwrap(tool.fn))(received))
            for arguments in examples:
                assert json.loads(text_of(call(tool.name, **arguments))) == arguments, tool.name


@pytest.mark.parametrize("name, arguments", [
    ("market_microstructure_analyze", {"symbol": "XRPUSD", "start": "2 hours ago", "end": "1 hour ago"}),
    ("trade_execution_quality", {"start": "2 days ago"}),
    ("trade_execution_quality", {"end": "1 hour ago"}),
    ("forecast_barrier_optimize", {"symbol": "XRPUSD", "preset": "swing", "search_profile": "fast"}),
])
def test_an_omitted_argument_does_not_conflict_with_a_given_one(name, arguments):
    """minutes_back and grid_style, which the caller never sent, made every one of these calls fail."""
    assert text_of(call(name, **arguments)).startswith("success: true")


@pytest.mark.parametrize("arguments", [
    {}, {"dry_run": False}, {"dry_run": False, "stop_loss": None}, {"dry_run": False, "clear_stop_loss": False},
])
def test_a_change_without_a_new_value_is_no_success(terminal, arguments):
    """It answered that the requested levels already match, and the assistant reported a stop that does not exist."""
    answer = text_of(call("trade_modify", ticket=70_001, **arguments))

    assert "success: false" in answer and "error_code: no_modification_fields" in answer
    assert terminal.sent == []


@pytest.mark.parametrize("name, arguments", [
    *(("trade_get_open", {"side": side}) for side in ("buy", "SELL", "long", "Short")),
    ("trade_get_pending", {"order_type": "buy_limit"}),
    ("trade_place", {**ORDER, "order_type": "buy", "stop_loss": 1.06, "take_profit": 1.08, "dry_run": True}),
    ("trade_risk_analyze", {
        "symbol": "XRPUSD", "direction": "buy", "entry": 1.07, "stop_loss": 1.06, "sizing": {"risk_pct": 1.0},
    }),
    ("forecast_backtest_run", {"symbol": "XRPUSD", "methods": "theta,naive", "steps": 5}),
    ("data_fetch_candles", {"symbol": "XRPUSD", "timeframe": "1h", "limit": "3", "indicators": '["rsi(14)"]'}),
    ("market_snapshot", {"symbol": "XRPUSD", "timeframe": "h1", "sections": "quote"}),
    ("forecast_generate", {
        "symbol": "XRPUSD", "method": "mlf_lightgbm", "features": {"indicators": "rsi(14),roc(12)"}, "dimred": "pca",
    }),
])
def test_a_spelling_that_the_tool_accepts_is_accepted_over_mcp(name, arguments):
    """The library compared values with the bare types of the parameters, before the tool could read them."""
    assert "error_code" not in text_of(call(name, **arguments))


def test_true_is_no_number(terminal):
    """It counted as 1 in about 100 arguments, so that limit=true hid all rows but one."""
    asked = 0
    for tool in mcp._tool_manager.list_tools():
        for name, schema in tool.parameters["properties"].items():
            types = {part.get("type") for part in schema.get("anyOf", [schema])}
            if types & {"integer", "number"} and "boolean" not in types:
                for flag in (True, False):
                    assert f"{name}: expected a number, not a boolean." in refused(tool.name, **{name: flag})
                asked += 1
    assert asked > 250
    assert "limit, offset: expected a number" in refused("symbols_list", limit=True, offset=False)
    assert terminal.sent == []


@pytest.mark.parametrize("name, arguments, problem", [
    ("trade_get_open", {"side": "up"}, "side: "),
    ("trade_place", {**ORDER, "volume": "much"}, "volume: Input should be a valid number"),
    ("data_fetch_candles", {"symbol": "XRPUSD", "limit": 0}, "limit: Input should be greater than or equal to 1."),
    ("tools_list", {"category": "nonsense"}, "category: Input should be 'data', 'symbols'"),
    ("tools_list", {"limit": 0}, "limit: Input should be greater than or equal to 1."),
    ("market_ticker", {}, "symbol is required."),
    ("data_fetch_candles", {"symbol": "XRPUSD", "denoise": {"method": "ema", "lenght": 3}}, "denoise.lenght is not a known name."),
    ("trade_risk_analyze", {"sizing": {"method": "best"}}, "sizing has a wrong 'method'; use 'fixed_fraction', 'kelly'."),
    ("trade_risk_analyze", {"sizing": {"method": "kelly", "win_rate": 0.5, "avg_win": 1.2}}, "avg_loss is required."),
    ("portfolio_risk_decompose", {"horizon_bars": ""}, "horizon_bars has too few values; it takes at least 1."),
    ("forecast_backtest_run", {"symbol": "XRPUSD", "anchors": ["2026-08-01"] * 201}, "too many values; it takes at most 200."),
    ("volatility_term_structure", {"symbol": "XRPUSD", "horizons": [5.5, 10]}, "horizons must be whole numbers, such as 5,"),
])
def test_a_wrong_value_is_explained_without_the_jargon_of_pydantic(terminal, name, arguments, problem):
    answer = text_of(call(name, **arguments))

    assert problem in answer and "error_code: invalid_input" in answer
    assert "pydantic" not in answer and "type=" not in answer
    assert terminal.sent == []


def test_events_can_be_watched_by_their_names(terminal):
    """The answer to a mistake recommended names, but over MCP only objects were taken."""
    for watchers in (["position_closed"], [{"type": "position_closed"}, "sl_hit"], "position_closed,sl_hit"):
        answer = text_of(call("wait_event", symbol="BTCUSD", max_wait_seconds=0, watch_for=watchers))
        assert "wait_event_timeout" in answer

    offered = {tool.name: tool for tool in mcp._tool_manager.list_tools()}["wait_event"].parameters
    names = offered["properties"]["watch_for"]["items"]["oneOf"][0]["enum"]
    assert {"position_closed", "sl_hit", "order_filled", "tick_count_drought"} <= set(names)
    assert not {"price_touch_level", "stop_threat"} & set(names)  # They need more than a name.


def test_every_published_name_is_an_argument_of_the_tool():
    """The published names decide what is refused, so none may be missing and none may lead nowhere."""
    for tool in mcp._tool_manager.list_tools():
        taken = {field.alias or name for name, field in tool.fn_metadata.arg_model.model_fields.items()}
        assert set(tool.parameters["properties"]) == taken, tool.name


def test_every_advice_names_an_argument_that_some_tool_has():
    names = {name for tool in mcp._tool_manager.list_tools() for name in tool.parameters["properties"]}
    advised = {meant.partition("=")[0] for choices in _KNOWN_AS.values() for meant in choices}

    assert advised <= names


SEVERAL_VALUES = {
    "anchors": ["2026-12-01T10:00:00Z", "2026-12-02T10:00:00Z"], "confidence": [0.9, 0.995], "engine": ["native", "stock_pattern"],
    "fields": ["pe_ratio", "rsi_14"], "horizon_bars": [1, 5], "horizons": [5, 20, 60], "impact": ["high", "medium"],
    "markout_seconds": [5, 30], "methods": ["naive", "drift"], "ohlcv": ["open", "close"], "percentiles": [2.5, 66.6666667, 97.5],
    "score_fields": ["return", "range"], "sections": ["quote", "status"], "symbol": ["XRPUSD", "BTCUSD"],
    "symbols": ["XRPUSD", "BTCUSD"], "tests": ["adf", "kpss"], "timeframes": ["H1", "H4"],
    "weights": [0.2, 0.3, 0.5], "whitelist": ["doji", "hammer"],
}
NEEDED = {"symbol": "XRPUSD", "symbols": "XRPUSD,BTCUSD", "group": None}


def test_several_values_are_a_list_or_separated_by_commas_in_every_tool():
    """volatility_term_structure took horizons only as text, and market_relative_strength only as a list."""
    asked, one_form = set(), []
    for tool in mcp._tool_manager.list_tools():
        model = request_model_of(inspect.unwrap(tool.fn))
        needed = {name: NEEDED.get(name) for name in tool.parameters.get("required", ())}

        def read(name, value):
            given = {**needed, name: value, **({"mode": "classic"} if name == "engine" else {})}
            read_as = model.model_validate(given).model_dump() if model else checked_values(tool.fn_metadata.arg_model, given)
            return read_as[name]

        for name, schema in tool.parameters["properties"].items():
            options = schema.get("anyOf", [schema])
            listed = any(option["items"].get("type") in ("string", "integer", "number") for option in options if "items" in option)
            text = f"{schema.get('description')} {schema.get('default')}".lower()
            if not listed and not (re.search(r"\bcommas?\b", text) and any(option.get("type") == "string" for option in options)):
                continue
            if tool.name == "report_generate" or name == "output_fields":
                continue  # They read both forms later.
            if not {"array", "string"} <= {option.get("type") for option in options}:
                one_form.append((tool.name, name))
                continue
            values = SEVERAL_VALUES[name]
            forms = [read(name, form) for form in (values, ",".join(map(str, values)), json.dumps(values))]
            assert forms[0] == forms[1] == forms[2], (tool.name, name)
            asked.add(name)
    assert one_form == []
    assert asked == SEVERAL_VALUES.keys()


@pytest.mark.parametrize("tool, name, listed, alone", [
    ("portfolio_risk_decompose", "confidence", [0.95], 0.95), ("portfolio_risk_decompose", "horizon_bars", [2], 2),
    ("trade_var_cvar_calculate", "confidence", [0.95], 0.95), ("trade_var_cvar_calculate", "horizon_bars", [2], 2),
    ("volatility_term_structure", "horizons", [10], 10),
])
def test_a_single_number_can_stand_alone_or_in_a_list(tool, name, listed, alone):
    """The two tools for the value at risk answer the same question, but one took only numbers and the other only lists."""
    more = {"symbol": "XRPUSD"} if tool == "volatility_term_structure" else {}
    in_a_list, as_number = (json_answer(tool, lookback=300, **more, **{name: value}) for value in (listed, alone))
    volatile = {"request_id", "as_of", "valuation_time"}
    assert in_a_list["success"] is True
    assert {key: value for key, value in in_a_list.items() if key not in volatile} == {
        key: value for key, value in as_number.items() if key not in volatile
    }


@pytest.mark.parametrize("tool, more", [
    ("cointegration_test", {}), ("correlation_matrix", {}), ("causal_discover_signals", {}), ("market_scan", {}),
    ("market_radar", {}), ("market_relative_strength", {}), ("cross_correlation", {}),
    ("wait_event", {"max_wait_seconds": 0.1, "watch_for": [{"type": "price_touch_level", "level": 1e-9}], "json": True}),
])
def test_symbols_are_a_list_or_separated_by_commas(monkeypatch, tool, more):
    """Seven tools refused a list, and wait_event refused the text. Some clients write a list as JSON text."""
    connect(monkeypatch, _mt5_stub)
    names = ["XRPUSD", "BTCUSD"]
    answers = [text_of(call(tool, symbols=symbols, **more)) for symbols in (names, "XRPUSD, BTCUSD", json.dumps(names))]

    assert all("invalid_input" not in answer and "BTCUSD" in answer for answer in answers)
    empty = call(tool, symbols=[], **more)
    assert empty.isError and "symbol" in text_of(empty)
