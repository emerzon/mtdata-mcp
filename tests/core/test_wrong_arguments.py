"""The same mistake has the same code and advice on the command line, over MCP and over the Web API."""

import pytest
from fastapi import HTTPException

from mtdata.core.web_api_tools import invoke_tool_for_webapi
from tests.core._terminal import Terminal, connect, json_answer
from tests.core.cli._program import run

_mt5_stub = Terminal()

ORDER = {"symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.06}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


def over_http(tool, arguments):
    with pytest.raises(HTTPException) as refused:
        invoke_tool_for_webapi(tool, arguments=arguments, confirm=True)
    return refused.value.status_code, refused.value.detail


def without(*names, **more):
    return {**{name: value for name, value in ORDER.items() if name not in names}, **more}


@pytest.mark.parametrize("tool, arguments, code, word", [
    ("trade_place", without(volume=0), "invalid_input", "volume"),
    ("trade_place", without("volume"), "invalid_input", "volume"),
    ("trade_place", without("stop_loss", sl=1.06), "invalid_input", "use stop_loss"),
    ("trade_place", without("order_type", action="BUY"), "invalid_input", "order_type"),
    ("data_fetch_candles", {"symbol": "XRPUSD", "timeframe": "H7"}, "invalid_input", "timeframe"),
    ("market_ticker", {"symbol": "XRPUSD", "detail": "all"}, "invalid_input", "detail"),
    ("market_ticker", {"symbol": "XRPUSD", "detial": "full"}, "invalid_input", "did you mean detail"),
    ("forecast_generate", {"symbol": "XRPUSD", "start": "2026-12-10", "end": "2026-12-01"}, "invalid_date_range", "start"),
    ("forecast_generate", {"symbol": "XRPUSD", "start": "garbage"}, "invalid_datetime", "ISO 8601"),
    ("patterns_detect", {"symbol": "XRPUSD", "start": "2099-01-01"}, "future_date_range", "current"),
    ("trade_place", without("stop_loss"), "missing_stop_loss", "stop_loss"),
    ("trade_place", without(stop_loss=1.09), "invalid_stop_loss", "stop_loss"),
    ("trade_place", without(price=1.05), "price_not_allowed", "price"),
    ("trade_close", {"dry_run": False}, "close_scope_required", "close_all"),
    ("trade_close", {"symbol": "XRPUSD", "dry_run": False}, "confirmation_required", "confirm_close_all=true"),
])
def test_a_wrong_argument_is_the_same_mistake_everywhere(terminal, tool, arguments, code, word):
    options = [text for name, value in arguments.items() for text in (f"--{name.replace('_', '-')}", str(value))]
    command_line, mcp = run(tool, *options, "--json"), json_answer(tool, **arguments)
    status, web = over_http(tool, arguments)
    assert (command_line.answer["error_code"], mcp["error_code"], web["error_code"]) == (code,) * 3
    assert (command_line.status, status) == (2, 422)
    for answer in (mcp, web):
        assert word in f"{answer['error']} {answer.get('remediation')}", answer
    as_option = word.replace("=", " ").replace("_", "-")
    assert as_option in str(command_line.answer).replace("--", "").replace("_", "-"), command_line.answer
    assert terminal.sent == []


@pytest.mark.parametrize("tool, arguments, advice", [
    ("trade_place", without("order_type", side="BUY"), "side (use order_type)"),
    ("trade_history", {"ticket": 5}, "ticket (use position_ticket)"),
])
def test_names_that_only_the_command_line_knows_are_explained_to_the_others(tool, arguments, advice):
    """trade_history(ticket=5) was told to use deal_ticket or order_ticket, but trade_get_open shows a position."""
    (status, web), mcp = over_http(tool, arguments), json_answer(tool, **arguments)
    assert status == 422 and web["error"] == mcp["error"] == f"Unknown argument: {advice}."
    assert web["error_code"] == mcp["error_code"] == "invalid_input" and set(web["valid_arguments"]) < set(mcp["valid_arguments"])


def test_a_preview_names_what_a_live_call_needs_in_the_words_of_its_client():
    """A web client read '--confirm-close-all true'."""
    over_mcp = json_answer("trade_close", symbol="XRPUSD")
    web = invoke_tool_for_webapi("trade_close", arguments={"symbol": "XRPUSD"})["result"]
    command_line = run("trade_close", "--symbol", "XRPUSD", "--json").answer
    assert over_mcp["success"] is web["success"] is command_line["success"] is True
    assert over_mcp["required_confirmation"] == web["required_confirmation"] == "confirm_close_all=true"
    assert command_line["required_confirmation"] == "--confirm-close-all true"
