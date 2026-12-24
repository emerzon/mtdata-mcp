"""What an MCP client sends reaches the tool as it was sent, or is refused before the tool runs."""

from __future__ import annotations

import json

import pytest

from mtdata.core._mcp_instance import mcp
from mtdata.core._mcp_server import _KNOWN_AS
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._client import call, text_of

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
    answer = refused("trade_place", **ORDER, sl=1.05, tp=1.08, require_sl_tp=False)

    assert "sl (use stop_loss), tp (use take_profit)" in answer
    assert terminal.sent == []


def test_a_former_name_does_not_close_the_winners_too(terminal):
    answer = refused("trade_close", symbol="XRPUSD", loss_only=True, dry_run=False, confirm_close_all=True)

    assert "loss_only (use pnl_filter=loss)" in answer
    assert terminal.sent == []


@pytest.mark.parametrize("name, arguments, advice", [
    ("tools_list", {"limt": 2}, "limt (did you mean limit?)"),
    ("strategy_backtest", {"symbol": "XRPUSD", "cost_model": "fixed"}, "cost_model (was removed. Trades are charged the broker's"),
    ("market_ticker", {"symbol": "XRPUSD", "nonsense": 1}, "Unknown argument: nonsense. The tool"),
    ("trade_get_open", {"__cli_raw": True}, "Unknown argument: __cli_raw."),
])
def test_the_message_says_what_to_write_instead(name, arguments, advice):
    assert advice in refused(name, **arguments)


def test_a_client_that_wants_json_gets_the_refusal_as_json():
    answer = json.loads(text_of(call("tools_list", limt=2, json=True)))

    assert (answer["success"], answer["error_code"], answer["operation"]) == (False, "invalid_input", "tools_list")
    assert {"limit", "search", "json", "output_fields"} <= set(answer["valid_arguments"])


def test_every_published_name_is_an_argument_of_the_tool():
    """The published names decide what is refused, so none may be missing and none may lead nowhere."""
    for tool in mcp._tool_manager.list_tools():
        taken = {field.alias or name for name, field in tool.fn_metadata.arg_model.model_fields.items()}
        assert set(tool.parameters["properties"]) == taken, tool.name


def test_every_advice_names_an_argument_that_some_tool_has():
    names = {name for tool in mcp._tool_manager.list_tools() for name in tool.parameters["properties"]}
    advised = {meant.partition("=")[0] for choices in _KNOWN_AS.values() for meant in choices}

    assert advised <= names
