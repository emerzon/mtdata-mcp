"""``output_fields`` chooses what an answer shows. It never changes what the answer says about an executed order."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from mtdata.core import _mcp_tools
from mtdata.core.web_api_tools import invoke_tool_for_webapi
from tests.core._terminal import Result, Terminal, connect
from tests.core.mcp_server._client import call, text_of

_mt5_stub = Terminal()

ORDER = {
    "symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.06, "take_profit": 1.08, "dry_run": False,
}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    terminal = connect(monkeypatch, _mt5_stub)

    def fill(request):
        terminal.positions.append(terminal._position(
            90_001, request["symbol"], request["type"], request["volume"], request["price"],
            sl=request["sl"], tp=request["tp"], magic=request["magic"],
        ))
        return Result(10009, 0, 90_001, request["volume"], 1.07006, 1.06998, 1.07006, "done", 1, 0, request)

    terminal.reply = fill
    return terminal


@pytest.mark.parametrize("fields", ["", "  ", [], [""], "ticket", "order_id", "order_id,ticket"])
def test_a_live_order_stays_a_success_whatever_fields_are_asked_for(terminal, fields):
    """Blank or wrong names replaced the answer by a failure with the advice to retry, although the order was sent."""
    answer = text_of(call("trade_place", **ORDER, output_fields=fields))

    assert answer.startswith("success: true\n")
    assert "ticket: 90001" in answer and "order_sent: true" in answer
    assert ("unresolved_output_fields[1]: order_id" in answer) == ("order_id" in fields)
    assert len(terminal.sent) == 1


def test_a_repeated_order_says_that_it_was_not_sent_again_whatever_fields_are_asked_for(terminal):
    """The price of the first order looked like a second fill, with order_sent=true."""
    first, again = (
        text_of(call("trade_place", **ORDER, idempotency_key="only the price", output_fields="price")) for _ in range(2)
    )

    assert "price: 1.07006" in first and "sent_by_this_call" not in first
    assert "price: 1.07006" in again and "duplicate: true" in again and "sent_by_this_call: false" in again
    assert len(terminal.sent) == 1


def test_the_web_api_does_not_answer_an_executed_order_with_an_error_status(terminal):
    answer = invoke_tool_for_webapi("trade_place", arguments={**ORDER, "output_fields": "order_id"}, confirm=True)

    assert answer["success"] is True and answer["result"]["ticket"] == 90_001
    assert len(terminal.sent) == 1


def test_a_path_that_cannot_be_right_is_refused_before_the_order(terminal):
    fields = "price,sl_tp_result..status"
    answer = text_of(call("trade_place", **ORDER, output_fields=fields))
    with pytest.raises(HTTPException) as refusal:
        invoke_tool_for_webapi("trade_place", arguments={**ORDER, "output_fields": fields}, confirm=True)

    assert "error_code: invalid_input" in answer and refusal.value.status_code == 422
    assert all("'sl_tp_result..status' has an empty name" in text for text in (answer, refusal.value.detail["error"]))
    assert terminal.sent == []


@pytest.mark.parametrize("part", ["apply_public_output_profile", "format_result_minimal"])
def test_an_answer_that_cannot_be_presented_is_shown_as_it_is(monkeypatch, part):
    """An executed order came back as 'Error executing tool'."""
    def broken(*_args, **_kwargs):
        raise KeyError("a bug in the presentation")

    monkeypatch.setattr(_mcp_tools, part, broken)
    answer = text_of(call("trade_place", **ORDER))

    assert "90001" in answer and "TRADE_RETCODE_DONE" in answer and "bug" not in answer


def test_a_wrong_name_shows_the_columns_of_all_rows():
    """The list had forecast, but not forecast.value, so nobody could find the right name for forecast.price."""
    answer = text_of(call("forecast_generate", symbol="XRPUSD", method="theta", horizon=3, output_fields="forecast.price"))
    assert "forecast.value" in answer and "forecast.lower_price" in answer


def test_a_query_with_only_wrong_names_fails_and_names_the_right_ones():
    answer = text_of(call("market_ticker", symbol="XRPUSD", output_fields="prise"))

    assert "error_code: output_fields_unresolved" in answer
    assert "bid" in answer.partition("valid_output_fields")[2]
