"""What an MCP client gets: failures are marked as such, and JSON is JSON."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mtdata.bootstrap.settings import trade_guardrails_config
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._client import call, text_of
from tests.core.test_answer_forms import strict_json

_mt5_stub = Terminal()

ORDER = {"symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.06, "take_profit": 1.08}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("name, arguments, failed", [
    ("market_ticker", {"symbol": "XRPUSD"}, False),
    ("market_status", {"symbol": "XRPUSD,NOPE"}, False),  # One of two symbols failed.
    ("market_ticker", {"symbol": "NOPE"}, True),
    ("market_ticker", {"symbol": "XRPUSD", "detail": "all"}, True),
    ("trade_get_open", {"side": "up"}, True),
    ("trade_place", ORDER, False),
    ("trade_place", {**ORDER, "stop_loss": 1.09}, True),  # A preview of an order that cannot be sent.
])
def test_failures_are_marked_for_programs(name, arguments, failed, as_json):
    """Agent frameworks look at isError. It was false for all failures that the library did not find itself."""
    result = call(name, **arguments, json=as_json)

    answer = strict_json(text_of(result)) if as_json else text_of(result)
    said = answer.get("success") is False if as_json else "success: false" in answer
    assert result.isError is said is failed
    assert result.structuredContent is None


@pytest.mark.parametrize("as_json", [False, True])
def test_the_comment_of_an_order_is_shown_as_it_goes_out(terminal, as_json):
    """'scalp --magic 5 --side long' was shown as 'scalp magic=5 side long', which is not what the broker got."""
    comment = "scalp --magic 5 --side long"
    order = {**ORDER, "comment": comment, "json": as_json}

    preview, live = text_of(call("trade_place", **order, detail="full")), text_of(call("trade_place", **order, dry_run=False))

    assert terminal.sent[0]["comment"] == comment
    assert comment in preview and comment in live and "magic=5" not in preview + live
    terminal.positions[0] = terminal.positions[0]._replace(comment=comment)
    assert comment in text_of(call("trade_get_open", json=as_json))


@pytest.mark.parametrize("as_json", [False, True])
def test_a_long_comment_is_quoted_as_it_goes_out(as_json):
    text = text_of(call("trade_close", ticket=70_001, comment="scalp --magic 5 --detail full of it", json=as_json))
    assert "goes out as 'scalp --magic 5 --detail full'" in text


def test_a_closed_terminal_is_a_failure(terminal, monkeypatch):
    monkeypatch.setattr(terminal, "initialize", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(terminal, "terminal_info", lambda: None)
    monkeypatch.setattr(terminal, "account_info", lambda: None)

    for name, arguments in [("market_ticker", {"symbol": "XRPUSD"}), ("trade_get_open", {}), ("symbols_list", {})]:
        result = call(name, **arguments)
        assert result.isError and "Failed to connect to MetaTrader5" in text_of(result), name


def test_missing_values_are_null(terminal):
    """PSAR has only one of its two lines at any time. The other one was written as NaN, which no JSON parser reads."""
    text = text_of(call("data_fetch_candles", symbol="XRPUSD", limit=5, indicators="psar", json=True))

    rows = strict_json(text)["data"]
    assert len(rows) == 5 and any(value is None for value in rows[0].values())
    assert "\n" not in text and '": ' not in text  # Blanks made the text a third longer.


def test_numbers_and_booleans_of_numpy_stay_what_they_are(monkeypatch):
    """They became texts, and a program that tests the text 'False' gets true."""
    monkeypatch.setattr(
        "mtdata.core.market_status.run_logged_operation",
        lambda *_args, **_kwargs: {"success": np.True_, "open": np.False_, "count": np.int64(5), "rates": np.arange(3)},
    )
    answer = json.loads(text_of(call("market_status", symbol="XRPUSD", json=True)))

    assert (answer["success"], answer["open"], answer["count"], answer["rates"]) == (True, False, 5, [0, 1, 2])


@pytest.mark.parametrize("tool, arguments, also", [
    ("trade_place", ORDER, ""), ("trade_modify", {"ticket": 70_001, "stop_loss": 1.06}, ""),
    ("trade_close", {"ticket": 70_001}, ""), ("trade_close", {"symbol": "XRPUSD"}, " and confirm_close_all=true"),
    ("trade_close", {"symbol": "XRPUSD", "confirm_close_all": True}, ""),
])
def test_a_preview_that_is_fine_says_how_to_send_it(terminal, tool, arguments, also):
    """'success: true' and 'Nothing was sent.', without a word about the switch."""
    assert f"Repeat the call with dry_run=false{also} to send it." in text_of(call(tool, **arguments))
    assert terminal.sent == []


def test_a_refused_live_order_is_a_failure(terminal):
    trade_guardrails_config.activate_fail_closed("test")  # conftest puts the limits back.

    result = call("trade_place", **ORDER, dry_run=False)

    assert result.isError and "order_sent: false" in text_of(result)
    assert terminal.sent == []
