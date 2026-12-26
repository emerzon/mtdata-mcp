"""Requests that had to wait long for MetaTrader, sent over HTTP or on the command line. MCP has tests of its own."""

from __future__ import annotations

from uuid import uuid4

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api
from mtdata.shared import request_context
from tests.core._terminal import Terminal, connect, raw_answer
from tests.core.cli._program import run
from tests.core.web_api._broker import local_client

_mt5_stub = Terminal()
TOKEN = "a-token-for-tests-only-0123456789"
ORDER = {"symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.06, "take_profit": 1.08}
# The terminal has position 70001 (BUY, stop at 1.06511), 70002 (SELL, no stop) and order 71001 (BUY_LIMIT, stop at 1.06161).


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(auth_token=TOKEN))
    monkeypatch.setattr(request_context, "ORDER_WAIT_LIMIT_SECONDS", 0.0)
    return connect(monkeypatch, _mt5_stub)


def over_http(tool, **arguments):
    response = local_client().post(
        f"/api/v1/tools/{tool}/invoke", headers={"Authorization": f"Bearer {TOKEN}"},
        json={"arguments": {**arguments, "dry_run": False}, "confirm": True},
    )
    return response.status_code, response.json()


def on_the_command_line(tool, **arguments):
    options = [word for name, value in arguments.items() for word in (f"--{name.replace('_', '-')}", str(value).lower())]
    ended = run(tool, *options, "--dry-run", "false", "--json")
    return ended.status, ended.answer


@pytest.mark.parametrize("ask, failed", [(over_http, 400), (on_the_command_line, 1)])
@pytest.mark.parametrize("tool, arguments", [
    ("trade_place", ORDER),
    ("trade_modify", {"ticket": 70_001, "stop_loss": 1.05}),
    ("trade_modify", {"ticket": 70_001, "clear_stop_loss": True}),
    ("trade_modify", {"ticket": 71_001, "price": 1.064}),
])
def test_what_raises_the_risk_is_not_sent_late(terminal, ask, failed, tool, arguments):
    """An order went out minutes later, at the price of that moment, although its client had long given up."""
    status, answer = ask(tool, **arguments)
    assert (status, answer["error_code"], answer["order_sent"]) == (failed, "cancelled_before_send", False)
    assert "had to wait" in answer["error"] and "call again" in answer["remediation"]
    assert terminal.sent == []


@pytest.mark.parametrize("ask", [over_http, on_the_command_line])
@pytest.mark.parametrize("tool, arguments", [
    ("trade_close", {"ticket": 70_001}),
    ("trade_close", {"ticket": 71_001, "target": "pending"}),
    ("trade_modify", {"ticket": 70_001, "stop_loss": 1.067}),
    ("trade_modify", {"ticket": 70_002, "stop_loss": 65_000}),
    ("trade_modify", {"ticket": 70_001, "take_profit": 1.09}),
    ("trade_modify", {"ticket": 71_001, "stop_loss": 1.063}),
])
def test_a_close_or_a_closer_stop_goes_out_however_late(terminal, ask, tool, arguments):
    """While the terminal stays busy, no repeated close would get through."""
    ask(tool, **arguments)
    assert len(terminal.sent) == 1


def test_the_time_of_a_command_ends_with_it(terminal):
    """It went on in the whole program, so that whatever else came later seemed to have waited since then."""
    assert run("trade_get_open").status == 0
    raw_answer("trade_modify", ticket=70_001, stop_loss=1.05, dry_run=False)
    assert len(terminal.sent) == 1


@pytest.mark.parametrize("ask", [over_http, on_the_command_line])
def test_the_key_of_a_late_order_stays_free(terminal, monkeypatch, ask):
    key = uuid4().hex
    ask("trade_place", **ORDER, idempotency_key=key)
    assert terminal.sent == []
    monkeypatch.setattr(request_context, "ORDER_WAIT_LIMIT_SECONDS", 30.0)
    ask("trade_place", **ORDER, idempotency_key=key)
    assert len(terminal.sent) == 1
