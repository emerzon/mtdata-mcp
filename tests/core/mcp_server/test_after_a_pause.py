"""While MetaTrader is busy, its package lets no other thread of Python run, so the whole server stands still.

What comes in meanwhile is read afterwards, all at once: an order, and the stop that the user has pressed since.
"""

from __future__ import annotations

import asyncio
import ctypes
import sys
import time

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ClientRequest,
)

from mtdata.shared import request_context
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._client import (
    cancel_last_request,
    cancel_request,
    session,
    text_of,
)

_mt5_stub = Terminal()
ORDER = {"symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.06, "take_profit": 1.08, "dry_run": False}

_wait_like_the_package = ctypes.PyDLL("kernel32").Sleep  # Unlike WinDLL and time.sleep, it keeps Python's lock.


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


@pytest.mark.parametrize("read_first", ["the stop", "the order"])
def test_an_order_is_not_sent_if_its_stop_is_read_with_it(terminal, read_first):
    """Over HTTP both are requests of their own, and the library dropped a stop that it read before its call had begun."""
    async def user_presses_stop():
        async with session() as client:
            if read_first == "the stop":
                await cancel_request(client, client._request_id)
            order = asyncio.create_task(client.call_tool("trade_place", ORDER))
            if read_first == "the order":
                await asyncio.sleep(0)
                await cancel_last_request(client)
            return await order, await client.call_tool("trade_get_open", {})

    order, later = asyncio.run(user_presses_stop())
    assert order.isError and text_of(order) == "The client cancelled the call before it began. Nothing was done."
    assert terminal.sent == []
    assert "success: true" in text_of(later)


def test_the_number_of_a_cancelled_call_can_be_used_again(terminal):
    """Some clients number all their calls alike. They got no answer but this one any more."""
    async def ask_twice():
        async with session() as client:
            answers = []
            await client.call_tool("trade_get_open", {})
            await cancel_last_request(client)  # It comes too late for the call that it means.
            for _ in range(2):
                client._request_id -= 1
                answers.append(await client.send_request(
                    ClientRequest(CallToolRequest(params=CallToolRequestParams(name="trade_get_open", arguments={}))), CallToolResult,
                ))
            return answers

    first, second = asyncio.run(ask_twice())
    assert first.isError and "success: true" in text_of(second)


def test_a_stop_counts_that_comes_while_the_terminal_answers_the_last_question(terminal, monkeypatch):
    """Right before the send, mtdata asks the terminal once more. It went on at once, and the stop was read too late."""
    async def user_presses_stop():
        loop = asyncio.get_running_loop()
        async with session() as client:
            def terminal_info():
                if sys._getframe(1).f_code.co_name == "order_send":
                    asyncio.run_coroutine_threadsafe(cancel_last_request(client), loop)
                    _wait_like_the_package(700)
                return Terminal.terminal_info(terminal)

            monkeypatch.setattr(terminal, "terminal_info", terminal_info)
            with pytest.raises(McpError, match="Request cancelled"):
                await client.call_tool("trade_place", ORDER)

    asyncio.run(user_presses_stop())
    assert terminal.sent == []


def ask_while_the_terminal_is_busy(terminal, monkeypatch, tool: str, arguments: dict) -> tuple[str, str]:
    """The answers to a call that comes during a pause, which is longer than an order may wait, and to one right after it."""
    monkeypatch.setattr(request_context, "ORDER_WAIT_LIMIT_SECONDS", 1.5)

    async def ask():
        loop = asyncio.get_running_loop()
        async with session() as client:
            calls = []

            def symbol_info_tick(symbol):
                if not calls:
                    calls.append(asyncio.run_coroutine_threadsafe(client.call_tool(tool, arguments), loop))
                    _wait_like_the_package(2000)
                return Terminal.symbol_info_tick(terminal, symbol)

            monkeypatch.setattr(terminal, "symbol_info_tick", symbol_info_tick)
            await client.call_tool("market_ticker", {"symbol": "XRPUSD"})
            after = await client.call_tool(tool, arguments)
            return text_of(await asyncio.wrap_future(calls[0])), text_of(after)

    return asyncio.run(ask())


@pytest.mark.parametrize("tool, arguments", [
    ("trade_place", ORDER), ("trade_modify", {"ticket": 70_001, "stop_loss": 1.05, "dry_run": False}),
])
def test_an_order_is_as_old_as_the_pause_in_which_it_came(terminal, monkeypatch, tool, arguments):
    """It counted from when the server had read it, and went out however long its client had waited."""
    for late in ask_while_the_terminal_is_busy(terminal, monkeypatch, tool, arguments):
        assert "error_code: cancelled_before_send" in late and "The call had to wait" in late
    assert terminal.sent == []


@pytest.mark.parametrize("tool, arguments", [
    ("trade_close", {"ticket": 70_001, "dry_run": False}),
    ("trade_modify", {"ticket": 70_001, "stop_loss": 1.067, "dry_run": False}),
])
def test_a_way_out_counts_from_when_it_was_read(terminal, monkeypatch, tool, arguments):
    """A close that had not waited at all was refused, and so was each repetition within the next second."""
    for answer in ask_while_the_terminal_is_busy(terminal, monkeypatch, tool, arguments):
        assert "cancelled_before_send" not in answer
    assert terminal.sent and {request["position"] for request in terminal.sent} == {70_001}


@pytest.mark.parametrize("reads_first", [0.0, 0.1])
def test_calls_right_after_a_pause_count_from_its_start_and_later_ones_as_new(reads_first):
    def age() -> float:
        return time.monotonic() - request_context.begin_client_call().arrived

    async def pause():
        age()  # With the first call, the server begins to watch itself.
        await asyncio.sleep(0.3)
        time.sleep(0.8)
        await asyncio.sleep(reads_first)
        ages = [age()]
        while ages[-1] > 0.1 and len(ages) < 50:
            await asyncio.sleep(0.2)
            ages.append(age())
        return ages

    ages = asyncio.run(pause())
    assert ages[0] >= 0.8 and ages[-1] <= 0.1
