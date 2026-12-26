"""Calls whose client gives up: a live order that was not sent yet stays unsent, and waits end."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import McpError

from mtdata.core.trading.gateway import send_order_once, watch_sent_requests
from mtdata.shared import request_context
from mtdata.utils.mt5 import mt5_adapter
from tests.core._terminal import Result, Terminal, connect
from tests.core.mcp_server._client import call, cancel_last_request, session, text_of

_mt5_stub = Terminal()

ORDER = {
    "symbol": "XRPUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.06, "take_profit": 1.08, "dry_run": False,
}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


@pytest.fixture
def slow_quote(terminal, monkeypatch):
    """An order waits for its quote until ``release``, and the server reads on meanwhile, as when another order has the lock.

    If the terminal itself is busy, the server stands still. See test_after_a_pause.py.
    """
    asked, release = threading.Event(), threading.Event()

    def symbol_info_tick(symbol):
        asked.set()
        assert release.wait(10.0)
        return Terminal.symbol_info_tick(terminal, symbol)

    monkeypatch.setattr(terminal, "symbol_info_tick", symbol_info_tick)
    return asked, release


def fill(terminal, *, protected=True):
    """Fill orders as a broker does. Without ``protected`` it ignores the stop, so that the tool has to set it later."""
    def reply(request):
        if request["action"] == terminal.TRADE_ACTION_SLTP:
            terminal.positions[-1] = terminal.positions[-1]._replace(sl=request["sl"], tp=request["tp"])
        else:
            levels = {"sl": request["sl"], "tp": request["tp"]} if protected else {}
            terminal.positions.append(terminal._position(
                90_001, request["symbol"], request["type"], request["volume"], request["price"], **levels,
                magic=request["magic"],
            ))
        return Result(10009, 0, 90_001, request.get("volume", 0.0), 1.07006, 1.06998, 1.07006, "done", 1, 0, request)

    terminal.reply = reply


@pytest.mark.parametrize("give_up", ["cancel", "close the session"])
def test_an_order_that_waits_for_the_terminal_is_not_sent(terminal, slow_quote, caplog, give_up):
    """The client was told that the request was cancelled, and the order went out as soon as the terminal was free."""
    asked, release = slow_quote

    async def user_presses_stop():
        async with session() as client:
            order = asyncio.create_task(client.call_tool("trade_place", {**ORDER, "idempotency_key": give_up}))
            assert await asyncio.to_thread(asked.wait, 10.0)
            if give_up == "cancel":
                await cancel_last_request(client)
                with pytest.raises(McpError, match="Request cancelled"):
                    await order
            else:
                threading.Timer(0.2, release.set).start()  # The server ends only after its last call.
                return
            release.set()

    asyncio.run(user_presses_stop())
    assert terminal.sent == []
    assert "The client cancelled the call before anything was sent to the broker." in caplog.text

    fill(terminal)
    again = text_of(call("trade_place", **ORDER, idempotency_key=give_up))
    assert "order_sent: true" in again and "duplicate" not in again
    assert len(terminal.sent) == 1


@pytest.mark.parametrize("name, arguments, requests", [
    ("trade_place", {**ORDER, "order_type": "BUY_LIMIT", "price": 1.065}, 1),
    ("trade_modify", {"ticket": 70_001, "stop_loss": 1.05, "dry_run": False}, 1),
    ("trade_close", {"ticket": 70_001, "dry_run": False}, 1),
    ("trade_close", {"close_all": True, "confirm_close_all": True, "dry_run": False}, 2),
])
def test_a_late_request_is_not_sent_and_its_key_stays_free(terminal, monkeypatch, name, arguments, requests):
    """Not every client says that it has given up. The Python client does not."""
    key = f"late {name} {len(arguments)}"
    with monkeypatch.context() as patch:
        patch.setattr(request_context, "ORDER_WAIT_LIMIT_SECONDS", 0.0)
        late = call(name, **arguments, idempotency_key=key)

    assert late.isError
    assert "error_code: cancelled_before_send" in text_of(late) and "order_sent: false" in text_of(late)
    assert terminal.sent == []

    assert "order_sent: true" in text_of(call(name, **arguments, idempotency_key=key))
    assert len(terminal.sent) == requests


def test_giving_up_counts_until_the_moment_of_the_send(terminal, monkeypatch):
    """Right before a request goes out, mtdata asks the terminal once more, and the terminal can take its time."""
    def send():
        given_up = request_context.begin_client_call()
        monkeypatch.setattr(terminal, "terminal_info", given_up.cancelled.set)
        mt5_adapter.order_send({"symbol": "XRPUSD"})

    with pytest.raises(request_context.CallAbandoned):
        contextvars.copy_context().run(send)
    assert terminal.sent == []


def test_a_request_that_was_held_back_does_not_count_as_sent():
    """Who watches the requests of a call must not take it for one whose outcome is unknown."""
    def order_send(_request):
        raise request_context.CallAbandoned

    with watch_sent_requests() as sent, pytest.raises(request_context.CallAbandoned):
        send_order_once(SimpleNamespace(order_send=order_send), {})
    assert sent == []


def test_a_filled_position_gets_its_stop_although_the_client_has_given_up(terminal, monkeypatch, caplog):
    fill(terminal, protected=False)
    fill_order = terminal.reply
    sent, cancelled = threading.Event(), threading.Event()

    def reply(request):
        sent.set()
        assert cancelled.wait(10.0)
        return fill_order(request)

    terminal.reply = reply

    async def user_presses_stop():
        async with session() as client:
            order = asyncio.create_task(client.call_tool("trade_place", ORDER))
            assert await asyncio.to_thread(sent.wait, 10.0)
            await cancel_last_request(client)
            with pytest.raises(McpError, match="Request cancelled"):
                await order
            cancelled.set()

    asyncio.run(user_presses_stop())

    assert [request["action"] for request in terminal.sent] == [terminal.TRADE_ACTION_DEAL, terminal.TRADE_ACTION_SLTP]
    assert (terminal.positions[-1].sl, terminal.positions[-1].tp) == (1.06, 1.08)
    assert "does not know the outcome: success: true" in caplog.text


def test_an_order_that_the_broker_wants_at_a_new_price_stays_unsent_after_that(terminal, caplog):
    """The user had pressed stop and got no answer. A second request opened a position all the same."""
    sent, cancelled = threading.Event(), threading.Event()

    def reply(request):
        sent.set()
        assert cancelled.wait(10.0)
        return Result(terminal.TRADE_RETCODE_REQUOTE, 0, 0, 0.0, 0.0, 1.06998, 1.07006, "Requote", 1, 0, request)

    terminal.reply = reply

    async def user_presses_stop():
        async with session() as client:
            order = asyncio.create_task(client.call_tool("trade_place", {**ORDER, "idempotency_key": "requoted"}))
            assert await asyncio.to_thread(sent.wait, 10.0)
            await cancel_last_request(client)
            with pytest.raises(McpError, match="Request cancelled"):
                await order
            cancelled.set()

    asyncio.run(user_presses_stop())
    assert len(terminal.sent) == 1 and "error_code: cancelled_by_client" in caplog.text

    fill(terminal)
    again = text_of(call("trade_place", **ORDER, idempotency_key="requoted"))
    assert "order_sent: true" in again and "duplicate" not in again  # The key is free.


@pytest.mark.parametrize("target, requests, left", [
    ("positions", 1, "positions_left[2]: 70002,70003"), ("pending", 1, "pending_orders_left[1]: 71002"), ("all_exposure", 5, None),
])
def test_the_stop_button_ends_a_close_of_several(terminal, caplog, target, requests, left):
    """All of them were closed after 'Request cancelled'. With all_exposure that is right: the orders that are cancelled
    already may have protected the positions."""
    terminal.positions.append(terminal.positions[1]._replace(ticket=70_003, identifier=70_003))
    sent, cancelled = threading.Event(), threading.Event()

    def reply(request):
        sent.set()
        assert cancelled.wait(10.0)
        for name in ("positions", "orders"):
            ticket = request.get("position", request.get("order"))
            setattr(terminal, name, [row for row in getattr(terminal, name) if row.ticket != ticket])
        return Result(10009, 0, 90_001, request.get("volume", 0.0), 1.0, 0.0, 0.0, "done", 1, 0, request)

    terminal.reply = reply

    async def user_presses_stop():
        async with session() as client:
            arguments = {"target": target, "close_all": True, "confirm_close_all": True, "dry_run": False}
            close = asyncio.create_task(client.call_tool("trade_close", arguments))
            assert await asyncio.to_thread(sent.wait, 10.0)
            await cancel_last_request(client)
            with pytest.raises(McpError, match="Request cancelled"):
                await close
            cancelled.set()

    asyncio.run(user_presses_stop())

    assert len(terminal.sent) == requests
    assert "does not know the outcome: success: " + ("false" if left else "true") in caplog.text
    if left:
        assert left in caplog.text and "The client cancelled the call before" in caplog.text


@pytest.mark.parametrize("arguments", [{"max_wait_seconds": 60}, {"timeframe": "D1"}])
def test_a_wait_ends_when_its_client_cancels_it(arguments):
    """It held a thread until its end, and the server could not stop before."""
    async def user_presses_stop():
        async with session() as client:
            wait = asyncio.create_task(client.call_tool("wait_event", arguments))
            await asyncio.sleep(0.2)
            await cancel_last_request(client)
            with pytest.raises(McpError, match="Request cancelled"):
                await wait

    started = time.monotonic()
    asyncio.run(user_presses_stop())
    assert time.monotonic() - started < 10.0


def test_a_cancellation_that_crosses_the_answer_does_not_end_the_server():
    """The library failed, and over stdio the whole program ended, trade_close included."""
    async def cancel_at_the_last_moment():
        async with session() as client:
            for turn in range(30):
                answer = asyncio.create_task(client.call_tool("tools_list", {"limit": 1}))
                await asyncio.sleep(turn * 0.0001)
                await cancel_last_request(client)
                assert (await asyncio.wait({answer}, timeout=5.0))[0], "The client got no answer at all."
                answer.exception()  # Either the result or "Request cancelled" came first.
            return await client.call_tool("trade_get_open", {})

    assert "success: true" in text_of(asyncio.run(asyncio.wait_for(cancel_at_the_last_moment(), 60)))


def test_a_pause_ends_as_soon_as_the_client_cancels():
    def wait():
        given_up = request_context.begin_client_call()
        request_context.pause(0.0)
        given_up.cancelled.set()
        request_context.pause(60.0)

    with pytest.raises(request_context.CallAbandoned):
        contextvars.copy_context().run(wait)
