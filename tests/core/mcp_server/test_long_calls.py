"""Calls that take long do not hold up others, and give a sign of life."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from mtdata.core import _mcp_tools
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._client import session, text_of

_mt5_stub = Terminal()


def test_waits_leave_the_threads_of_other_tools_alone(monkeypatch):
    """Clients that give up on a wait and repeat it filled all threads, and then trade_close had to wait as well."""
    connect(monkeypatch, _mt5_stub)

    async def ask_during_waits() -> str:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        async with session() as client:
            waits = [asyncio.create_task(client.call_tool("wait_event", {"max_wait_seconds": 60})) for _ in range(3)]
            await asyncio.sleep(0.2)
            answer = await asyncio.wait_for(client.call_tool("trade_get_open", {}), 10)
            for wait in waits:
                wait.cancel()
            return text_of(answer)

    assert "success: true" in asyncio.run(ask_during_waits())


def test_a_position_can_be_closed_while_analyses_occupy_all_threads(monkeypatch):
    """They run on after their client has given up. On a computer with two cores, six of them kept a close waiting until
    it was refused."""
    terminal, end = connect(monkeypatch, _mt5_stub), threading.Event()
    monkeypatch.setattr("mtdata.core.forecast.run_forecast_backtest", lambda _request: end.wait(30) and {"success": True})

    async def close_meanwhile() -> str:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        async with session() as client:
            analysis = asyncio.create_task(client.call_tool("forecast_backtest_run", {"symbol": "BTCUSD"}))
            await asyncio.sleep(0.2)
            try:
                answer = await asyncio.wait_for(client.call_tool("trade_close", {"ticket": 70_001, "dry_run": False}), 10)
            finally:
                end.set()
            await analysis
            return text_of(answer)

    assert "success: true" in asyncio.run(close_meanwhile())
    assert [request["position"] for request in terminal.sent] == [70_001]


def test_too_many_waits_are_refused(monkeypatch):
    monkeypatch.setattr(_mcp_tools, "_MOST_WAITS", 2)

    async def one_wait_too_many():
        async with session() as client:
            short = [asyncio.create_task(client.call_tool("wait_event", {"max_wait_seconds": 1})) for _ in range(2)]
            await asyncio.sleep(0.2)
            refused = await client.call_tool("wait_event", {"max_wait_seconds": 1, "json": True})
            await asyncio.gather(*short)
            return refused, await client.call_tool("wait_event", {"max_wait_seconds": 0})

    refused, later = asyncio.run(one_wait_too_many())
    answer = json.loads(text_of(refused))
    assert refused.isError and answer["error_code"] == "too_many_waits"
    assert answer["error"] == "The server is busy with 2 waits and takes no more of them."
    assert not later.isError


@pytest.mark.parametrize("wants_progress", [True, False])
def test_long_calls_report_that_they_still_run(monkeypatch, wants_progress):
    """Without a sign of life, many clients give up after a minute or some more."""
    monkeypatch.setattr(_mcp_tools, "_PROGRESS_SECONDS", 0.2)
    messages = []

    async def on_progress(seconds, total, message):
        messages.append(message)

    async def wait():
        async with session() as client:
            return await client.call_tool(
                "wait_event", {"max_wait_seconds": 1}, progress_callback=on_progress if wants_progress else None,
            )

    started = time.monotonic()
    assert not asyncio.run(wait()).isError
    assert time.monotonic() - started < 10
    if wants_progress:
        assert messages[0] == "wait_event has been running for 0 s" and len(messages) > 1
    else:
        assert messages == []
