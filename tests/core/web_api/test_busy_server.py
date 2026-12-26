"""Calls that wait must not stop the rest of the API."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import httpx
import pytest
from anyio import CapacityLimiter, to_thread

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api
from mtdata.shared import request_context
from mtdata.utils.mt5 import MT5Connection


def test_health_and_the_access_check_answer_while_all_threads_wait(client, monkeypatch):
    """With 40 waiting calls nothing answered any more, and a supervisor would have restarted a healthy server."""
    waits, finish = threading.Event(), threading.Event()

    def slow_tool(**_):
        waits.set()
        finish.wait(10)
        return {"success": True}

    monkeypatch.setattr(web_api, "_market_ticker_tool", slow_tool)

    async def ask() -> list:
        to_thread.current_default_thread_limiter().total_tokens = 1
        transport = httpx.ASGITransport(app=web_api.app, client=("127.0.0.1", 50_000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as http:
            slow = asyncio.create_task(http.get("/api/v1/tick", params={"symbol": "BTCUSD"}))
            await asyncio.to_thread(waits.wait, 10)
            try:
                async with asyncio.timeout(3):
                    answers = [await http.get(path) for path in ("/", "/health", "/api/v1/health")]
                    answers.append(await http.get("/api/v1/tick", headers={"Host": "attacker.example"}))
            finally:
                finish.set()
            return [answer.status_code for answer in (*answers, await slow)]

    assert asyncio.run(ask()) == [200, 200, 200, 403, 200]


@pytest.fixture
def trader(monkeypatch):
    """Calls tools with the token, on a server whose routes share a single thread."""
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(auth_token="secret"))

    async def invoke(http, tool, **arguments):
        answer = await http.post(
            f"/api/v1/tools/{tool}/invoke", json={"arguments": arguments, "confirm": True},
            headers={"Authorization": "Bearer secret"},
        )
        return answer.status_code, answer.json()

    def run(scenario):
        async def with_one_thread():
            to_thread.current_default_thread_limiter().total_tokens = 1
            transport = httpx.ASGITransport(app=web_api.app, client=("127.0.0.1", 50_000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000", timeout=None) as http:
                return await scenario(partial(invoke, http))

        return asyncio.run(with_one_thread())

    return run


def test_tools_for_positions_answer_while_analyses_occupy_all_threads(broker, trader, monkeypatch):
    """A close waited for whoever had asked for a long backtest before."""
    end = threading.Event()
    monkeypatch.setattr("mtdata.core.forecast.run_forecast_backtest", lambda _request: end.wait(10) and {"success": True})

    async def look_meanwhile(invoke):
        analysis = asyncio.create_task(invoke("forecast_backtest_run", symbol="BTCUSD"))
        await asyncio.sleep(0.2)
        try:
            return await asyncio.wait_for(invoke("trade_get_open"), 5)
        finally:
            end.set()
            await analysis

    status, answer = trader(look_meanwhile)
    assert (status, answer["success"]) == (200, True)


def test_the_wait_for_a_free_thread_makes_an_order_old(broker, trader, monkeypatch):
    monkeypatch.setattr(web_api, "_ACCOUNT_THREADS", CapacityLimiter(1))
    monkeypatch.setattr(request_context, "ORDER_WAIT_LIMIT_SECONDS", 0.5)
    invoke_tool, asked = web_api._invoke_tool_for_webapi, []

    def slow_at_first(name, **options):
        asked.append(name)
        if len(asked) == 1:
            time.sleep(1.0)
        return invoke_tool(name, **options)

    monkeypatch.setattr(web_api, "_invoke_tool_for_webapi", slow_at_first)

    async def order_meanwhile(invoke):
        look = asyncio.create_task(invoke("trade_get_open"))
        await asyncio.sleep(0.2)
        order = {"symbol": "BTCUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1_000.0, "take_profit": 1_100.0}
        answer = await invoke("trade_place", **order, dry_run=False)
        await look
        return answer

    status, answer = trader(order_meanwhile)
    assert (status, answer["error_code"], answer["order_sent"]) == (400, "cancelled_before_send", False)


class _CountingLock:
    """A lock that tells how many callers have come to it."""

    def __init__(self):
        self.lock, self.callers = threading.RLock(), threading.Semaphore(0)

    def __enter__(self):
        self.callers.release()
        return self.lock.__enter__()

    def __exit__(self, *failure):
        return self.lock.__exit__(*failure)


def test_callers_share_the_failed_attempt_that_they_waited_for(mt5_module):
    """Without a terminal, 45 requests to /ready tried to start it 45 times in a row, for up to 30 s each."""
    connection = MT5Connection()
    connection._lock = lock = _CountingLock()
    begins, ends = threading.Event(), threading.Event()

    def initialize(**_):
        begins.set()
        ends.wait(10)
        return False

    mt5_module.initialize.side_effect = initialize
    with ThreadPoolExecutor(5) as pool:
        first = pool.submit(connection._ensure_connection)
        assert begins.wait(10)
        lock.callers = threading.Semaphore(0)
        others = [pool.submit(connection._ensure_connection) for _ in range(4)]
        assert all(lock.callers.acquire(timeout=10) for _ in others)
        ends.set()
        assert [caller.result(10) for caller in (first, *others)] == [False] * 5
    assert mt5_module.initialize.call_count == 1

    # Whoever comes later tries again, so that nobody is refused once the terminal is back.
    mt5_module.initialize.side_effect = lambda **_: True
    assert connection._ensure_connection() is True
