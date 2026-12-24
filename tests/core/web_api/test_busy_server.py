"""Calls that wait must not stop the rest of the API."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
from anyio import to_thread

from mtdata.core import web_api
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
