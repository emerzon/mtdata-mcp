"""Up to Python 3.14.10, a server on Windows could stop listening after a client had dropped its connection."""

import asyncio
import logging
import socket
import struct
import threading
import time
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient

from mtdata.bootstrap import runtime
from mtdata.core.web_api_runtime import create_web_api_app


async def _app(scope, _receive, send):
    if scope["path"] == "/busy":
        time.sleep(0.2)  # Nobody accepts connections meanwhile.
    await send({"type": "http.response.start", "status": 204, "headers": [(b"connection", b"close")]})
    await send({"type": "http.response.body"})


def _ask(address, path: str) -> bytes:
    with socket.create_connection(address, timeout=5) as client:
        client.sendall(f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
        return client.recv(100)


def _drop_a_connection(address) -> None:
    with socket.create_connection(address, timeout=5) as client:
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))


def test_a_server_goes_on_listening_after_dropped_connections():
    listener = socket.create_server(("127.0.0.1", 0))
    address = listener.getsockname()
    config = uvicorn.Config(_app, lifespan="off", log_level="critical", loop=runtime.server_loop())
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
    thread.start()
    try:
        for _ in range(3):
            busy = threading.Thread(target=_ask, args=(address, "/busy"))
            busy.start()
            time.sleep(0.05)
            for _ in range(3):
                _drop_a_connection(address)
            busy.join()
            assert _ask(address, "/").startswith(b"HTTP/1.1 204")
    finally:
        server.should_exit = True
        thread.join(5)
        listener.close()


@pytest.mark.parametrize("version, update", [
    ((3, 14, 3), "3.14.11"), ((3, 14, 10), "3.14.11"), ((3, 14, 11), None),
    ((3, 15, 0), "3.15.3"), ((3, 15, 2), "3.15.3"), ((3, 15, 3), None),
])
def test_only_python_versions_with_the_fault_get_another_loop(monkeypatch, version, update):
    monkeypatch.setattr(runtime, "sys", SimpleNamespace(platform="win32", version_info=(*version, "final", 0)))
    warning = runtime.server_loop_warning(object())

    assert runtime.server_loop() == ("asyncio:SelectorEventLoop" if update else "auto")
    assert f"update Python to {update}." in warning if update else warning is None


@pytest.mark.parametrize("update", ["3.14.11", None])
def test_the_web_api_warns_if_it_was_started_with_the_wrong_loop(monkeypatch, caplog, update):
    monkeypatch.setattr(runtime, "_python_that_keeps_listening", lambda: update)
    monkeypatch.setattr(runtime, "asyncio", SimpleNamespace(SelectorEventLoop=type("AnotherLoop", (), {})))
    with caplog.at_level(logging.WARNING), TestClient(create_web_api_app()):
        pass

    assert ("--loop asyncio:SelectorEventLoop" in caplog.text) is (update is not None)


def test_no_warning_with_the_right_loop(monkeypatch):
    monkeypatch.setattr(runtime, "_python_that_keeps_listening", lambda: "3.14.11")
    loop = asyncio.SelectorEventLoop()
    try:
        assert runtime.server_loop_warning(loop) is None
    finally:
        loop.close()
