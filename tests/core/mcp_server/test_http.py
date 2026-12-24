"""The MCP server over HTTP: whom it lets in, and at which address."""

from __future__ import annotations

import asyncio
import logging

import pytest
from starlette.testclient import TestClient

from mtdata.bootstrap.runtime import load_mcp_runtime_settings, server_loop
from mtdata.core import _mcp_http, server
from mtdata.core._mcp_http import http_app
from mtdata.core._mcp_instance import mcp
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._http import call_over_http, http_session, running

_mt5_stub = Terminal()

TOKEN = "a-secret-of-more-than-24-characters"
HELLO = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
}


@pytest.mark.parametrize("token", [None, TOKEN])
@pytest.mark.parametrize("transport, prefix, path", [
    ("streamable-http", "", "/mcp"), ("streamable-http", "", "/"), ("streamable-http", "mt5/", "/mt5"),
    ("sse", "", "/sse"), ("sse", "mt5/", "/mt5/sse"),
])
def test_a_client_can_connect_and_call_tools(monkeypatch, transport, prefix, path, token):
    """SSE sent messages to an address that does not exist with a prefix, and through a redirect without one."""
    connect(monkeypatch, _mt5_stub)
    monkeypatch.setenv("FASTMCP_MOUNT_PATH", prefix)
    monkeypatch.setenv("MCP_AUTH_TOKEN", token or "")
    runtime = load_mcp_runtime_settings(transport)

    assert runtime.path == (path if path != "/" else "/mcp")
    assert call_over_http(runtime, path, "trade_get_open").isError is False


def _hello(client: TestClient, path: str = "/mcp", **headers: str):
    accept = {"accept": "application/json, text/event-stream"}
    return client.post(path, json=HELLO, headers={"host": "127.0.0.1:8000", **accept, **headers})


@pytest.mark.parametrize("transport, prefix, path", [
    ("streamable-http", "", "/mcp"), ("sse", "", "/message/"), ("sse", "mt5", "/mt5/message/"),
])
def test_only_the_probes_answer_without_the_token(monkeypatch, transport, prefix, path):
    """They stay at the root of the server, whatever the address of the protocol."""
    monkeypatch.setenv("FASTMCP_MOUNT_PATH", prefix)
    monkeypatch.setenv("MCP_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr(server, "mt5_connection_error", lambda **_: None)

    with TestClient(http_app(mcp, load_mcp_runtime_settings(transport))) as client:
        assert client.get("/live").status_code == client.get("/ready").status_code == 200
        for wrong in ({}, {"authorization": "Bearer wrong"}, {"x-api-key": "wrong"}, {"authorization": f"Basic {TOKEN}"}):
            answer = _hello(client, path, **wrong)
            assert answer.status_code == 401 and "MCP_AUTH_TOKEN" in answer.json()["message"]
        for right in ({"authorization": f"bearer {TOKEN}"}, {"x-api-key": TOKEN}):
            assert _hello(client, path, **right).status_code != 401


LAN = {"FASTMCP_HOST": "0.0.0.0", "FASTMCP_ALLOW_REMOTE": "1", "MCP_ALLOWED_HOSTS": "mt5.example.com:*"}
IPV6 = {"FASTMCP_HOST": "2001:db8::5", "FASTMCP_ALLOW_REMOTE": "1"}


@pytest.mark.parametrize("settings, host, origin", [
    ({}, "127.0.0.1:8000", None),
    ({}, "localhost", "http://localhost:5173"),
    ({"FASTMCP_HOST": "127.0.0.2"}, "127.0.0.2:8000", None),
    ({"FASTMCP_ALLOW_REMOTE": "1"}, "127.0.0.1:8000", None),
    # A proxy on this computer passes on the name that the client used, without a port if it is the usual one.
    ({"MCP_ALLOWED_HOSTS": "mt5.example.com:*"}, "mt5.example.com", None),
    ({"MCP_ALLOWED_HOSTS": "mt5.example.com:*"}, "mt5.example.com:8443", None),
    ({"MCP_ALLOWED_HOSTS": "mt5.example.com:*"}, "127.0.0.1:8000", None),
    (LAN, "mt5.example.com:8000", None),
    ({**LAN, "MCP_ALLOWED_ORIGINS": "https://app.example.com:*"}, "mt5.example.com", "https://app.example.com"),
    (IPV6, "[2001:db8::5]:8000", None),
])
def test_known_addresses_get_in(monkeypatch, settings, host, origin):
    """Settings for access from outside locked out every client, those on this computer included."""
    for name, value in {"MCP_AUTH_TOKEN": TOKEN, **settings}.items():
        monkeypatch.setenv(name, value)

    with TestClient(http_app(mcp, load_mcp_runtime_settings())) as client:
        answer = _hello(client, authorization=f"Bearer {TOKEN}", host=host, **({"origin": origin} if origin else {}))
    assert answer.status_code == 200


@pytest.mark.parametrize("settings", [{}, {"FASTMCP_ALLOW_REMOTE": "1"}, {**LAN, "MCP_AUTH_TOKEN": TOKEN}])
@pytest.mark.parametrize("headers, status, setting", [
    ({"host": "evil.example:8000"}, 421, "MCP_ALLOWED_HOSTS"),
    ({"origin": "http://evil.example"}, 403, "MCP_ALLOWED_ORIGINS"),
])
def test_other_addresses_are_refused_and_the_log_names_the_setting(monkeypatch, caplog, settings, headers, status, setting):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    with TestClient(http_app(mcp, load_mcp_runtime_settings())) as client:
        assert _hello(client, authorization=f"Bearer {TOKEN}", **headers).status_code == status
    assert f"{setting} lets it in" in caplog.text


def test_clients_that_vanish_are_forgotten(monkeypatch):
    """Their sessions stayed for as long as the server ran."""
    monkeypatch.setattr(_mcp_http, "_SESSION_IDLE_SECONDS", 0.2)

    async def vanish() -> tuple[int, int]:
        app = http_app(mcp, load_mcp_runtime_settings())
        async with running(app):
            async with http_session(app, "streamable-http", "/mcp", says_goodbye=False) as client:
                await client.send_ping()
                before = len(mcp.session_manager._server_instances)
            await asyncio.sleep(0.5)
            return before, len(mcp.session_manager._server_instances)

    assert asyncio.run(vanish()) == (1, 0)


@pytest.fixture
def started(monkeypatch):
    """Start the server, but do not open a port."""
    calls = []
    monkeypatch.setattr(server, "_warm_windows_joblib_cpu_cache", lambda: calls.append("joblib is prepared"))
    monkeypatch.setattr(server, "bootstrap_tools", lambda: calls.append("tools are loaded"))
    monkeypatch.setattr(server, "_offer_tools", lambda: calls.append("tools are chosen"))
    monkeypatch.setattr("uvicorn.run", lambda app, **options: calls.append(options))
    return calls


@pytest.mark.parametrize("host", ["0.0.0.0", "127.0.0.1"])
def test_the_log_names_an_address_that_works_on_this_computer(monkeypatch, started, capsys, host):
    for name, value in {**LAN, "MCP_AUTH_TOKEN": TOKEN, "FASTMCP_HOST": host}.items():
        monkeypatch.setenv(name, value)
    server.main_streamable_http()

    log = capsys.readouterr().err
    assert "Address for clients: http://127.0.0.1:8000/mcp\n" in log and "mt5.example.com" in log
    assert started[-1]["host"] == host
    assert started[-1]["loop"] == server_loop()


@pytest.mark.parametrize("start, path", [(server.main_streamable_http, "/mcp"), (server.main_sse, "/sse")])
def test_the_log_says_where_to_connect(monkeypatch, started, capsys, start, path):
    monkeypatch.setenv("FASTMCP_PORT", "8765")
    start()

    log = capsys.readouterr().err
    assert f"http://127.0.0.1:8765{path}\n" in log
    assert "MCP_AUTH_TOKEN is missing or easy to guess" in log
    assert started == [
        "joblib is prepared", "tools are loaded", "tools are chosen",
        {"host": "127.0.0.1", "port": 8765, "log_level": "info", "loop": server_loop()},
    ]


@pytest.mark.parametrize("level", ["debug", "WARNING"])
def test_the_log_level_counts_for_mtdata_itself(monkeypatch, started, capsys, level):
    """It counted for the requests only, and lines were broken after 80 characters."""
    monkeypatch.setenv("FASTMCP_LOG_LEVEL", level)
    server.main_sse()
    capsys.readouterr()
    for number in (logging.DEBUG, logging.WARNING):
        logging.getLogger("mtdata.core.demo").log(number, "%s request_id=%s", "x" * 100, number)

    lines = capsys.readouterr().err.splitlines()
    assert [line.rpartition("=")[2] for line in lines] == (["10", "30"] if level == "debug" else ["30"])
    assert started[-1]["log_level"] == level.lower()


def test_an_unknown_log_level_is_refused(monkeypatch):
    monkeypatch.setenv("FASTMCP_LOG_LEVEL", "loud")

    with pytest.raises(SystemExit, match="Invalid FASTMCP_LOG_LEVEL='LOUD'. Accepted values are: DEBUG, INFO"):
        server.main_stdio()


def test_a_port_in_use_is_explained(monkeypatch, started, capsys):
    """uvicorn ends the program with a message in the language of Windows."""
    monkeypatch.setattr("uvicorn.run", lambda app, **options: (_ for _ in ()).throw(SystemExit(3)))

    with pytest.raises(SystemExit):
        server.main_sse()
    assert "If port 8000 is in use, for example by mtdata-webapi, set FASTMCP_PORT" in capsys.readouterr().err
