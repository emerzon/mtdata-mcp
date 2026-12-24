"""The tokens of the Web API and the MCP server."""

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from mtdata.bootstrap.runtime import (
    _install_mcp_bearer_auth,
    load_mcp_runtime_settings,
    load_web_api_runtime_settings,
)


@pytest.mark.parametrize(("load", "name"), [
    (load_web_api_runtime_settings, "WEBAPI_AUTH_TOKEN"), (load_mcp_runtime_settings, "MCP_AUTH_TOKEN"),
])
def test_a_token_that_headers_cannot_carry_is_refused_at_the_start(monkeypatch, load, name):
    """All requests with the right token failed, and the error did not name the cause."""
    for host in ("WEBAPI_HOST", "FASTMCP_HOST"):
        monkeypatch.setenv(host, "127.0.0.1")
    monkeypatch.setenv(name, "g\u00fcltig")
    with pytest.raises(ValueError, match=f"{name}.*ASCII"):
        load()
    monkeypatch.setenv(name, " long-random_secret! ")
    assert load().auth_token == "long-random_secret!"


def test_a_server_that_reads_no_token_starts_with_any(monkeypatch):
    monkeypatch.setenv("MCP_AUTH_TOKEN", "g\u00fcltig")
    assert load_mcp_runtime_settings(transport_override="stdio").transport == "stdio"


def test_the_mcp_server_refuses_a_wrong_token_with_an_umlaut():
    """The comparison raised an error for it."""
    class Server:
        @staticmethod
        def sse_app():
            return Starlette(routes=[Route("/sse", lambda _request: PlainTextResponse("open"))])

    server = Server()
    _install_mcp_bearer_auth(server, "secret")
    client = TestClient(server.sse_app())
    for headers in ({"Authorization": b"Bearer g\xfcltig"}, {"X-API-Key": b"g\xfcltig"}):
        assert client.get("/sse", headers=headers).status_code == 401
    assert client.get("/sse", headers={"Authorization": "Bearer secret"}).text == "open"
