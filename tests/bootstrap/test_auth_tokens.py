"""The tokens of the Web API and the MCP server."""

import pytest
from starlette.testclient import TestClient

from mtdata.bootstrap.runtime import (
    load_mcp_runtime_settings,
    load_web_api_runtime_settings,
)
from mtdata.core._mcp_http import http_app
from mtdata.core._mcp_instance import mcp


@pytest.mark.parametrize(("load", "name"), [
    (load_web_api_runtime_settings, "WEBAPI_AUTH_TOKEN"), (load_mcp_runtime_settings, "MCP_AUTH_TOKEN"),
])
def test_a_token_that_headers_cannot_carry_is_refused_at_the_start(monkeypatch, load, name):
    """All requests with the right token failed, and the error did not name the cause."""
    monkeypatch.setenv(name, "g\u00fcltig")
    with pytest.raises(ValueError, match=f"{name}.*ASCII"):
        load()
    monkeypatch.setenv(name, " long-random_secret! ")
    assert load().auth_token == "long-random_secret!"


def test_a_server_that_reads_no_token_starts_with_any(monkeypatch):
    monkeypatch.setenv("MCP_AUTH_TOKEN", "g\u00fcltig")
    assert load_mcp_runtime_settings("stdio").transport == "stdio"


@pytest.mark.parametrize("token", ["", "change-me", "replace-with-another-long-random-secret", "x" * 23])
@pytest.mark.parametrize(("load", "server", "name"), [
    (load_web_api_runtime_settings, "WEBAPI", "WEBAPI_AUTH_TOKEN"),
    (load_mcp_runtime_settings, "FASTMCP", "MCP_AUTH_TOKEN"),
])
def test_other_computers_need_a_token_that_is_hard_to_guess(monkeypatch, load, server, name, token):
    """Whoever copied the settings from the documentation let everybody trade who had read it as well."""
    monkeypatch.setenv(name, token)
    assert (load().auth_token or "") == token
    monkeypatch.setenv(f"{server}_HOST", "192.0.2.10")
    monkeypatch.setenv(f"{server}_ALLOW_REMOTE", "1")
    with pytest.raises(ValueError, match=f"{name} must be a secret of at least 24 characters.*secrets.token_urlsafe"):
        load()
    monkeypatch.setenv(name, "x" * 24)
    assert load().auth_token == "x" * 24


def test_the_mcp_server_refuses_a_wrong_token_with_an_umlaut(monkeypatch):
    """The comparison raised an error for it."""
    monkeypatch.setenv("MCP_AUTH_TOKEN", "secret")
    with TestClient(http_app(mcp, load_mcp_runtime_settings())) as client:
        for headers in ({"Authorization": b"Bearer g\xfcltig"}, {"X-API-Key": b"g\xfcltig"}):
            assert client.get("/mcp", headers=headers).status_code == 401
        assert client.get("/mcp", headers={"Authorization": "Bearer secret"}).status_code != 401
