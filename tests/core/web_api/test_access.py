"""Who may call the API."""

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api

ACCOUNT = "/api/v1/tools/trade_account_info/invoke"


@pytest.fixture
def configure(monkeypatch):
    """Set a token or the addresses of the user's own pages."""
    return lambda **settings: monkeypatch.setattr(
        web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(**settings)
    )


def _account(client, **headers):
    return client.post(ACCOUNT, json={"arguments": {}}, headers={name.title(): value for name, value in headers.items()})


@pytest.mark.parametrize("headers", [
    {"host": "attacker.example:8000", "origin": "http://attacker.example:8000"},
    {"host": "attacker.example"},
    {"origin": "https://attacker.example"},
    {"origin": "null"},
    {"origin": "http://[broken"},
    {"host": ""},
])
def test_other_websites_read_nothing(broker, client, headers):
    """A page can point its own name at 127.0.0.1. The browser then let it read equity and positions."""
    response = _account(client, **headers)
    assert response.status_code == 403
    answer = response.json()
    assert answer["error_code"] == "web_api_foreign_site"
    assert "WEBAPI_AUTH_TOKEN" in answer["remediation"]


@pytest.mark.parametrize("headers", [
    {}, {"host": "localhost:8000"}, {"host": "[::1]:8000"}, {"host": "127.0.0.2"}, {"origin": "http://localhost:5174"},
    {"origin": "http://127.0.0.1:8000"},
])
def test_programs_and_pages_of_this_computer_need_no_token(broker, client, headers):
    """Vite takes the next free port, so pages of this computer count on every port."""
    response = _account(client, **headers)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["equity"] == 10_000.0


def test_own_pages_elsewhere_are_listed_in_cors_origins(broker, client, configure):
    configure(cors_origins=("https://charts.example",))
    assert _account(client, origin="https://charts.example").status_code == 200
    assert _account(client, origin="https://charts.example.attacker.example").status_code == 403


def test_a_token_replaces_the_check_of_the_address(broker, client, configure):
    configure(auth_token="secret")
    assert _account(client, host="trading-pc:8000").status_code == 401
    assert _account(client, host="trading-pc:8000", authorization="Bearer secret").status_code == 200


def test_a_proxy_on_this_computer_does_not_make_its_users_local(broker, client):
    for header in ("x-forwarded-for", "forwarded", "x-real-ip"):
        response = client.get("/api/v1/timeframes", headers={header: "203.0.113.9"})
        assert (response.status_code, response.json()["error_code"]) == (403, "web_api_remote_forbidden")
