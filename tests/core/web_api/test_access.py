"""Who may call the API."""

import asyncio

import httpx
import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api, web_api_tools
from mtdata.core.web_api_runtime import run_webapi
from mtdata.forecast.requests import ForecastGenerateRequest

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


@pytest.mark.parametrize("page", [{"referer": "https://attacker.example/page"}, {}])
def test_an_image_on_another_website_makes_the_api_do_nothing(broker, client, page):
    """Browsers send no origin for it. The site could not read the answer, but keep the terminal and all threads busy."""
    response = client.get("/api/v1/history?symbol=BTCUSD", headers={
        "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image", **page,
    })
    assert (response.status_code, response.json()["error_code"]) == (403, "web_api_foreign_site")
    assert page.get("referer", "another website") in response.json()["error"]


@pytest.mark.parametrize("headers", [
    {}, {"host": "localhost:8000"}, {"host": "[::1]:8000"}, {"host": "127.0.0.2"}, {"origin": "http://localhost:5174"},
    {"origin": "http://127.0.0.1:8000"}, {"sec-fetch-site": "same-origin"}, {"sec-fetch-site": "none"},
    {"sec-fetch-site": "cross-site", "origin": "http://localhost:5174"},
    {"sec-fetch-site": "cross-site", "referer": "http://localhost:5174/"},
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


def test_a_wrong_token_with_an_umlaut_is_just_wrong(broker, client, configure):
    """It gave an internal error, with a traceback in the log for each attempt."""
    configure(auth_token="secret")
    for headers in ({"authorization": b"Bearer g\xfcltig"}, {"x-api-key": "gültig".encode()}):
        assert _account(client, **headers).status_code == 401


@pytest.mark.parametrize("caller, path, headers", [
    ("203.0.113.9", "/tools/trade_place/invoke", {}),
    ("127.0.0.1", "/forecast/price", {"origin": "https://attacker.example", "content-type": "text/plain"}),
])
def test_strangers_cannot_fill_the_memory(configure, caller, path, headers):
    """The whole body was read and parsed before anybody asked who had sent it: 200 MB took 400 MB of memory."""
    configure()
    read = []

    async def body():
        for _ in range(50):
            read.append(1)
            yield b" " * 2**20

    async def send():
        transport = httpx.ASGITransport(app=web_api.app, client=(caller, 50_000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as http:
            return await http.post(f"/api/v1{path}", content=body(), headers=headers)

    response = asyncio.run(send())
    assert (response.status_code, response.json()["error_code"]) == (413, "request_too_large")
    assert response.json()["error"] == "The request is longer than 4 MB." and len(read) == 5


def test_a_request_that_says_that_it_is_too_long_is_not_read(client):
    response = client.post("/api/v1/forecast/price", content=b" " * (4 * 2**20 + 1))
    assert (response.status_code, response.json()["success"]) == (413, False)
    assert client.post("/api/v1/forecast/price", content=b" " * 4 * 2**20).status_code == 422


@pytest.mark.parametrize("path", ["/forecast/price", "/tools/forecast_generate/invoke"])
@pytest.mark.parametrize("name, stores, leaves_alone", [
    ("async_mode", [True, "yes", 1], False), ("model_cache", ["reuse"], "use_existing"),
])
def test_a_forecast_that_stores_a_model_needs_the_token(client, configure, monkeypatch, path, name, stores, leaves_alone):
    """forecast_train was refused without a token, but both forecast routes stored the same models."""
    started = []

    def forecast(request: ForecastGenerateRequest):
        started.append(getattr(request, name))
        return {"success": True, "status": "pending", "task_id": "t1"}

    monkeypatch.setattr(web_api, "_forecast_generate_tool", forecast)
    monkeypatch.setattr(web_api_tools, "get_tool_functions", lambda: {"forecast_generate": forecast})

    def ask(value, **headers):
        body = {"symbol": "BTCUSD", "method": "mlf_rf", name: value}
        return client.post(f"/api/v1{path}", json={"arguments": body} if "tools" in path else body, headers=headers)

    refused = ask(stores[0])
    assert (refused.status_code, refused.json()["error_code"]) == (503, "web_api_mutation_auth_not_configured")
    configure(auth_token="secret")
    for wanted in stores:
        refused = ask(wanted, **{"X-API-Key": "secret"})
        assert (refused.status_code, refused.json()["error_code"]) == (401, "web_api_mutation_auth_required")
    assert started == []
    assert ask(stores[0], Authorization="Bearer secret").status_code in (200, 202)
    # Other forecasts stay free for all who may read.
    assert ask(leaves_alone, **{"X-API-Key": "secret"}).status_code == 200
    assert started == [stores[0], leaves_alone]


@pytest.mark.parametrize("token", ["abc", "replace-with-a-long-random-secret", "x" * 24])
def test_a_request_through_a_proxy_needs_a_token_that_is_hard_to_guess(broker, client, configure, token):
    """The example of the guide was enough for a live order from anywhere, without a warning."""
    configure(auth_token=token)
    right = {"authorization": f"Bearer {token}"}
    assert _account(client, **right).status_code == 200
    answer = _account(client, **right, **{"x-forwarded-for": "203.0.113.9"})
    if len(token) == 24:
        assert answer.status_code == 200
    else:
        assert answer.status_code == 401 and "secret of at least 24 characters" in answer.json()["error"]
    stranger = _account(client, authorization="Bearer wrong", **{"x-forwarded-for": "203.0.113.9"})
    assert (stranger.status_code, stranger.json()["error"]) == (401, "Missing or invalid API token.")


@pytest.mark.parametrize("token, words", [(None, "read what the API shows"), ("abc", "live orders"), ("x" * 24, None)])
def test_the_log_says_that_the_token_is_no_protection(monkeypatch, caplog, token, words):
    monkeypatch.setattr("uvicorn.run", lambda *_app, **_options: None)
    run_webapi(web_api.app, WebApiRuntimeSettings(auth_token=token))
    assert words in caplog.text if words else "WEBAPI_AUTH_TOKEN" not in caplog.text


def test_a_proxy_on_this_computer_does_not_make_its_users_local(broker, client):
    for header in ("x-forwarded-for", "forwarded", "x-real-ip"):
        response = client.get("/api/v1/timeframes", headers={header: "203.0.113.9"})
        assert (response.status_code, response.json()["error_code"]) == (403, "web_api_remote_forbidden")
