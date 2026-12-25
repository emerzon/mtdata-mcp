from __future__ import annotations

import pytest

from .web_api._broker import local_client

_client = local_client()


@pytest.fixture(autouse=True)
def answers(monkeypatch):
    """What the composer returns for the next request, and the request that it got."""
    seen = {"answer": {"success": True, "symbol": "EURUSD", "decision": "No side is chosen.", "order_ready": False}}

    def compose(request):
        seen["request"] = request
        return seen["answer"]

    monkeypatch.setattr("mtdata.core.trading.ideas.run_trade_idea_compose", compose)
    return seen


@pytest.mark.parametrize("path", ["/api/v1/trade-ideas", "/api/trade-ideas"])
def test_an_idea_is_passed_on_as_the_tool_answers_it(answers, path) -> None:
    response = _client.post(path, json={"symbol": "eurusd", "risk_pct": 0.75, "stop_loss_pct": 0.4})

    assert (response.status_code, response.json()) == (200, answers["answer"])
    request = answers["request"]
    assert (request.symbol, request.direction, request.risk_pct, request.stop_loss_pct) == ("EURUSD", "auto", 0.75, 0.4)


@pytest.mark.parametrize("code, status", [
    ("symbol_not_found", 404), ("mt5_connection_error", 503), ("trade_idea_as_of_in_future", 400),
    ("trade_idea_invalid_as_of", 422),
])
def test_a_failure_gets_the_status_of_its_code(answers, code, status) -> None:
    answers["answer"] = {"success": False, "error": "It did not work.", "error_code": code}

    response = _client.post("/api/v1/trade-ideas", json={"symbol": "NOPE"})

    assert (response.status_code, response.json()["error_code"]) == (status, code)


@pytest.mark.parametrize("wrong", [{"dry_run": False}, {"risk_pct": 0}, {"template": "standard"}, {"stop_loss_pct": -1}])
def test_nobody_can_ask_for_a_live_order_or_a_senseless_plan(answers, wrong) -> None:
    response = _client.post("/api/trade-ideas", json={"symbol": "EURUSD", **wrong})

    assert response.status_code == 422
    assert "request" not in answers
