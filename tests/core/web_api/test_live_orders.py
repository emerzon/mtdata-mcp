"""What a client reads after a live order. An error status would make it send the order again."""

import json
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mtdata.bootstrap.runtime import WebApiRuntimeSettings
from mtdata.core import web_api, web_api_tools
from mtdata.core.trading.requests import TradePlaceRequest
from mtdata.utils.mt5 import MT5ConnectionError

DONE, REJECTED, TIMEOUT = 10009, 10006, 10012


@pytest.fixture
def trade(broker, client, mt5_module, monkeypatch):
    """Send a live order through the real tool. ``answers`` are what the broker says to each request."""
    monkeypatch.setattr(web_api, "_get_api_access_runtime_settings", lambda: WebApiRuntimeSettings(auth_token="secret"))
    # The search for the new position pauses for five seconds in all.
    clock = SimpleNamespace(**{**vars(time), "sleep": lambda _seconds: None})
    monkeypatch.setattr("mtdata.core.trading.orders._stdlib_time", clock)
    broker.sent = []

    def order_send(request):
        broker.sent.append(request)
        answer = broker.answers[min(len(broker.sent), len(broker.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(
            retcode=answer, deal=7, order=8, volume=request["volume"], price=request["price"], bid=0.0, ask=0.0,
            comment="", request_id=1,
        )

    mt5_module.order_send.side_effect = order_send

    def send(*answers, tool="trade_place", key=None, **more):
        broker.answers = answers
        arguments = {
            "symbol": "BTCUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1_000.0, "take_profit": 1_100.0,
            "dry_run": False, **more,
        }
        return client.post(
            f"/api/v1/tools/{tool}/invoke", content=json.dumps({"arguments": arguments, "confirm": True}),
            headers={
                "Authorization": "Bearer secret", "Content-Type": "application/json",
                **({"Idempotency-Key": key} if key else {}),
            },
        )

    return send


def test_an_executed_order_without_protection_is_no_bad_request(broker, trade):
    """The position was open and its stop missing. HTTP 400 invited the client to correct and repeat the order."""
    response = trade(DONE)
    assert broker.sent and response.status_code == 200, response.text
    answer = response.json()
    assert answer["success"] is False
    assert (answer["result"]["success"], answer["result"]["execution_status"]) == (False, "complete")
    assert answer["result"]["error_code"] == "protection_not_verified" and answer["result"]["warnings"]
    assert "stop_loss=1000.0 take_profit=1100.0 dry_run=false" in answer["result"]["remediation"]  # and no options such as --stop-loss


@pytest.mark.parametrize("lost", [TIMEOUT, ConnectionError("pipe closed")])
def test_a_lost_reply_is_no_error_status_either(broker, trade, lost):
    response = trade(lost)
    assert (response.status_code, len(broker.sent)) == (200, 1)
    answer = response.json()
    assert answer["success"] is False
    assert (answer["result"]["error_code"], answer["result"]["ambiguous"]) == ("order_send_ambiguous", True)


@pytest.mark.parametrize("fails_in", [
    "mtdata.core.trading.validation._market_fill_observation", "mtdata.core.web_api_tools.shape_public_tool_output",
])
def test_a_bug_after_the_send_says_that_the_order_may_be_live(broker, trade, monkeypatch, fails_in):
    """The tool answered order_sent=false for its own bug, and one in the route was a wrong parameter."""
    def fails(*_args, **_kwargs):
        raise TypeError("bug")

    monkeypatch.setattr(fails_in, fails)
    response = trade(DONE)
    assert broker.sent and response.status_code == 200, response.text
    result = response.json()["result"]
    assert (response.json()["success"], result["order_sent"], result["execution_status"]) == (False, True, "unverified")
    assert "may have been carried out" in result["error"] and "trade_get_open" in result["remediation"]


def test_the_end_of_an_order_needs_a_zone(broker, trade, monkeypatch):
    """It counted on the clock of the server's computer, which a client does not see."""
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.client_tz_name", None)
    order = {"order_type": "BUY_LIMIT", "price": 1_050.0}
    refused = trade(DONE, **order, expiration="2099-12-23 15:00")
    assert refused.status_code == 422 and not broker.sent
    assert "Write 2099-12-23T15:00Z for UTC" in refused.text
    assert trade(DONE, **order, expiration="2099-12-23T15:00Z").status_code == 200 and broker.sent


def test_half_an_emoji_in_the_comment_hides_no_executed_order(broker, trade):
    """Programs that cut comments to a length send such texts. The order was filled and the answer HTTP 422."""
    response = trade(DONE, comment="rocket \ud83d")
    assert broker.sent and response.status_code == 200, response.text
    assert response.json()["result"]["execution_status"] == "complete"


def test_a_refused_order_is_an_error_that_no_client_repeats_by_itself(broker, trade, monkeypatch):
    response = trade(REJECTED)
    assert (response.status_code, response.json()["retcode"]) == (400, REJECTED)

    def connection_lost(*_args, **_kwargs):
        raise MT5ConnectionError("terminal went away")

    monkeypatch.setattr(web_api_tools, "shape_public_tool_output", connection_lost)
    assert trade(REJECTED).status_code == 500


def test_nothing_was_sent_while_the_terminal_is_closed(broker, trade):
    broker.up = False
    response = trade(DONE)
    assert (response.status_code, broker.sent) == (503, [])


@pytest.mark.parametrize("tool, change", [("trade_close", {}), ("trade_modify", {"stop_loss": 1_000.0})])
def test_a_request_can_be_repeated_if_the_positions_were_not_readable(broker, trade, client, mt5_module, tool, change):
    """HTTP 400 says that repeating the request does not help. Then the position stays open."""
    mt5_module.positions_get.side_effect = lambda **_filters: None
    response = client.post(
        f"/api/v1/tools/{tool}/invoke", headers={"Authorization": "Bearer secret"},
        json={"arguments": {"ticket": 1, "dry_run": False, **change}, "confirm": True},
    )
    assert (response.status_code, response.json()["error_code"], broker.sent) == (503, "positions_snapshot_unavailable", [])


def test_the_header_keeps_a_repeated_order_from_being_sent_twice(broker, trade):
    """A client that lost the answer repeats the request. The header was ignored, and a second order followed."""
    key = uuid4().hex
    assert trade(DONE, key=key).status_code == 200
    sent = len(broker.sent)
    for repeated in (trade(DONE, key=key), trade(DONE, key="another", idempotency_key=key)):
        assert (repeated.status_code, repeated.json()["result"]["duplicate"]) == (200, True)
    changed = trade(DONE, key=key, volume=0.2)
    assert changed.status_code == 400 and "different trade request" in changed.json()["error"]
    assert len(broker.sent) == sent
    trade(DONE)
    assert len(broker.sent) > sent


def test_tools_without_a_key_ignore_the_header(broker, client):
    response = client.post(
        "/api/v1/tools/market_status/invoke", json={"arguments": {"symbol": "BTCUSD"}}, headers={"Idempotency-Key": "k"},
    )
    assert response.status_code == 200, response.text


def test_a_repeated_key_gets_the_first_answer_again(broker, trade):
    key = uuid4().hex
    first = trade(DONE, key=key).json()["result"]
    response = trade(DONE, key=key)
    assert response.status_code == 200
    assert response.json()["success"] is False
    again = response.json()["result"]
    assert (again["duplicate"], again["sent_by_this_call"], again["order_sent"]) == (True, False, False)
    assert first["error"] in again["error"] and "execution_status" not in again
    for field in ("error_code", "order"):
        assert again[field] == first[field], field
