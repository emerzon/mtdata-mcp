"""A repeated key must never trade twice, whatever went wrong the first time, and must not hide an order either."""

import sqlite3
from functools import lru_cache

import pytest

from mtdata.core.trading.idempotency import SQLiteIdempotencyStore
from mtdata.core.trading.requests import TradeModifyRequest
from mtdata.core.trading.use_cases import keys
from tests.core._terminal import text_answer
from tests.trading._broker import BUY, close, codes, modify, place, preview

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
ORDER = {**LEVELS, "idempotency_key": "k"}


@pytest.fixture(params=["place", "modify", "close"])
def trade(request, broker):
    """The three live tools, each with a key: a new order, another stop, and a partial close."""
    held = broker.open(BUY, 0.5, sl=1.09, tp=1.12)
    return {
        "place": lambda **more: place(**ORDER, **more),
        "modify": lambda **more: modify(held, stop_loss=1.095, idempotency_key="k", **more),
        "close": lambda **more: close(ticket=held, volume=0.2, idempotency_key="k", **more),
    }[request.param]


def test_a_repeated_key_repeats_the_answer_and_not_the_trade(broker, trade):
    first = trade()
    book = broker.book
    again = trade()
    assert first["success"] is True and len(broker.sent) == 1 and broker.book == book
    assert (again["success"], again["duplicate"], again["sent_by_this_call"]) == (True, True, False)
    assert again["original_outcome"] == {key: first[key] for key in again["original_outcome"]}
    assert again["message"].startswith("Not sent again. The first request (2026-12-22")


def test_the_repeated_answer_says_what_the_first_order_did(broker):
    """It said order_sent=true with a warning about guardrails, and neither ticket nor price."""
    first = place(**ORDER)
    again = place(**ORDER)
    assert "filled 0.1 lots at 1.1001 (ticket 1001)" in again["message"]
    for field in ("order_sent", "execution_status", "filled_volume", "price", "order", "deal", "position_ticket"):
        assert again[field] == first[field], field
    text = text_answer("trade_place", symbol="EURUSD", volume=0.1, order_type="BUY", dry_run=False, **ORDER)
    assert "sent_by_this_call: false" in text and text.count("execution_status: complete") == 1
    assert "guardrails_not_configured" in codes(first) and "warnings" not in again


def test_the_repeated_answer_says_what_the_first_close_did(broker):
    held = broker.open(BUY, 0.5)
    for _ in range(2):
        answer = close(ticket=held, volume=0.2, idempotency_key="k")
    assert "closed 0.2 lots at 1.1 (ticket 1001)" in answer["message"] and answer["position_volume_left"] == 0.3


def test_a_store_of_its_own_is_used_even_while_it_is_empty(tmp_path):
    """An empty store counts as false, so the requests went to the shared one."""
    own, request = SQLiteIdempotencyStore(tmp_path / "own.sqlite3"), TradeModifyRequest(ticket=1, dry_run=False, idempotency_key="k")
    for _ in range(2):
        answer = keys.run_once_per_key(request, lambda: {"success": True}, operation="trade_modify", store=own)
    assert answer["duplicate"] is True and len(own) == 1 and keys.shared_store().check("k") is None


def test_a_repeated_request_with_an_unknown_outcome_keeps_the_warning(broker):
    """The repeat said order_sent=false without any error, so an agent sent the order again with a new key."""
    broker.replies = [broker.TRADE_RETCODE_TIMEOUT]
    first, again = place(**ORDER), place(**ORDER)
    for answer in (first, again):
        assert (answer["success"], answer["error_code"], answer["order_sent"]) == (False, "order_send_ambiguous", True)
    assert "no known outcome" in again["message"] and len(broker.sent) == 1


def test_ctrl_c_after_the_send_keeps_the_key(broker, trade):
    def interrupted(_request):
        raise KeyboardInterrupt

    broker.on_send = interrupted
    with pytest.raises(KeyboardInterrupt) as stopped:
        trade()
    assert "may have been carried out" in stopped.value.__notes__[0]
    book, broker.on_send = broker.book, None
    again = trade()
    assert (again["success"], again["error_code"]) == (False, "idempotency_request_in_progress")
    assert broker.book == book and len(broker.sent) == 1


def test_an_error_after_the_send_keeps_the_key_and_says_that_the_order_may_live(broker, monkeypatch):
    def fails(*_args, **_kwargs):
        raise RuntimeError("boom")

    with monkeypatch.context() as broken:
        broken.setattr("mtdata.core.trading.validation._market_fill_observation", fails)
        first = place(**ORDER)
    assert (first["error_code"], first["ambiguous"], first["order_sent"]) == ("order_send_ambiguous", True, True)
    assert "boom" in first["error"] and "trade_get_open" in first["remediation"]
    assert place(**ORDER)["duplicate"] is True and len(broker.book) == 1


def test_a_store_that_cannot_be_written_hides_no_trade(broker, trade, monkeypatch):
    """The user read only 'database or disk is full', and the retry traded again."""
    def full(*_args, **_kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as broken:
        broken.setattr(keys.shared_store(), "record", full)
        first = trade()
    assert first["success"] is True
    assert "idempotency_key_not_stored" in [warning["code"] for warning in first["warnings"] if isinstance(warning, dict)]
    assert trade()["error_code"] == "idempotency_request_in_progress" and len(broker.sent) == 1


def test_a_clear_refusal_frees_the_key(broker, trade):
    """'Market closed' was stored for 24 hours, so the stop was never set and the order never sent."""
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED]
    assert trade()["success"] is False
    second = trade()
    assert second["success"] is True and second.get("duplicate") is None and len(broker.sent) == 2


@pytest.mark.parametrize("error", [(-2, "Invalid params"), (-8, "AutoTrading disabled"), (-10001, "IPC send failed"),
                                   (-10003, "IPC initialize failed"), (-10004, "No IPC connection")])
def test_a_request_that_never_left_the_computer_is_no_open_question(broker, error):
    broker.replies = [broker.refuse(error)]
    first = place(**ORDER)
    assert first["order_sent"] is False and "ambiguous" not in first and error[1] in str(first)
    assert place(**ORDER)["success"] is True and len(broker.book) == 1


@pytest.mark.parametrize("error", [(-10002, "IPC recv failed"), (-10005, "IPC timeout")])
def test_a_lost_reply_stays_an_open_question(broker, error):
    broker.replies = [broker.refuse(error)]
    assert place(**ORDER)["error_code"] == "order_send_ambiguous"
    assert place(**ORDER)["duplicate"] is True and len(broker.sent) == 1


def test_an_old_error_of_the_package_does_not_free_a_key(broker, monkeypatch):
    """The last error stays until another call succeeds. It says nothing about an order that came later."""
    monkeypatch.setattr(broker, "terminal_info", lambda: type(broker).terminal_info(broker))
    monkeypatch.setattr(broker, "last_error", lambda: (-10001, "IPC send failed"))
    broker.replies = [lambda _request: None]
    assert place(**ORDER)["error_code"] == "order_send_ambiguous"


@pytest.mark.parametrize("first_reply", ["timeout", "queued", "partial"])
def test_a_bulk_close_that_did_not_finish_keeps_the_key(broker, first_reply):
    for volume in (0.1, 0.2):
        broker.open(BUY, volume, magic=3)
    broker.replies = [{
        "timeout": broker.TRADE_RETCODE_TIMEOUT,
        "queued": broker.TRADE_RETCODE_PLACED,
        "partial": lambda request: broker.execute(request, volume=0.05, retcode=broker.TRADE_RETCODE_DONE_PARTIAL),
    }[first_reply], broker.TRADE_RETCODE_MARKET_CLOSED]
    everything = {"magic": 3, "target": "all_exposure", "confirm_close_all": True, "idempotency_key": "bulk"}
    first = close(**everything)
    assert first["success"] is False and first["order_sent"] is True and len(broker.sent) == 2
    assert close(**everything)["duplicate"] is True and len(broker.sent) == 2


def test_nothing_sent_frees_the_key(broker, monkeypatch):
    def fails(**_order):
        raise RuntimeError("boom")

    with monkeypatch.context() as broken:
        broken.setattr("mtdata.core.trading._place_market_order", fails)
        assert "boom" in place(**ORDER)["error"]
    broker.connected = False
    assert place(**ORDER)["error_code"] == "mt5_broker_connection_error"
    broker.connected = True
    assert place(**ORDER)["success"] is True and len(broker.sent) == 1


def test_a_key_belongs_to_one_account(broker):
    """After a rehearsal on a demo account, the real one reported success without sending anything."""
    place(**ORDER)
    broker.login, broker.server, broker.demo = 2, "Made-Up-Real", False
    second = place(**ORDER)
    assert second.get("duplicate") is None and len(broker.sent) == 2
    assert place(**ORDER)["duplicate"] is True


def test_a_keyed_order_needs_to_know_its_account(broker, monkeypatch):
    monkeypatch.setattr(broker, "account_info", lambda: None)
    answer = place(**ORDER)
    assert (answer["error_code"], broker.sent) == ("account_snapshot_unavailable", [])


def test_a_key_of_an_earlier_version_still_counts(broker):
    keys.shared_store().record("k", {"success": True, "order": 7}, request_signature=None)
    assert place(**ORDER)["duplicate"] is True and not broker.sent


def test_the_same_order_may_be_asked_for_in_other_words(broker):
    place(**ORDER)
    for same in ({"detail": "full"}, {"magic": 234000}):
        assert place(**ORDER, **same)["duplicate"] is True


def test_another_order_with_the_same_key_says_what_differs_and_what_became_of_the_first(broker):
    """The advice was only to use a new key, which led to a second order."""
    place(**ORDER)
    other = place(**ORDER, volume=0.2)
    assert other["error_code"] == "idempotency_key_conflict"
    assert "volume was 0.1 and is now 0.2" in other["error"] and "filled 0.1 lots" in other["error"]
    assert "in addition" in other["remediation"] and len(broker.sent) == 1


def test_a_request_with_the_key_of_one_that_is_running_is_refused(broker):
    answers = []

    def meanwhile(_request):
        broker.on_send = None
        answers.append(place(**ORDER))

    broker.on_send = meanwhile
    assert place(**ORDER)["success"] is True
    assert answers[0]["error_code"] == "idempotency_request_in_progress" and len(broker.sent) == 1


def test_a_preview_leaves_the_key_alone(broker):
    assert preview(**ORDER)["idempotency_applies"] == "live_only"
    assert place(**ORDER)["success"] is True and len(broker.sent) == 1


@pytest.fixture
def path(monkeypatch, tmp_path):
    """The settings name this file as the store, and the first request is still to come."""
    path = tmp_path / "keys.sqlite3"
    monkeypatch.setenv("MTDATA_TRADE_IDEMPOTENCY_DB", str(path))
    monkeypatch.setattr(keys, "shared_store", lru_cache(keys.shared_store.__wrapped__))
    return path


def test_a_store_that_is_named_after_the_tools_were_loaded_is_used(broker, path):
    """The Web API reads the settings file last. Its keys went to another store than those of MCP and the CLI."""
    place(**ORDER)
    assert len(SQLiteIdempotencyStore(path)) == 1 and place(**ORDER)["duplicate"] is True


def test_a_store_that_somebody_removes_is_made_again(broker, path, tmp_path):
    """The answer said 'no such table', and to remove the file, until the server was started again."""
    place(**ORDER)
    for file in tmp_path.iterdir():
        file.unlink()
    other = {**LEVELS, "idempotency_key": "other"}
    assert place(**other)["success"] is True and place(**other)["duplicate"] is True


@pytest.mark.parametrize("damage", ["no database", "folder"])
def test_a_damaged_store_stops_only_live_orders_with_a_key(broker, path, damage):
    """The file was opened while the tools were loaded, so that not even a price could be read."""
    path.write_text("no database at all, but long enough to be one" * 20) if damage == "no database" else path.mkdir()
    assert preview(**ORDER)["success"] is True
    refused = place(**ORDER)
    assert refused["error_code"] == "idempotency_store_unavailable" and str(path) in refused["store"]
    assert not broker.sent
    assert place(**LEVELS)["success"] is True
