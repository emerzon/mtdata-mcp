"""What the answer to a repeated key says: what became of the first request, and what is the case now. Nothing is sent."""

import json
from functools import lru_cache

import pytest

from mtdata.core.trading import idempotency
from mtdata.core.trading.idempotency import SQLiteIdempotencyStore
from mtdata.core.trading.use_cases import keys
from tests.trading._broker import BUY, LOST, Broker, close, modify, place

ORDER = {"stop_loss": 1.095, "take_profit": 1.11, "idempotency_key": "k"}
WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085, "idempotency_key": "k"}
STATES = {"execution_status", "order_status", "protection_status", "position_volume_left", "original_outcome"}


def repeated(broker, call, **request):
    """The short answer to a repeated request. Whatever it says, it has sent nothing, and says so."""
    sent, answer = len(broker.sent), call(**request, detail="compact")
    assert len(broker.sent) == sent and (answer["order_sent"], answer["dry_run"]) == (False, False), answer
    assert not STATES & answer.keys()
    return answer


def stored_rows(store):
    with store._connect() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM trade_idempotency")]


# --- the first request was carried out


@pytest.mark.parametrize("happens, now", [
    (lambda broker, ticket: None, "Position 1001 (BUY 0.1 EURUSD) is open now, with the stop loss 1.095."),
    (lambda broker, ticket: modify(ticket, clear_stop_loss=True), "Position 1001 (BUY 0.1 EURUSD) is open now, without a stop loss."),
    (lambda broker, ticket: close(ticket=ticket, volume=0.04), "Position 1001 (BUY 0.06 EURUSD) is open now, with the stop loss 1.095."),
    (lambda broker, ticket: close(ticket=ticket), "Position 1001 (long EURUSD) was closed at 2026-12-22T14:00:00Z"),
    (lambda broker, ticket: broker.hit_stop(ticket), "Position 1001 (long EURUSD) was closed at 2026-12-22T14:00:00Z"),
])
def test_the_answer_says_what_has_become_of_the_position(broker, happens, now):
    """'protected' and 'complete', for a position that was closed. An agent that started again believed that it had one."""
    ticket = place(**ORDER)["ticket"]
    happens(broker, ticket)
    answer = repeated(broker, place, **ORDER)
    assert (answer["success"], answer["duplicate"], answer["ticket"]) == (True, True, 1001)
    assert answer["message"].startswith(
        f"Not sent again. The first request (2026-12-22T14:00:00Z) filled 0.1 lots at 1.1001 (ticket 1001). {now}"
    )


@pytest.mark.parametrize("happens, now", [
    (lambda broker, ticket: None, "Pending order 1001 (BUY_LIMIT 0.1 EURUSD at 1.09) is still waiting."),
    (lambda broker, ticket: close(ticket=ticket, target="pending"), "Order 1001 (BUY_LIMIT EURUSD) was canceled at"),
    (lambda broker, ticket: broker.fill(ticket), "Position 1001 (BUY 0.1 EURUSD) is open now, with the stop loss 1.085."),
    (lambda broker, ticket: (broker.fill(ticket), broker.hit_stop(ticket)), "Position 1001 (long EURUSD) was closed at"),
])
def test_the_answer_says_what_has_become_of_a_waiting_order(broker, happens, now):
    """'order_status: working', for an order that had been cancelled."""
    ticket = place(**WAITING)["ticket"]
    happens(broker, ticket)
    answer = repeated(broker, place, **WAITING)
    assert (answer["success"], answer["ticket"]) == (True, 1001) and f"was carried out (ticket 1001). {now}" in answer["message"]


def test_the_answer_to_a_repeated_change_and_close_says_how_the_position_is_now(broker):
    ticket = broker.open(BUY, 0.5, sl=1.09)
    for call, request, words in (
        (modify, {"ticket": ticket, "stop_loss": 1.095}, "was carried out (ticket 1001). Position 1001 (BUY 0.5 EURUSD) is open"),
        (close, {"ticket": ticket, "volume": 0.2}, "closed 0.2 lots at 1.1 (ticket 1001). Position 1001 (BUY 0.3 EURUSD) is open"),
    ):
        request["idempotency_key"] = call.__name__
        assert call(**request)["success"] is True
        assert words in repeated(broker, call, **request)["message"]


def test_the_first_request_has_a_time_of_the_broker(monkeypatch):
    """With a PC clock that was slow, the order had been sent before anything that the history shows."""
    keys.shared_store().clear()  # The fixture does this for all others, but its broker has a right clock.
    broker = Broker(pc_error=-600.0).add().install(monkeypatch)
    first = place(**ORDER)
    broker.wait(30)
    since = repeated(broker, place, **ORDER)["message"].partition("(2026-12-22T")[2][:8]
    assert first["success"] is True and "14:00:00" <= since <= "14:00:02"


def test_the_whole_first_answer_is_there_in_full_detail(broker):
    first = place(**ORDER)
    answer = place(**ORDER, detail="full")
    assert answer["original_outcome"] == {name: first[name] for name in answer["original_outcome"]}
    assert "mark" not in answer["original_outcome"] and answer["original_correlation_id"] == first["correlation_id"]


# --- nobody knows what became of the first request


@pytest.mark.parametrize("comment", [None, "grid bot"])
@pytest.mark.parametrize("order", [ORDER, WAITING])
def test_an_order_that_is_carried_out_late_is_found_by_the_repeated_request(broker, order, comment):
    """The position was visible, and the answer was still that nobody knew the outcome."""
    broker.replies = [lambda request: broker.later(5.5, lambda: broker.execute(request))]
    first = place(**order, comment=comment)
    assert first["error_code"] == "order_send_ambiguous"
    assert (first["comment"], first["magic"], first["sent_at"]) == (broker.sent[0]["comment"], 234000, "2026-12-22T14:00:00Z")
    assert f"with the comment '{first['comment']}' and the magic number 234000" in first["remediation"]
    assert "repeat the request with the same idempotency_key" in first["remediation"]
    broker.wait(2)
    for _ in range(2):
        answer = repeated(broker, place, **order, comment=comment)
        assert (answer["success"], answer["duplicate"], answer["ticket"]) == (True, True, 1001), answer
        assert "error_code" not in answer and "does not find" not in answer["message"]
        assert "is open now, with the stop loss 1.095" in answer["message"] or "is still waiting" in answer["message"]


@pytest.mark.parametrize("pause, looks", [(0, 3.75), (3_600, 0)])
def test_an_order_that_was_never_carried_out_needs_a_new_key(broker, pause, looks):
    """The answer did not say that, nor how to tell the order from others."""
    broker.replies = [LOST]
    place(**ORDER)
    broker.wait(pause)
    start, answer = broker.now, repeated(broker, place, **ORDER)
    assert (answer["success"], answer["error_code"], answer["ambiguous"]) == (False, "order_send_ambiguous", True)
    assert "(2026-12-22T14:00:00Z) has no known outcome. mtdata does not find its order." in answer["error"]
    assert f"with the comment '{broker.sent[0]['comment']}' and the magic number 234000" in answer["remediation"]
    assert "a new idempotency_key" in answer["remediation"]
    assert broker.now - start == looks


def test_an_order_that_the_broker_has_not_filled_yet_is_not_denied(broker):
    """'mtdata does not find its order. Pending order 1001 is still waiting. A new try needs a new idempotency_key.'"""
    def accept(request):
        number = broker._next()
        broker.orders.append(broker._order(
            number, BUY, "EURUSD", 0.1, type_filling=1, magic=request["magic"], comment=request["comment"],
        ))
        return broker.reply(broker.TRADE_RETCODE_PLACED, request, order=number)

    broker.replies = [accept]
    assert place(**ORDER)["error_code"] == "order_queued"
    answer = repeated(broker, place, **ORDER)
    assert answer["error_code"] == "order_queued" and "Pending order 1001 (BUY 0.1 EURUSD" in answer["error"]
    assert "does not find" not in answer["error"] and "If the first request was not carried out" in answer["remediation"]


def test_an_earlier_order_with_the_same_comment_is_not_taken_for_the_lost_one(broker):
    order = {**ORDER, "comment": "grid bot"}
    place(**{**order, "idempotency_key": "first"})
    broker.wait(10)
    broker.replies = [LOST]
    place(**order)
    assert repeated(broker, place, **order)["error_code"] == "order_send_ambiguous"


def test_the_next_order_of_a_grid_is_not_taken_for_the_lost_one(broker):
    """It was named as the first one, with the price of the first one, although that had never been carried out."""
    grid = {"order_type": "BUY_LIMIT", "require_stop_loss": False, "comment": "grid bot"}
    broker.replies = [LOST]
    place(**grid, price=1.09, idempotency_key="1.09")
    ticket = place(**grid, price=1.08)["ticket"]
    for happens in (lambda: None, lambda: broker.fill(ticket)):
        happens()
        assert repeated(broker, place, **grid, price=1.09, idempotency_key="1.09")["error_code"] == "order_send_ambiguous"


def interrupt(broker):
    def interrupted(_request):
        raise KeyboardInterrupt

    broker.on_send = interrupted


def test_an_order_whose_program_was_killed_is_found_by_the_next_one(broker, monkeypatch, tmp_path):
    """'Still running, or interrupted', for hours, and without the time, while the position was open."""
    monkeypatch.setenv("MTDATA_TRADE_IDEMPOTENCY_DB", str(tmp_path / "keys.sqlite3"))
    monkeypatch.setattr(keys, "shared_store", lru_cache(keys.shared_store.__wrapped__))
    interrupt(broker)
    with pytest.raises(KeyboardInterrupt):
        place(**ORDER)
    broker.on_send = None
    broker.wait(3_600)
    keys.shared_store.cache_clear()  # Another program.
    answer = repeated(broker, place, **ORDER)
    assert (answer["success"], answer["ticket"]) == (True, 1001) and "got no clear answer, but it filled 0.1 lots" in answer["message"]
    (stored,) = stored_rows(SQLiteIdempotencyStore(tmp_path / "keys.sqlite3"))
    assert stored["status"] == "complete"


BARE = {"require_stop_loss": False, "comment": "grid bot", "idempotency_key": "k"}
SOLD = {**BARE, "order_type": "SELL"}


def test_a_close_of_a_part_is_not_taken_for_the_lost_order(broker):
    """It carries the comment of its position. The SELL order counted as filled then, with the ticket of the BUY position."""
    ticket = broker.open(BUY, 0.3, comment="grid bot")
    broker.replies = [LOST]
    place(**SOLD)
    close(ticket=ticket, volume=0.1)
    assert broker.sent[-1]["comment"] == "grid bot"
    assert repeated(broker, place, **SOLD)["error_code"] == "order_send_ambiguous"


def test_closes_of_parts_do_not_hide_the_order(broker):
    """There were two deals that fitted, so nobody knew which one it was."""
    bought = broker.open(BUY, 0.3, comment="grid bot")
    interrupt(broker)
    with pytest.raises(KeyboardInterrupt):
        place(**SOLD)
    broker.on_send, sold = None, broker.positions[-1].ticket
    close(ticket=bought, volume=0.1)
    close(ticket=sold)  # Its position is gone, too, so only the deals can tell.
    answer = repeated(broker, place, **SOLD)
    assert (answer["success"], answer["ticket"]) == (True, sold) and "filled 0.1 lots" in answer["message"]


@pytest.mark.parametrize("netting", [False, True])
def test_a_position_that_a_neighbour_has_just_opened_is_not_the_lost_order(broker, netting):
    """On a netting account, the lost order was looked for with the stop of the position that is open now: the neighbour's."""
    broker.netting, broker.replies = netting, [LOST]
    place(**BARE)
    broker.execute({**broker.sent[0], "sl": 1.08})
    assert repeated(broker, place, **BARE)["error_code"] == "order_send_ambiguous"


@pytest.mark.parametrize("stop_before, stop_later", [(None, 1.08), (1.095, None)])
def test_on_a_netting_account_a_lost_order_is_found_although_it_shows_no_stop_of_its_own(broker, stop_before, stop_later):
    """If it opens a position, that can get a stop later. If it adds to one, it takes over the stop that is there."""
    broker.netting = True
    if stop_before:
        broker.open(BUY, 0.2, sl=stop_before)
    interrupt(broker)
    with pytest.raises(KeyboardInterrupt):
        place(**BARE)
    broker.on_send = None
    if stop_later:
        assert modify(broker.positions[0].ticket, stop_loss=stop_later)["success"] is True
    answer = repeated(broker, place, **BARE)
    assert answer["success"] is True and f"with the stop loss {stop_before or stop_later}" in answer["message"]


def test_a_request_that_is_still_running_says_since_when(broker):
    answers = []
    broker.meanwhile(lambda: answers.append(place(**ORDER)))
    assert place(**ORDER)["success"] is True and len(broker.sent) == 1
    (answer,) = answers
    assert (answer["success"], answer["error_code"], answer["order_sent"], answer["dry_run"]) == (
        False, "idempotency_request_in_progress", False, False,
    )
    assert "started at 2026-12-22T14:00:00Z and has not ended" in answer["error"] and "duplicate" not in answer
    assert answer["comment"] == broker.sent[0]["comment"] and answer["comment"] in answer["remediation"]


@pytest.mark.parametrize("call, request_", [(modify, {"stop_loss": 1.095}), (close, {"volume": 0.2})])
def test_an_interrupted_change_or_close_shows_how_the_position_is_now(broker, call, request_):
    request = {"ticket": broker.open(BUY, 0.5, sl=1.09), "idempotency_key": "k", **request_}
    interrupt(broker)
    with pytest.raises(KeyboardInterrupt):
        call(**request)
    broker.on_send = None
    answer = repeated(broker, call, **request)
    assert answer["error_code"] == "idempotency_request_in_progress"
    now = "BUY 0.5 EURUSD) is open now, with the stop loss 1.095" if call is modify else "BUY 0.3 EURUSD) is open now"
    assert now in answer["error"]


# --- the first request has failed, or was another one


def test_a_bulk_close_that_did_not_reach_all_says_how_to_go_on(broker):
    """The same key never closes the rest, and nothing said so."""
    tickets = [broker.open(BUY, volume, magic=3) for volume in (0.1, 0.2, 0.3)]
    broker.refuses = lambda request: broker.TRADE_RETCODE_REJECT if request["position"] != tickets[0] else 0
    everything = {"magic": 3, "confirm_close_all": True, "idempotency_key": "bulk"}
    assert close(**everything)["positions_left"] == tickets[1:]
    broker.refuses = lambda _request: 0
    close(ticket=tickets[1])
    answer = repeated(broker, close, **everything)
    assert (answer["success"], answer["duplicate"], answer["positions_left"]) == (False, True, tickets[2:])
    assert answer["remediation"] == "Close what is left by its ticket, or repeat the request with a new idempotency_key."
    close(ticket=tickets[2])
    answer = repeated(broker, close, **everything)
    assert "positions_left" not in answer and "new idempotency_key" in answer["remediation"]


@pytest.mark.parametrize("call, request_, word", [(close, {}, "close"), (modify, {"stop_loss": 1.09}, "change")])
def test_the_key_of_an_order_is_not_for_its_close(broker, call, request_, word):
    """Twelve differences such as 'close_all was None and is now False', and advice for a second order. Nothing was closed."""
    ticket = place(**ORDER)["ticket"]
    answer = repeated(broker, call, ticket=ticket, idempotency_key="k", **request_)
    assert (answer["success"], answer["error_code"]) == (False, "idempotency_key_conflict")
    assert answer["error"] == (
        "This idempotency_key belongs to the trade_place request of 2026-12-22T14:00:00Z (ticket 1001). Nothing was sent."
    )
    assert answer["remediation"] == f"Give this {word} a key of its own."


def test_a_key_that_was_stored_without_its_tool_still_counts(broker):
    """Earlier versions did not store it. Their orders must not be sent again after an update."""
    first, store = place(**ORDER), keys.shared_store()
    signature = json.loads(stored_rows(store)[0]["request_signature"])
    assert signature.pop("operation") == "trade_place"
    store.clear()
    store.record("k", first, request_signature=json.dumps(signature))
    assert repeated(broker, place, **ORDER)["duplicate"] is True


def test_a_store_that_another_program_writes_to_is_not_to_be_removed(broker, monkeypatch):
    """The advice was to repair or remove the file, which has the keys that prevent double orders."""
    monkeypatch.setattr(idempotency, "_BUSY_SECONDS", 0.01)
    with keys.shared_store()._connect() as other:
        other.execute("BEGIN EXCLUSIVE")
        answer = repeated(broker, place, **ORDER)
    assert (answer["error_code"], answer["retryable"]) == ("idempotency_store_unavailable", True)
    assert "Another program is using the store" in answer["error"] and "Do not remove the file" in answer["remediation"]
    assert place(**ORDER)["success"] is True
