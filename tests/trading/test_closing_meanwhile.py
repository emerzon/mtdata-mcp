"""Closes while the broker or another program changes the same position."""

import pytest

from mtdata.core.trading.use_cases.close import close_fill
from tests.trading._broker import BUY, Broker, close, codes, place

EVERYTHING = {"close_all": True, "confirm_close_all": True}


def others_close(broker, ticket, lots):
    """Another program closes a part of the position right before the next request for it."""
    def first(request):
        if request.get("position") == ticket:
            broker.before_send = None
            broker.execute({**request, "volume": lots})
    broker.before_send = first


# --- all of it


@pytest.mark.parametrize("scope", ["ticket", "positions", "all_exposure"])
def test_a_position_that_was_closed_in_the_meantime_is_no_failure(broker, scope):
    """'The position was gone already', with a price and a result of null. The next question was what had closed it."""
    ticket = broker.open(BUY, 0.1, sl=1.09)
    broker.open(BUY, 0.1)
    broker.replies = [lambda request: (broker.hit_stop(ticket), broker.execute(request))[1]]
    answer = close(ticket=ticket) if scope == "ticket" else close(target=scope, **EVERYTHING)
    row = next(row for row in answer.get("results", answer.get("closed_positions", [answer])) if row["ticket"] == ticket)
    assert (answer["success"], row["result"], row["closed_volume"]) == (True, "already_closed", 0)
    assert (row["closed_by"], row["price"], row["net_pnl"], row["closed_at"]) == ("stop_loss", 1.08999, -100.1, "2026-12-22T14:00:00Z")
    assert "profit" not in row
    if scope == "ticket":
        assert "was closed at 2026-12-22T14:00:00Z by its stop loss at 1.08999. That brought -100.10." in answer["message"]
        assert list(answer).index("message") < list(answer).index("result")
    else:
        assert answer["net_pnl"] == -100.1  # only that of the other position, which this call has closed


def test_a_history_that_is_behind_the_lists_says_nothing_wrong(broker):
    """The message was 'The newest deal of the position has not closed it', next to result=already_closed."""
    ticket = place(stop_loss=1.09)["position_ticket"]
    broker.replies = [lambda request: (broker.hit_stop(ticket), broker.deals.pop(), broker.execute(request))[2]]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["message"]) == (
        True, "already_closed", f"The position {ticket} was gone already.",
    )


def test_a_close_while_the_broker_carries_out_the_stop_waits_for_it(broker):
    """'Too close to the price, wait until it has moved', although the stop was closing the position at that moment."""
    ticket = broker.open(BUY, 0.1, sl=1.09)
    broker.hit_stop(ticket, takes=0.3)
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["position_volume_left"]) == (True, "already_closed", 0), answer


def test_a_stop_that_closes_the_last_part_is_told_apart_from_the_parts_before(monkeypatch):
    broker = Broker(equity=1e6).add(volume_max=5.0).install(monkeypatch)
    ticket = broker.open(BUY, 12.0, sl=1.09)
    broker.replies = [lambda request: (broker.execute(request), broker.hit_stop(ticket))[0]]
    answer = close(ticket=ticket)
    assert (answer["success"], answer["closed_volume"], answer["position_volume_left"]) == (True, 5.0, 0)
    assert answer["message"].startswith("Something else has closed the rest. Position") and "its stop loss" in answer["message"]
    assert answer["net_pnl"] == 0.0 and not broker.book  # that of the part that this call has closed


def test_a_position_that_is_gone_is_not_closed_a_second_time(broker):
    """After 'request locked', an earlier request for the same position may still have been carried out."""
    ticket = broker.open(BUY, 0.1)
    broker.replies = [lambda request: (broker.execute(request), broker.reply(broker.TRADE_RETCODE_LOCKED, request))[1]]
    answer = close(ticket=ticket)
    assert (answer["success"], len(broker.sent)) == (True, 1)


# --- a part of it


@pytest.mark.parametrize("scope", ["ticket", "positions", "all_exposure"])
def test_a_full_close_goes_on_with_what_another_program_leaves(broker, scope):
    """'The volume is not allowed. symbols_describe shows smallest volume and step', and 0.07 lots stayed open."""
    ticket = [broker.open(BUY, 0.12, 1.0999) for _ in range(3)][1]
    others_close(broker, ticket, 0.05)
    answer = close(ticket=ticket) if scope == "ticket" else close(target=scope, **EVERYTHING)
    assert answer["success"] is True and all(row.ticket != ticket for row in broker.positions), answer
    row = next(row for row in answer.get("results", answer.get("closed_positions", [answer])) if row["ticket"] == ticket)
    assert (row["result"], row["closed_volume"], row["position_volume_left"], row["net_pnl"]) == ("closed", 0.07, 0, 0.7)


@pytest.mark.parametrize("refusal", [
    "TOO_MANY_REQUESTS", "REQUOTE", "PRICE_CHANGED", "INVALID_FILL", "INVALID", "INVALID_VOLUME", "INVALID_CLOSE_VOLUME",
])
def test_no_try_closes_more_than_what_is_left_of_the_position(broker, refusal):
    """On a netting account, the volume of the first try would have opened a position in the other direction."""
    ticket = broker.open(BUY, 1.0)
    others_close(broker, ticket, 0.6)
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{refusal}")]
    answer = close(ticket=ticket)
    assert [request["volume"] for request in broker.sent] == [1.0, 0.4]
    assert (answer["success"], answer["result"], answer["closed_volume"]) == (True, "closed", 0.4)


def test_a_refusal_that_was_overcome_is_not_named(broker):
    ticket, broker.depth = broker.open(BUY, 10.0), 6.0
    others_close(broker, ticket, 1.0)
    answer = close(ticket=ticket)
    assert [request["volume"] for request in broker.sent] == [10.0, 9.0]
    assert answer["error"] == f"Only 6 of 9 lots of position {ticket} were closed."


@pytest.mark.parametrize("refusal", ["INVALID_VOLUME", "TOO_MANY_REQUESTS", "REQUOTE"])
def test_a_part_is_not_closed_if_the_position_has_become_smaller(broker, refusal):
    """Whoever wants to keep a part has to decide again."""
    ticket = broker.open(BUY, 0.12)
    others_close(broker, ticket, 0.05)
    broker.replies = [getattr(broker, f"TRADE_RETCODE_{refusal}")]
    answer = close(ticket=ticket, volume=0.1)
    assert (answer["success"], answer["result"], answer["error_code"], answer["position_volume_left"]) == (
        False, "not_closed", "position_changed", 0.07,
    )
    assert "has only 0.07 lots now, not 0.12" in answer["error"] and len(broker.sent) == 1


def test_a_part_whose_rest_is_closed_right_after_it_leaves_nothing_open(broker):
    ticket = broker.open(BUY, 0.3, sl=1.09)
    broker.on_send = lambda _request: broker.hit_stop(ticket)
    answer = close(ticket=ticket, volume=0.1)
    assert (answer["success"], answer["result"], answer["closed_volume"], answer["position_volume_left"]) == (
        True, "closed", 0.1, 0,
    )


def test_a_close_in_parts_follows_a_position_that_becomes_smaller(monkeypatch):
    broker = Broker(equity=1e6).add(volume_max=5.0).install(monkeypatch)
    ticket = broker.open(BUY, 19.0)

    def first(request):
        others_close(broker, ticket, 4.0)  # before the second order
        return broker.execute(request)

    broker.replies = [first, broker.TRADE_RETCODE_REQUOTE]
    answer = close(ticket=ticket)
    assert [request["volume"] for request in broker.sent] == [5.0] * 4 and not broker.book
    assert (answer["success"], answer["result"], answer["closed_volume"]) == (True, "closed", 15.0)


def test_a_position_without_its_stop_goes_also_if_others_have_closed_a_part(broker):
    """trade_place closes what it cannot protect. It named the volume of the order, and what was left stayed open."""
    ticket = broker.open(BUY, 0.3)
    others_close(broker, ticket, 0.1)
    answer = close_fill(ticket=ticket, volume=0.3, symbol="EURUSD", side="BUY", magic=234000, comment="no stop")
    assert (answer["success"], answer["result"], answer["closed_volume"]) == (True, "closed", 0.2) and not broker.book


@pytest.mark.parametrize("code, times", [("INVALID", 1), ("INVALID_VOLUME", 1), ("REQUOTE", 4)])
def test_a_refusal_for_another_reason_ends_a_close(broker, code, times):
    broker.refuses = lambda _request: getattr(broker, f"TRADE_RETCODE_{code}")
    answer = close(ticket=broker.open(BUY, 0.1))
    assert (answer["success"], answer["retcode"], len(broker.sent)) == (False, broker.refuses({}), times)


def test_a_partial_close_that_somebody_else_makes_unnecessary_is_not_called_a_closed_position(broker):
    """The answer said that the position was gone, with 0.7 lots still open."""
    ticket = broker.open(BUY, 1.0)
    others_close(broker, ticket, 0.3)
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = close(ticket=ticket, volume=0.3)
    assert (answer["success"], answer["result"], answer["error_code"]) == (False, "not_closed", "market_closed")
    assert answer["position_volume_left"] == 0.7


@pytest.mark.parametrize("request_, success, result, left", [
    ({}, False, "partly_closed", 0.3), ({"volume": 0.1}, True, "reduced", 0.6),
])
def test_what_an_order_adds_during_the_close_is_still_open(monkeypatch, request_, success, result, left):
    """On a netting account. The answer was success=true and position_volume_left=0."""
    broker = Broker(netting=True).add().install(monkeypatch)
    ticket = broker.open(BUY, 0.4)
    order = place(order_type="BUY_LIMIT", price=1.09, volume=0.3, require_stop_loss=False)["order"]
    broker.replies = [lambda request: (broker.fill(order), broker.execute(request))[1]]
    answer = close(ticket=ticket, **request_)
    assert (answer["success"], answer["result"], answer["position_volume_left"]) == (success, result, left)
    assert broker.book[0][1] == left and "still_listed" not in codes(answer)
