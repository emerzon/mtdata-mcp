"""Waits for positions: opened, reduced or closed, and what the answer says about it."""

import pytest


@pytest.fixture
def broker(broker):
    broker.position(600)
    return broker


def test_a_partial_close_does_not_count_as_a_close(broker):
    """It ended the wait for position_closed, and the answer did not say that a part was still open."""
    broker.close(600, after=5, volume=0.6)
    assert broker.watch("position_closed", seconds=20)["error_code"] == "wait_event_timeout"


def test_a_partial_close_says_what_is_closed_and_what_is_left(broker):
    broker.close(600, after=5, volume=0.6, price=1.2, profit=50.0)

    event = broker.watch("position_reduced", "position_closed")

    assert broker.passed == 5.0
    names = ("position_ticket", "position_side", "closed_volume", "remaining_volume", "price", "profit", "reason")
    assert [event[name] for name in names] == [600, "buy", 0.6, 0.4, 1.2, 50.0, "client"]


def test_a_close_in_three_deals_counts_after_the_last(broker):
    for after, volume, price, profit in ((5, 0.2, 1.1, 1.0), (8, 0.2, 1.2, 2.0), (13, 0.6, 1.3, 3.0)):
        broker.close(600, after=after, volume=volume, price=price, profit=profit)

    event = broker.watch("position_closed")

    assert broker.passed == 13.0
    assert (event["closed_volume"], event["price"], event["profit"]) == (1.0, 1.24, 6.0)
    assert "remaining_volume" not in event


@pytest.mark.parametrize("empty_answers, status", [(1, "timeout"), (2, "matched")])
def test_a_single_empty_answer_does_not_close_a_position(broker, empty_answers, status):
    read, answers = broker.positions_get, iter([True] * 5 + [False] * empty_answers)
    broker.positions_get = lambda **filters: read(**filters) if next(answers, True) else ()

    answer = broker.watch("position_closed", "position_opened", seconds=10)

    assert answer.get("status") == status


def test_a_close_without_a_deal_counts_at_the_second_look(broker):
    broker.happen(5, broker.positions.clear)

    event = broker.watch("position_closed")

    assert broker.passed == 5.5
    assert (event["position_ticket"], event["position_side"], event["closed_volume"]) == (600, "buy", 1.0)
    assert not {"event_time_utc", "price", "reason"} & set(event)


def test_a_new_ticket_is_neither_a_close_nor_a_new_position(broker):
    """Brokers that charge the swap by opening a position again give it a new ticket. Its identifier stays."""
    broker.happen(5, lambda: broker.positions.append(broker.positions.pop()._replace(ticket=601)))
    broker.close(601, after=9, reason="SL")

    event = broker.watch("position_closed", "position_opened", "position_reduced")

    assert broker.passed == 9.0
    assert (event["position_ticket"], event["reason"]) == (601, "stop_loss")


@pytest.mark.parametrize("ticket", [600, 601])
def test_a_position_is_found_by_ticket_and_by_identifier(broker, ticket):
    broker.positions[:] = [broker.positions[0]._replace(ticket=601)]
    broker.close(601, after=5)

    assert broker.watch({"type": "position_closed", "position_ticket": ticket})["status"] == "matched"


def test_a_turned_position_is_closed_on_one_side_and_open_on_the_other(broker):
    """On a netting account, a sale of 1.5 lots turns 1 lot long into 0.5 lots short."""
    def turn():
        row = broker.positions.pop()
        broker.deal(5, 702, side="sell", entry="INOUT", volume=1.5, position=600)
        broker.positions.append(row._replace(type=1, ticket=702, volume=0.5))

    broker.happen(5, turn)
    closed = broker.watch("position_closed")
    assert (closed["position_side"], closed["closed_volume"]) == ("buy", 1.0)

    broker.position(600)
    broker.positions[:] = broker.positions[1:]
    broker.start = broker.now
    broker.happen(5, turn)
    opened = broker.watch("position_opened")
    assert (opened["side"], opened["volume"], opened["position_ticket"]) == ("sell", 0.5, 702)


@pytest.mark.parametrize("held", ["buy", "sell"])
@pytest.mark.parametrize("event, reason", [("sl_hit", "SL"), ("tp_hit", "TP"), ("position_closed", "CLIENT")])
def test_side_means_the_side_of_the_position(broker, event, reason, held):
    """It was compared with the closing deal, which is a sale for a buy position."""
    other = {"buy": "sell", "sell": "buy"}[held]
    broker.positions.clear()
    broker.position(600, side=held)
    broker.position(601, side=other)
    broker.close(601, after=3, reason=reason)
    broker.close(600, after=5, reason=reason)

    found = broker.watch({"type": event, "side": held})

    assert (found["position_ticket"], found["position_side"]) == (600, held)


@pytest.mark.parametrize("reason, words", [
    ("SL", "stop_loss"), ("TP", "take_profit"), ("SO", "stop_out"), ("CLIENT", "client"), ("EXPERT", "expert"),
])
def test_a_close_names_its_reason_in_words(broker, reason, words):
    broker.close(600, after=5, reason=reason)
    assert broker.watch("position_closed")["reason"] == words


@pytest.mark.parametrize("event, reason", [("sl_hit", "SL"), ("tp_hit", "TP")])
def test_a_stop_counts_at_its_first_deal_and_says_what_is_left(broker, event, reason):
    broker.close(600, after=5, volume=0.4, reason=reason)
    broker.close(600, after=9, volume=0.6, reason=reason)

    found = broker.watch(event)

    assert broker.passed == 5.0
    assert (found["closed_volume"], found["remaining_volume"]) == (0.4, 0.6)


def test_a_stop_that_the_list_of_positions_does_not_show_yet_leaves_nothing(broker):
    broker.happen(5, lambda: broker.deal(5, 9, side="sell", entry="OUT", volume=1.0, position=600, reason="SL"))

    assert broker.watch("sl_hit")["remaining_volume"] == 0.0


@pytest.mark.parametrize("reason", ["CLIENT", "EXPERT", "TP"])
def test_other_exits_are_no_stop_loss(broker, reason):
    broker.close(600, after=5, reason=reason, comment="stop loss")
    assert broker.watch("sl_hit", seconds=10)["error_code"] == "wait_event_timeout"


def test_a_position_is_closed_by_an_opposite_one(broker):
    broker.position(601, side="sell", price_open=1.2)
    broker.close_by(600, 601, profit=100.0)

    event = broker.watch("position_closed", detail="full")

    assert [(row["position_ticket"], row["price"], row["profit"]) for row in event["events"]] == [(600, 1.2, 100.0), (601, 1.1, 0.0)]


def test_a_new_position_ends_the_wait(broker):
    broker.order(700, "SELL_LIMIT", volume=0.3, price=1.12, sl=1.13)
    broker.fill(700, after=5.25)

    event = broker.watch("position_opened")

    assert {name: event.get(name) for name in ("position_ticket", "side", "volume", "price", "sl", "tp", "event_time_utc")} == {
        "position_ticket": 700, "side": "sell", "volume": 0.3, "price": 1.12, "sl": 1.13, "tp": None,
        "event_time_utc": broker.time(5.25, "milliseconds"),
    }


def test_what_is_added_to_a_position_does_not_open_a_new_one(broker):
    """On a netting account, 0.5 lots more leave one position."""
    def add():
        broker.deal(5, 702, side="buy", entry="IN", volume=0.5, position=600)
        broker.positions[:] = [broker.positions[0]._replace(volume=1.5)]

    broker.happen(5, add)
    broker.close(600, after=9)

    event = broker.watch("position_opened", "position_reduced", "position_closed")
    assert (event["closed_volume"], broker.passed) == (1.5, 9.0)


@pytest.mark.parametrize("event, status", [("position_opened", "timeout"), ("position_closed", "matched")])
def test_a_position_that_came_and_went_between_two_looks_is_only_closed(broker, event, status):
    def come_and_go():
        broker.deal(5.1, 700, side="buy", entry="IN", volume=1.0, position=700)
        broker.deal(5.3, 701, side="sell", entry="OUT", volume=1.0, position=700)

    broker.happen(5.3, come_and_go)
    answer = broker.watch(event, seconds=10)

    assert answer.get("status") == status
    assert answer.get("position_ticket") == (700 if status == "matched" else None)


def test_a_new_position_that_the_list_does_not_show_yet_is_not_closed_with_its_first_part(broker):
    """The deals can be there before the list of positions. Then 0.4 of 1 lot looked like all of it."""
    broker.happen(5, lambda: broker.deal(5, 700, side="buy", entry="IN", volume=1.0, position=700))
    broker.happen(5, lambda: broker.deal(5, 701, side="sell", entry="OUT", volume=0.4, position=700))
    broker.happen(5.7, lambda: broker.position(700, volume=0.6, opened=5))
    broker.close(700, after=9)

    event = broker.watch("position_closed")

    assert (event["position_ticket"], broker.passed) == (700, 9.0)


@pytest.mark.parametrize("event, status", [("position_opened", "already_satisfied"), ("position_closed", "timeout")])
def test_an_open_position_counts_as_opened_on_demand_and_never_as_closed(broker, event, status):
    assert broker.watch(event, seconds=5, accept_preexisting=True).get("status") == status


@pytest.mark.parametrize("read", ["positions_get", "history_deals_get"])
def test_a_failed_read_is_no_close(broker, read):
    """MetaTrader answers None then. An empty list would be an answer."""
    broker.fail(read, 3, after=5)
    assert "event" not in broker.watch("position_closed", seconds=20)
