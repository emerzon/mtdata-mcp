"""Looking up positions, orders and deals of any age by their ticket."""

import pytest

from tests.trading._broker import close, history, modify


@pytest.fixture
def old(broker):
    """A position that was closed ten days ago, and one of this week."""
    broker.traded("2026-12-21 12:00", 50.0)
    ticket = broker.traded("2026-12-12 12:00", -30.0, opened="2026-12-01 12:00")
    entry, exit_ = (row for row in broker.deals if row.position_id == ticket)
    for order in (entry, exit_):
        broker.now, now = order.time, broker.now
        broker._end_order(broker.row(
            "TradeOrder", ticket=order.order, time_setup=order.time, type=order.type, type_time=0, time_expiration=0,
            state=4, magic=order.magic, volume_initial=0.1, volume_current=0.0, price_open=order.price, sl=0.0, tp=0.0,
            price_stoplimit=0.0, symbol="EURUSD", comment="", price_current=order.price, position_id=ticket,
        ), 4)
        broker.now = now
    broker.lookups.clear()
    return ticket, entry, exit_


def test_a_ticket_is_found_whatever_its_age(broker, old):
    """Only the last seven days were searched, and the message did not say that the ticket was the problem."""
    ticket, entry, exit_ = old
    for kind, number in (("deals", "deal_ticket"), ("orders", "order_ticket")):
        answer = history(history_kind=kind, position_ticket=ticket, order="asc")
        tickets = [entry.ticket, exit_.ticket] if kind == "deals" else [entry.order, exit_.order]
        assert [row[number] for row in answer["items"]] == tickets
        assert "period_start" not in answer
        (row,) = history(history_kind=kind, order_ticket=exit_.order)["items"]
        assert row[number] == tickets[1]
    assert broker.lookups == [ticket, exit_.order, ticket, exit_.order]  # without reading any other trade
    (row,) = history(deal_ticket=exit_.ticket)["items"]
    assert row["position_ticket"] == ticket


def test_a_period_counts_for_tickets_too(broker, old):
    ticket, _entry, exit_ = old
    for request in ({"position_ticket": ticket}, {"deal_ticket": exit_.ticket}):
        answer = history(**request, minutes_back=1440)
        assert answer["items"] == [] and f"with the ticket of {next(iter(request)).split('_')[0]}" in answer["message"]
        assert "in the last 1440 minute(s)" in answer["message"]
    assert len(history(position_ticket=ticket, start="2026-12-10")["items"]) == 1


def test_an_unknown_ticket_is_named(broker):
    assert "No deals found with the ticket of position 4711 in all of the history" in history(position_ticket=4711)["message"]
    assert "No deals found with the ticket of deal 4711 in all of the history" in history(deal_ticket=4711)["message"]


def test_pages_of_a_ticket_go_on_where_the_last_one_ended(broker):
    ticket = broker.traded("2026-11-12 12:00", 1.0, 2.0, 3.0, 4.0)
    first = history(position_ticket=ticket, limit=3)
    second = history(position_ticket=ticket, limit=3, cursor=first["pagination"]["next_cursor"])
    assert [row["profit"] for row in first["items"] + second["items"]] == [4.0, 3.0, 2.0, 1.0, 0.0]


@pytest.mark.parametrize("dry_run", [True, False])
def test_closing_or_changing_an_old_position_says_when_it_ended(broker, old, dry_run):
    """After a week, a position that was stopped out was simply not found."""
    ticket = old[0]
    answer = close(ticket=ticket, dry_run=dry_run)
    assert (answer["success"], answer["result"]) == (True, "already_closed")
    assert "was closed at 2026-12-12T12:00:00Z" in answer["message"]
    answer = modify(ticket, stop_loss=1.05, dry_run=dry_run)
    assert (answer["success"], answer["error_code"]) == (False, "position_closed")
    assert not broker.sent
