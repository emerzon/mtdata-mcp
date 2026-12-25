"""Looking up positions, orders and deals of any age by their ticket."""

import pytest

from tests.trading._broker import close, history, modify, place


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
    assert set(broker.lookups) == {ticket, exit_.order}  # without reading any other trade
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
    """For the ticket of an unknown order, MetaTrader reports an error. It passed for a history that cannot be read."""
    for kind, name in (("deals", "position"), ("deals", "deal"), ("deals", "order"), ("orders", "position"), ("orders", "order")):
        answer = history(history_kind=kind, **{f"{name}_ticket": 4711})
        assert answer["success"] is True and answer["items"] == [], answer
        assert f"No {kind} found with the ticket of {name} 4711 in all of the history" in answer["message"]


@pytest.mark.parametrize("kind", ["deals", "orders"])
def test_an_order_that_is_waiting_is_not_in_the_history(broker, kind):
    """The answer sent people to the history of orders for the 'creation' of an order, which is not there."""
    ticket = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"]
    expected = "It is in trade_get_pending; the history has only orders that have ended."
    assert history(history_kind=kind, order_ticket=ticket)["message"].endswith(expected)
    close(ticket=ticket, target="pending")
    answer = history(history_kind=kind, order_ticket=ticket)
    assert "trade_get_pending" not in answer.get("message", "") and len(answer["items"]) == (kind == "orders")


def test_other_errors_of_the_terminal_are_no_empty_history(broker, monkeypatch):
    def fail(*_window, **_selector):
        broker.error = (-10001, "IPC send failed")

    for name in ("history_deals_get", "history_orders_get"):
        monkeypatch.setattr(broker, name, fail)
    for kind in ("deals", "orders"):
        answer = history(history_kind=kind, order_ticket=4711)
        assert (answer["success"], answer["error_code"]) == (False, f"history_{kind}_snapshot_unavailable")


@pytest.mark.parametrize("dry_run", [True, False])
def test_closing_or_changing_an_unknown_ticket_says_that_there_is_none(broker, dry_run):
    for answer in (close(ticket=4711, dry_run=dry_run), modify(4711, stop_loss=1.05, dry_run=dry_run)):
        assert (answer["success"], answer["error_code"]) == (False, "ticket_not_found")
        assert "history" in answer["checked_scopes"]


def test_a_ticket_of_a_deal_finds_no_orders(broker):
    """The filter got lost, and all orders of the period came back."""
    with pytest.raises(ValueError, match="deal_ticket is only for history_kind='deals'"):
        history(history_kind="orders", deal_ticket=4711)


@pytest.mark.parametrize("request_, words", [
    ({"end": "2026-12-10"}, "in the 7 days before 2026-12-10."), ({"end": "2026-12-10", "minutes_back": 20}, "in the 20 minute(s) before 2026-12-10"),
    ({}, "in the last 7 days."), ({"minutes_back": 20}, "in the last 20 minute(s) Note: "),
])
def test_an_empty_answer_names_the_period_that_was_read(broker, request_, words):
    """With an end in the past, it spoke of the last days."""
    assert f"No deals found {words}" in history(**request_)["message"]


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
