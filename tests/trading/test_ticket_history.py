"""What the history says about a ticket that is not open any more."""

import pytest

from mtdata.core.trading.account import lookup_trade_ticket_history
from tests.trading._broker import BUY, Broker, close, place


@pytest.fixture
def order(broker):
    return place(order_type="BUY_LIMIT", price=1.09, volume=0.3, stop_loss=1.08)["order"]


def test_the_newest_deal_decides_whether_a_position_is_closed(broker):
    ticket = place(volume=0.3, stop_loss=1.09)["position_ticket"]
    state, text, facts = lookup_trade_ticket_history(ticket)
    assert (state, facts) == ("seen", {}) and "has not closed it" in text
    broker.wait(3600)
    close(ticket=ticket)
    assert lookup_trade_ticket_history(ticket) == (
        "closed", f"Position {ticket} (long EURUSD) was closed at 2026-12-22T15:00:00Z by a program at 1.1, with a result of -3.00.",
        {"closed_by": "expert", "price": 1.1, "net_pnl": -3.0, "closed_at": "2026-12-22T15:00:00Z"},
    )


@pytest.mark.parametrize("reason, name, words", [
    (4, "stop_loss", "by its stop loss at 1.1"), (5, "take_profit", "by its target at 1.1"), (0, "manual", "by hand at 1.1"),
    (6, "stop_out", "by a stop-out of the account at 1.1"), (7, "rollover", "Z at 1.1"),
])
def test_what_closed_a_position_is_named_with_price_and_result(broker, reason, name, words):
    """'Was closed at 21:08:34' was all, and the next question was whether that had been the stop."""
    ticket = broker.traded("2026-12-22 12:00", -12.5, reason=reason)
    _state, text, facts = lookup_trade_ticket_history(ticket)
    assert words in text and text.endswith(", with a result of -12.50.")
    assert (facts["closed_by"], facts["price"], facts["net_pnl"]) == (name, 1.1, -12.5)


def test_a_stop_that_was_filled_in_several_deals_counts_as_one(broker):
    """What an earlier order has closed does not belong to it."""
    ticket = broker.traded("2026-12-22 12:00", 5.0, -3.0, -1.0, reason=4)
    broker.deals[-1] = broker.deals[-1]._replace(order=broker.deals[-2].order, price=1.09)
    facts = lookup_trade_ticket_history(ticket).facts
    assert (facts["price"], facts["net_pnl"]) == (1.095, -4.0)


def test_a_reversal_does_not_close_a_position(monkeypatch):
    broker = Broker(netting=True).add().install(monkeypatch)
    ticket = broker.open(BUY, 0.1)
    place(order_type="SELL", volume=0.3, stop_loss=1.12)
    assert lookup_trade_ticket_history(ticket)[0] == "seen"


@pytest.mark.parametrize("kind", ["orders", "positions"])
def test_a_cancelled_order_is_gone_and_a_filled_one_is_filled(broker, order, kind):
    broker.wait(60)
    close(ticket=order, target="pending")
    assert lookup_trade_ticket_history(order, kind)[:2] == (
        "gone", f"Order {order} (BUY_LIMIT EURUSD) was canceled at 2026-12-22T14:01:00Z.",
    )
    second = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"]
    broker.fill(second)
    assert lookup_trade_ticket_history(second, "orders")[0] == "filled"


def test_nothing_is_said_about_a_ticket_without_a_history(broker):
    assert lookup_trade_ticket_history(4711) is None
