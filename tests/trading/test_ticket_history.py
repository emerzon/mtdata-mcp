"""What the history says about a ticket that is not open any more."""

import pytest

from mtdata.core.trading.account import lookup_trade_ticket_history
from tests.trading._broker import BUY, Broker, close, place


@pytest.fixture
def order(broker):
    return place(order_type="BUY_LIMIT", price=1.09, volume=0.3, stop_loss=1.08)["order"]


def test_the_newest_deal_decides_whether_a_position_is_closed(broker):
    ticket = place(volume=0.3, stop_loss=1.09)["position_ticket"]
    state, text = lookup_trade_ticket_history(ticket)
    assert state == "seen" and "has not closed it" in text
    broker.wait(3600)
    close(ticket=ticket)
    assert lookup_trade_ticket_history(ticket) == (
        "closed", f"Position {ticket} (long EURUSD) was closed at 2026-12-22T15:00:00Z.",
    )


def test_a_reversal_does_not_close_a_position(monkeypatch):
    broker = Broker(netting=True).add().install(monkeypatch)
    ticket = broker.open(BUY, 0.1)
    place(order_type="SELL", volume=0.3, stop_loss=1.12)
    assert lookup_trade_ticket_history(ticket)[0] == "seen"


@pytest.mark.parametrize("kind", ["orders", "positions"])
def test_a_cancelled_order_is_gone_and_a_filled_one_is_filled(broker, order, kind):
    broker.wait(60)
    close(ticket=order, target="pending")
    assert lookup_trade_ticket_history(order, kind) == (
        "gone", f"Order {order} (BUY_LIMIT EURUSD) was canceled at 2026-12-22T14:01:00Z.",
    )
    second = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"]
    broker.fill(second)
    assert lookup_trade_ticket_history(second, "orders")[0] == "filled"


def test_nothing_is_said_about_a_ticket_without_a_history(broker):
    assert lookup_trade_ticket_history(4711) is None
