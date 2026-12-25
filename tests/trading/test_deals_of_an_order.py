"""MetaTrader finds a deal by its own number only, although its documentation speaks of that of the order.

mtdata tells people to look at trade_history before they send an order again.
"""

import pytest

from tests.services.wait_event._broker import Broker
from tests.trading._broker import history


@pytest.fixture
def broker(monkeypatch):
    """Unlike that of the other trading tests, it answers questions for a number like the real terminal."""
    return Broker().add("EURUSD").install(monkeypatch)


def test_the_deals_of_an_order_are_found_whatever_it_did(broker):
    """For each order that was filled, the answer was 'No deals found with the ticket of order ...'."""
    broker.trade(701, after=-90)
    broker.close(701, after=-80, volume=0.4)
    broker.order(702, "SELL_LIMIT", volume=0.6)
    broker.fill(702, after=-70)
    broker.close_by(701, 702, after=-60)
    broker.order(703, volume=1.0)
    broker.fill(703, after=-50, volume=0.3)  # The rest still waits.
    broker.wait(0)
    made: dict[int, list[int]] = {}
    for deal in broker.deals:
        made.setdefault(deal.order, []).append(deal.ticket)
    assert sorted(map(len, made.values())) == [1, 1, 1, 1, 2]

    for order, deals in made.items():
        assert sorted(row["deal_ticket"] for row in history(order_ticket=order)["items"]) == sorted(deals)


def test_an_order_without_deals_has_none(broker):
    broker.order(700)
    broker.order(701)
    broker.finish(701, after=-60)
    broker.wait(0)

    for number in (700, 701, 12_345):
        assert f"No deals found with the ticket of order {number}" in history(order_ticket=number)["message"]


@pytest.mark.parametrize("read", ["history_orders_get", "history_deals_get"])
def test_a_failed_look_is_no_order_without_deals(broker, read):
    broker.trade(701, after=-90)
    broker.wait(0)
    broker.fail(read, 100)

    assert history(order_ticket=701)["error_code"] == "history_deals_snapshot_unavailable"
