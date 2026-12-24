"""Which quotes are good enough for an order."""

import pytest

from tests.trading._broker import place, preview

BUY_WITH_LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}
SELL_WITH_LEVELS = {"order_type": "SELL", "stop_loss": 1.105, "take_profit": 1.09}


@pytest.mark.parametrize("order", [BUY_WITH_LEVELS, SELL_WITH_LEVELS])
def test_an_order_needs_no_spread(broker, order):
    """A quarter of the quotes of EURUSD in quiet minutes have bid = ask, and every order failed at such a moment."""
    broker.quote(1.1, 1.1)
    shown = preview(**order)
    assert shown["preview_ok"] is True and shown["spread_points"] == 0
    assert place(**order)["success"] is True


@pytest.mark.parametrize("bid, ask", [(1.1, 1.0999), (1.1, 0.0), (0.0, 1.1)])
def test_a_crossed_or_one_sided_quote_stops_an_order(broker, bid, ask):
    broker.quote(bid, ask)
    assert preview(**BUY_WITH_LEVELS)["preview_ok"] is False
    assert place(**BUY_WITH_LEVELS)["success"] is False and not broker.sent
