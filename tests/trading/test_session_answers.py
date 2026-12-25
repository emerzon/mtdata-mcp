"""What trade_session_context tells a client about positions, orders and the market, on a made-up broker."""

import pytest

from mtdata.core.trading import trade_get_open, trade_get_pending
from mtdata.core.trading.requests import TradeGetOpenRequest, TradeGetPendingRequest
from tests.trading._broker import BUY, SELL, place, session


def _rows(tool, request):
    return tool(request=request, __cli_raw=True)["items"]


def test_a_short_position_without_a_stop_is_shown_as_such(broker):
    broker.open(SELL, 0.3, 1.105)
    broker.open(BUY, 0.1, 1.095, sl=1.09, tp=1.12)

    answer = session()

    assert [(row["side"], row["entry_price"], row["sl"], row["tp"]) for row in answer["open_positions"]] == [
        ("SELL", 1.105, None, None), ("BUY", 1.095, 1.09, 1.12),
    ]
    assert answer["protection_warning"].startswith("1 of 2 open position(s) are missing a stop-loss")


def test_a_stop_limit_order_shows_both_of_its_prices(broker):
    place(order_type="SELL_STOP_LIMIT", price=1.09, stop_limit_price=1.092, stop_loss=1.1)
    place(order_type="BUY_LIMIT", price=1.08, stop_loss=1.07, take_profit=1.1)

    orders = session()["pending_orders"]

    assert [(row["order_type"], row["trigger_price"], row.get("stop_limit_price"), row["sl"], row["tp"]) for row in orders] == [
        ("SELL_STOP_LIMIT", 1.09, 1.092, 1.1, None), ("BUY_LIMIT", 1.08, None, 1.07, 1.1),
    ]


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_the_rows_are_those_of_the_tools_for_positions_and_orders(broker, detail):
    """A field that is renamed there must not get lost here."""
    broker.open(SELL, 0.3, 1.105, swap=-1.5, comment="by hand")
    place(order_type="BUY_STOP_LIMIT", price=1.12, stop_limit_price=1.119, stop_loss=1.11)
    answer = session(detail=detail)
    for name, tool, request in (
        ("open_positions", trade_get_open, TradeGetOpenRequest), ("pending_orders", trade_get_pending, TradeGetPendingRequest),
    ):
        expected = _rows(tool, request(symbol="EURUSD"))[0]
        shown = answer[name][0] if detail == "compact" else answer[name]["items"][0]
        assert {key: value for key, value in shown.items() if value != expected.get(key)} == {}
        left_out = {key for key, value in expected.items() if value is not None and key not in shown}
        assert left_out <= {"contract_units", "notional_account", "swap", "net_profit"}
