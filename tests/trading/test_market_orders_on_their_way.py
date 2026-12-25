"""The terminal lists a market order until the broker has carried it out, also that of a stop. It is no order that waits."""

import pytest

from mtdata.utils.mt5 import MT5Adapter
from tests.core._terminal import json_answer
from tests.trading._broker import BUY, SELL, place


@pytest.fixture
def listed(broker):
    """A position whose stop is being carried out: for a quarter to half a second, the closing order is listed."""
    ticket = broker.open(BUY, 1.0, sl=1.0995)

    def listed(**fields):
        broker.orders.append(broker.row("TradeOrder", **{
            "ticket": 9_001, "type": SELL, "state": broker.ORDER_STATE_STARTED, "position_id": ticket, "position_by_id": 0,
            "reason": broker.ORDER_REASON_SL, "comment": "[sl 1.09950]", "symbol": "EURUSD", "magic": 234000, "type_time": 0,
            "time_setup": int(broker.now), "time_expiration": 0, "time_done": 0, "volume_initial": 1.0, "volume_current": 1.0,
            "price_open": 1.0995, "price_current": 1.0994, "price_stoplimit": 0.0, "sl": 0.0, "tp": 0.0, "type_filling": 1,
            "external_id": "", **fields,
        }))
        return ticket
    return listed


@pytest.mark.parametrize("kind", ["BUY", "SELL", "CLOSE_BY"])
def test_no_tool_takes_the_order_behind_a_stop_for_one_that_waits(broker, listed, kind):
    """trade_get_pending listed it as an order to sell until cancelled, and trade_close wanted to cancel it."""
    listed(type=getattr(broker, f"ORDER_TYPE_{kind}"))
    waiting = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["ticket"]

    assert [row["ticket"] for row in json_answer("trade_get_pending")["items"]] == [waiting]
    preview = json_answer("trade_close", target="pending", symbol="EURUSD", dry_run=True)
    assert "9001" not in str(preview) and str(waiting) in str(preview)
    assert "9001" not in str(json_answer("trade_session_context", symbol="EURUSD"))


def test_the_rest_of_a_partly_filled_market_order_waits(broker, listed):
    """It can still be filled, and be cancelled."""
    listed(state=broker.ORDER_STATE_PARTIAL, volume_current=0.4, position_id=0, reason=0, comment="")

    assert [row["ticket"] for row in json_answer("trade_get_pending")["items"]] == [9_001]


@pytest.mark.parametrize("answer", [None, (), []])
def test_no_orders_and_no_answer_stay_apart(broker, monkeypatch, answer):
    monkeypatch.setattr(broker, "orders_get", lambda **_filters: answer)
    assert MT5Adapter().orders_get() == answer
