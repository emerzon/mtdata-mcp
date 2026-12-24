"""Pending orders of trade_place: entry prices, levels and when they end."""

import pytest

from tests.trading._broker import Broker, codes, place, preview

ORDERS = {
    "BUY_LIMIT": {"price": 1.095, "stop_loss": 1.09, "take_profit": 1.12},
    "SELL_LIMIT": {"price": 1.105, "stop_loss": 1.12, "take_profit": 1.09},
    "BUY_STOP": {"price": 1.105, "stop_loss": 1.09, "take_profit": 1.12},
    "SELL_STOP": {"price": 1.095, "stop_loss": 1.12, "take_profit": 1.09},
}
WAITING = {"order_type": "BUY_LIMIT", "price": 1.09, "stop_loss": 1.085}


@pytest.mark.parametrize("kind", ORDERS)
def test_an_accepted_order_waits_and_is_not_called_filled(broker, kind):
    answer = place(order_type=kind, **ORDERS[kind])
    (order,) = broker.orders
    assert (order.price_open, order.sl, order.tp) == tuple(ORDERS[kind].values())
    assert (answer["success"], answer["order"]) == (True, order.ticket)
    assert (answer["order_status"], answer["fill_status"]) == ("working", "not_filled")
    assert not broker.book and "price" not in {name for name, value in answer.items() if value is not None}


@pytest.mark.parametrize("kind, price", [("BUY_LIMIT", 1.105), ("BUY_LIMIT", 1.1001), ("SELL_LIMIT", 1.095), ("BUY_STOP", 1.095),
                                         ("SELL_STOP", 1.105), ("SELL_STOP", 1.1)])
def test_an_entry_on_the_wrong_side_of_the_market_is_refused(broker, kind, price):
    answer = place(order_type=kind, **{**ORDERS[kind], "price": price, "take_profit": None})
    assert answer["error_code"] == "invalid_pending_price" and str(price) in answer["error"] and not broker.sent


@pytest.mark.parametrize("kind, wrong, code", [
    ("BUY_LIMIT", {"stop_loss": 1.1}, "invalid_stop_loss"), ("BUY_LIMIT", {"take_profit": 1.09}, "invalid_take_profit"),
    ("SELL_LIMIT", {"stop_loss": 1.1}, "invalid_stop_loss"), ("SELL_LIMIT", {"take_profit": 1.11}, "invalid_take_profit"),
])
def test_levels_are_measured_from_the_entry(broker, kind, wrong, code):
    answer = place(order_type=kind, **{**ORDERS[kind], **wrong})
    assert answer["error_code"] == code and f"entry price {ORDERS[kind]['price']}" in answer["error"]


@pytest.mark.parametrize("kind", ORDERS)
def test_margin_is_that_of_the_position_after_the_fill(broker, kind):
    shown = preview(order_type=kind, **ORDERS[kind])
    assert shown["margin_required"] == pytest.approx(0.1 * 100_000 * ORDERS[kind]["price"] / broker.leverage)


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_a_price_that_is_none_is_refused(broker, price):
    assert place(order_type="BUY_LIMIT", price=price, stop_loss=1.085)["error_code"] == "invalid_pending_price"
    assert not broker.sent


def test_a_missing_price_needs_no_terminal():
    assert place(order_type="BUY_LIMIT", stop_loss=1.085)["error_code"] == "invalid_pending_price"


def test_a_stop_limit_order_sends_both_prices(broker):
    order = {"order_type": "BUY_STOP_LIMIT", "price": 1.105, "stop_loss": 1.09, "take_profit": 1.12}
    assert place(**order)["error_code"] == "invalid_stop_limit_price"
    assert "must not be above price 1.105" in place(**order, stop_limit_price=1.106)["error"]
    shown = preview(**order, stop_limit_price=1.103)
    assert (shown["trigger_price"], shown["entry_price"], shown["sl_distance_pips"]) == (1.105, 1.103, 130)
    assert place(**order, stop_limit_price=1.103)["success"] is True
    assert (broker.sent[0]["price"], broker.sent[0]["stoplimit"]) == (1.105, 1.103)


def test_an_old_quote_is_only_a_warning(monkeypatch):
    """The preview refused what the live order did. A broker judges a pending order by its own prices."""
    broker = Broker("2026-12-19 12:00").add(last_quote="2026-12-18 21:59").install(monkeypatch)
    for answer in (preview(**WAITING), place(**WAITING)):
        assert answer["success"] is True and "market_closed_weekend" in codes(answer)
    assert len(broker.orders) == 1


@pytest.mark.parametrize("expiration", ["2020-01-01", "gibberish", "-5", "nan", 0])
def test_an_expiration_that_makes_no_sense_never_becomes_an_order_without_one(broker, expiration):
    for answer in (preview(**WAITING, expiration=expiration), place(**WAITING, expiration=expiration)):
        assert answer["error_code"] == "invalid_pending_expiration"
    assert not broker.sent


def test_a_broker_that_takes_only_so_many_orders(broker, monkeypatch):
    full = broker.account_info
    monkeypatch.setattr(broker, "account_info", lambda: type(full())(**{**vars(full()), "limit_orders": 1}))
    assert place(**WAITING)["success"] is True
    assert place(**WAITING)["error_code"] == preview(**WAITING)["error_code"] == "too_many_pending_orders"
