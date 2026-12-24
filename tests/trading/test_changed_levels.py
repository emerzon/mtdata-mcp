"""Which new prices of positions and waiting orders go to the broker."""

import pytest

from tests.trading._broker import BUY, SELL, modify, place


@pytest.fixture
def symbol(broker):
    return broker.symbols["EURUSD"]


@pytest.mark.parametrize("side, far, near", [(BUY, 1.09, 1.0995), (SELL, 1.11, 1.1006)])
def test_the_freeze_level_counts_from_the_present_stop_and_not_from_the_new_one(broker, symbol, side, far, near):
    symbol.trade_freeze_level = 100
    ticket = broker.open(side, 0.1, sl=far)
    assert modify(ticket, stop_loss=near)["success"] is True
    assert broker.book[0][2] == near

    answer = modify(ticket, stop_loss=far)
    assert (answer["success"], answer["error_code"], len(broker.sent)) == (False, "order_frozen", 1)
    assert f"within 100 points of the current stop_loss {near}" in answer["error"]


def test_a_waiting_order_is_frozen_when_the_price_comes_close_to_its_entry(broker, symbol):
    symbol.trade_freeze_level = 100
    ticket = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"]
    assert modify(ticket, price=1.0995)["success"] is True
    answer = modify(ticket, price=1.09)
    assert (answer["error_code"], len(broker.sent)) == ("order_frozen", 2)
    assert broker.orders[0].price_open == 1.0995


@pytest.mark.parametrize("side, level, too_close, nearest", [
    (BUY, "stop_loss", 1.0995, "1.099"), (BUY, "take_profit", 1.1005, "1.101"),
    (SELL, "stop_loss", 1.1005, "1.1011"), (SELL, "take_profit", 1.0997, "1.0991"),
])
def test_new_levels_keep_the_distance_that_the_broker_wants(broker, symbol, side, level, too_close, nearest):
    symbol.trade_stops_level = 100
    ticket = broker.open(side, 0.1)
    answer = modify(ticket, **{level: too_close})
    assert (answer["success"], answer["error_code"]) == (False, f"invalid_{level}")
    assert "at least 100 points" in answer["error"] and f"The nearest price is {nearest}." in answer["error"]
    assert not broker.sent
    assert modify(ticket, **{level: float(nearest)})["success"] is True


def test_a_target_may_end_a_losing_position_early(broker):
    ticket = broker.open(BUY, 0.1, price=1.12, sl=1.09)
    assert modify(ticket, take_profit=1.105)["success"] is True
    assert broker.book == [("BUY", 0.1, 1.09, 1.105)]


@pytest.mark.parametrize("order_type, price, limit, wrong_limit, stop_loss", [
    ("BUY_STOP_LIMIT", 1.11, 1.105, 1.112, 1.1), ("SELL_STOP_LIMIT", 1.09, 1.095, 1.088, 1.1),
])
def test_the_limit_of_a_stop_limit_order_cannot_pass_its_trigger(broker, order_type, price, limit, wrong_limit, stop_loss):
    ticket = place(order_type=order_type, price=price, stop_limit_price=limit, stop_loss=stop_loss)["order"]
    answer = modify(ticket, stop_limit_price=wrong_limit)
    assert (answer["error_code"], len(broker.sent)) == ("invalid_stop_limit_price", 1)


@pytest.mark.parametrize("waiting", [False, True])
def test_without_a_quote_nothing_is_changed(broker, waiting):
    ticket = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"] if waiting else broker.open(BUY, 0.1)
    sent = len(broker.sent)
    broker.quote(0.0, 0.0)
    answer = modify(ticket, stop_loss=1.07)
    assert (answer["success"], answer["error_code"], len(broker.sent)) == (False, "quote_unavailable", sent)
