"""Warnings that the price comes close to a stop or to a pending order."""

import pytest


@pytest.mark.parametrize("side, stop, price", [("buy", 1.0990, 1.0994), ("sell", 1.1010, 1.10055)])
def test_a_price_near_the_stop_of_a_position_is_a_threat(broker, side, stop, price):
    """A buy position is closed at the bid and a sell position at the ask, which is a pip higher here."""
    broker.position(600, side=side, sl=stop)
    broker.path("EURUSD", {0: 1.1, 5: price - 0.0001 if side == "buy" else price, 9: 1.1, 12: stop - 0.0001})
    distance = 0.0003 if side == "buy" else 0.0004

    event = broker.watch({"type": "stop_threat", "distance": distance}, seconds=8)

    assert broker.passed == 5.0
    current = 1.0993 if side == "buy" else 1.10065
    assert (event["position_ticket"], event["position_side"]) == (600, side)
    assert (event["stop_price"], event["current_price"]) == (stop, current)


@pytest.mark.parametrize("kind, order_price, side", [("BUY_LIMIT", 1.0990, "buy"), ("SELL_LIMIT", 1.1010, "sell")])
def test_a_price_near_a_pending_order_is_announced(broker, kind, order_price, side):
    """A buy order is filled at the ask, a sell order at the bid."""
    broker.order(700, kind, price=order_price)
    quoted = {"buy": 1.0991, "sell": 1.1008}[side]
    broker.path("EURUSD", {0: 1.1, 5: quoted})

    event = broker.watch({"type": "pending_near_fill", "distance": 0.0002})

    assert broker.passed == 5.0
    assert (event["order_ticket"], event["side"], event["order_price"]) == (700, side, order_price)
    assert event["current_price"] == pytest.approx(quoted + 0.0001 * (side == "buy"))


@pytest.mark.parametrize("wanted, matches", [
    ({}, True), ({"side": "buy"}, True), ({"side": "sell"}, False), ({"position_ticket": 600}, True),
    ({"position_ticket": 601}, False), ({"magic": 7}, True), ({"magic": 8}, False),
])
def test_filters_choose_the_position(broker, wanted, matches):
    broker.position(600, sl=1.0999, magic=7)

    answer = broker.watch({"type": "stop_threat", "distance": 0.001, **wanted}, seconds=5)

    assert answer["success"] is matches


@pytest.mark.parametrize("watcher, ticket", [
    ({"type": "stop_threat", "position_ticket": 600}, "position_ticket"),
    ({"type": "pending_near_fill", "order_ticket": 700}, "order_ticket"),
])
def test_a_ticket_says_which_symbol_is_meant(broker, watcher, ticket):
    broker.add("GBPUSD", price=1.3)
    broker.position(600, symbol="GBPUSD", sl=1.2999)
    broker.order(700, symbol="GBPUSD", price=1.2999)

    answer = broker.watch({**watcher, "distance": 0.001}, symbol=None)
    assert (answer["symbol"], answer[ticket], answer["bid"]) == ("GBPUSD", watcher[ticket], 1.3)

    answer = broker.watch({**watcher, ticket: 999, "distance": 0.001}, symbol=None)
    assert (answer["error_code"], broker.passed) == ("ticket_not_found", 0.0)
    assert "999 not found" in answer["error"]


@pytest.mark.parametrize("watcher, read", [
    ({"type": "stop_threat", "position_ticket": 600}, "positions"),
    ({"type": "pending_near_fill", "order_ticket": 700}, "orders"),
])
def test_a_failed_search_for_a_ticket_does_not_say_that_it_is_gone(broker, watcher, read):
    broker.position(600, sl=1.0999)
    broker.order(700, price=1.0999)
    broker.fail(f"{read}_get", 2)

    assert broker.watch({**watcher, "distance": 0.001}, symbol=None)["error_code"] == f"{read}_snapshot_unavailable"


@pytest.mark.parametrize("watcher", ["stop_threat", "pending_near_fill"])
def test_the_distance_has_to_be_given(broker, watcher):
    """It was 0 if left out. Then the stop is hit before anybody is warned, and the wait ended as if nothing had happened."""
    answer = broker.watch(watcher)
    assert answer["error_code"] == "wait_event_invalid_watch_spec" and "distance: Field required" in answer["error"]


def test_a_position_without_a_stop_is_never_threatened(broker):
    broker.position(600)
    assert broker.watch({"type": "stop_threat", "distance": 2.0}, seconds=5)["error_code"] == "wait_event_timeout"


def test_the_last_quote_warns_even_if_the_history_of_ticks_lags_behind(broker):
    broker.position(600, sl=1.0990)
    broker.path("EURUSD", {0: 1.1, 5: 1.0991})
    history = broker.copy_ticks_range
    broker.copy_ticks_range = lambda name, start, end, flags: history(name, start, end, flags)[:-20]

    assert broker.watch({"type": "stop_threat", "distance": 0.0002})["current_price"] == 1.0991
    assert broker.passed == 5.0


def test_a_price_from_more_than_five_minutes_ago_threatens_nothing(broker):
    broker.position(600, sl=1.0999)
    broker.order(700, price=1.0999)
    broker.path("EURUSD", {0: 1.1}, last=-301)

    answer = broker.watch(
        {"type": "stop_threat", "distance": 0.001}, {"type": "pending_near_fill", "distance": 0.001}, seconds=5,
    )

    assert answer["error_code"] == "wait_event_timeout"
