"""Waits for orders: placed, filled or cancelled, however late the terminal learns of it."""

import pytest

ORDER_EVENTS = ("order_created", "order_filled", "order_cancelled")


@pytest.mark.parametrize("pc_error", [0.0, 3.0, -3.0])
@pytest.mark.parametrize("delay", [0.0, 0.3, 2.0])
@pytest.mark.parametrize("event", ["order_filled", "order_cancelled", "sl_hit", "tp_hit", "position_closed"])
def test_news_that_arrive_late_are_not_missed(broker, event, delay, pc_error):
    """Each look asked only for deals since the look before, although a deal carries an earlier time than its arrival."""
    broker.delay, broker.pc_error = delay, pc_error
    broker.order(700)
    broker.position(600)
    broker.fill(700, after=5.9)
    broker.order(701)
    broker.finish(701, after=5.9)
    broker.close(600, after=5.9, reason={"sl_hit": "SL", "tp_hit": "TP"}.get(event, "CLIENT"))

    answer = broker.watch(event)

    assert answer["status"] == "matched"
    assert broker.passed <= 5.9 + delay + 0.6
    assert answer["event_time_utc"] == broker.time(5.9, "milliseconds")


@pytest.mark.parametrize("ago", [1.0, 300.0, 3 * 3600.0, 3 * 3600.0 + 5.0])
def test_what_happened_before_the_wait_is_not_new(broker, ago):
    """The clock of this broker is three hours ahead of UTC."""
    broker.order(700)
    broker.position(600)
    for ticket in (601, 602):
        broker.position(ticket)
    broker.fill(700, after=-ago)
    broker.close(601, after=-ago, reason="SL")
    broker.close(602, after=-ago, reason="TP")
    broker.order(701)
    broker.finish(701, after=-ago)
    broker.wait(0)

    answer = broker.watch(*ORDER_EVENTS, "position_opened", "position_closed", "sl_hit", "tp_hit", seconds=10)

    assert answer["error_code"] == "wait_event_timeout"


def test_a_new_order_ends_the_wait(broker):
    broker.order(700)
    broker.happen(5, lambda: broker.order(701, "SELL_STOP", volume=0.2, price=1.08, placed=5))

    event = broker.watch("order_created")

    assert broker.passed == 5.0
    assert {name: event[name] for name in ("order_ticket", "order_type", "side", "volume", "price")} == {
        "order_ticket": 701, "order_type": "SELL_STOP", "side": "sell", "volume": 0.2, "price": 1.08,
    }
    assert event["event_time_utc"] == broker.time(5)


def test_an_order_that_is_gone_at_the_next_look_was_placed_too(broker):
    broker.happen(5.1, lambda: broker.order(701, placed=5.1))
    broker.finish(701, after=5.3)

    assert broker.watch("order_created")["order_ticket"] == 701
    assert broker.passed == 5.5


def test_the_end_of_an_old_order_is_no_new_order(broker):
    broker.order(700, placed=-5)
    broker.finish(700, after=5)

    event = broker.watch("order_created", "order_cancelled")

    assert event["event"] == "order_cancelled"
    assert event["event_time_utc"] == broker.time(5)


def test_an_order_counts_as_filled_when_all_of_it_is_filled(broker):
    """0.1 and 0.2 lots are 0.30000000000000004 for a computer."""
    broker.order(700, volume=0.3)
    broker.fill(700, after=5, volume=0.1)
    broker.fill(700, after=9, volume=0.2)

    event = broker.watch({"type": "order_filled", "order_ticket": 700})

    assert broker.passed == 9.0
    assert (event["volume"], event["price"]) == (0.3, 1.09)
    assert event["position_ticket"] == 700


def test_an_order_that_was_partly_filled_at_the_start_needs_only_the_rest(broker):
    broker.order(700, volume=1.0, volume_current=0.4)
    broker.fill(700, after=5, volume=0.4)

    assert broker.watch("order_filled")["volume"] == 1.0
    assert broker.passed == 5.0


def test_an_order_that_comes_and_is_filled_in_two_parts_counts_as_one(broker):
    broker.happen(3.0, lambda: broker.order(700, volume=1.0, placed=3.0))
    broker.fill(700, after=5, volume=0.4)
    broker.fill(700, after=9, volume=0.6)

    assert broker.watch("order_filled")["volume"] == 1.0
    assert broker.passed == 9.0


def test_an_order_that_is_still_open_is_not_filled(broker):
    """The order can show a fill before its deal arrives. The deal was added to it once more, so half was all."""
    broker.order(700, volume=1.0, volume_current=0.5)
    broker.happen(1, lambda: broker.deal(-0.1, 700, side="buy", entry="IN", volume=0.5, position=700))
    broker.fill(700, after=9, volume=0.5)

    assert broker.watch("order_filled")["volume"] == 1.0
    assert broker.passed == 9.0


def test_a_market_order_that_nobody_saw_pending_counts_as_filled(broker):
    broker.happen(5, lambda: broker.deal(5, 700, side="buy", entry="IN", volume=0.4, position=700))

    event = broker.watch("order_filled")

    assert (event["order_ticket"], event["side"], event["volume"]) == (700, "buy", 0.4)


def test_two_orders_that_are_filled_in_turns_are_told_apart(broker):
    for ticket in (700, 701):
        broker.order(ticket)
    broker.fill(700, after=5.1, volume=0.5)
    broker.fill(701, after=5.2)
    broker.fill(700, after=5.3, volume=0.5, position=41)

    assert broker.watch("order_filled", {"type": "order_filled", "order_ticket": 700})["order_ticket"] == 700


@pytest.mark.parametrize("wanted, ticket", [
    ({"side": "sell"}, 701), ({"magic": 7}, 702), ({"symbol": "GBPUSD"}, 703), ({"order_ticket": 704}, 704),
    ({"position_ticket": 705}, 705),
])
def test_filters_choose_the_order(broker, wanted, ticket):
    broker.add("GBPUSD")
    broker.order(700)
    broker.order(701, "SELL_LIMIT")
    broker.order(702, magic=7)
    broker.order(703, symbol="GBPUSD")
    broker.order(704)
    broker.order(705)
    for number in range(700, 706):
        broker.fill(number, after=5)

    assert broker.watch({"type": "order_filled", **wanted}, symbol=None)["order_ticket"] == ticket


def test_an_order_has_no_position_ticket_to_ask_for(broker):
    broker.order(700)
    broker.finish(700, after=5)

    answer = broker.watch({"type": "order_cancelled", "position_ticket": 700}, seconds=10)

    assert answer["error_code"] == "wait_event_timeout"


def test_a_deposit_is_no_fill(broker):
    """Its type has the number that a buy limit has among the orders."""
    deposit = {"side": "buy", "entry": "IN", "volume": 0.0, "position": 0, "type": broker.DEAL_TYPE_BALANCE}
    broker.happen(5, lambda: broker.deal(5, 0, **deposit))

    assert broker.watch("order_filled", seconds=10)["error_code"] == "wait_event_timeout"


@pytest.mark.parametrize("entry, reason", [("OUT", "SL"), ("OUT", "CLIENT"), ("INOUT", "CLIENT")])
def test_a_deal_that_closes_a_position_is_no_filled_order(broker, entry, reason):
    broker.position(600)
    broker.happen(5, lambda: broker.deal(5, 702, side="sell", entry=entry, volume=1.0, position=600, reason=reason))

    assert broker.watch("order_filled", seconds=10)["error_code"] == "wait_event_timeout"


@pytest.mark.parametrize("entry", ["OUT", "INOUT", "OUT_BY"])
@pytest.mark.parametrize("wanted", [{}, {"order_ticket": 700}])
def test_a_pending_order_that_closes_or_turns_a_position_is_filled_too(broker, entry, wanted):
    """Only deals that open a position counted. On a netting account a limit order often closes one."""
    broker.position(600)
    broker.order(700, "SELL_LIMIT")
    broker.fill(700, after=5, entry=entry, position=600)

    event = broker.watch({"type": "order_filled", **wanted}, seconds=10)

    assert (event["order_ticket"], event["position_ticket"], broker.passed) == (700, 600, 5.0)


def test_an_order_that_is_asked_for_by_number_is_filled_whatever_it_does(broker):
    broker.position(600)
    broker.happen(5, lambda: broker.deal(5, 702, side="sell", entry="OUT", volume=1.0, position=600))

    assert broker.watch({"type": "order_filled", "order_ticket": 702}, seconds=10)["order_ticket"] == 702


@pytest.mark.parametrize("state, told", [
    ("CANCELED", "cancelled"), ("EXPIRED", "expired"), ("REJECTED", "rejected"),
    ("PARTIAL", "partly_filled"),  # a market order for which there was not enough volume
])
def test_an_order_that_ends_without_being_filled_counts_as_cancelled(broker, state, told):
    broker.order(700, volume=1.0)
    broker.fill(700, after=3, volume=0.4)
    broker.finish(700, after=5, state=state)

    event = broker.watch("order_cancelled")

    assert (event["state"], broker.passed) == (told, 5.0)
    assert (event["volume"], event["filled_volume"]) == (1.0, 0.4)


@pytest.mark.parametrize("after", [5.0, -5.0])
@pytest.mark.parametrize("watcher, state, told", [
    ("order_filled", "CANCELED", "was cancelled"), ("order_filled", "EXPIRED", "has expired"),
    ("order_filled", "REJECTED", "was rejected"), ("order_filled", "PARTIAL", "was only partly filled"),
    ("order_cancelled", "FILLED", "was filled"),
    ("pending_near_fill", "CANCELED", "was cancelled"),
])
def test_a_wait_for_an_order_ends_when_the_order_has_ended_otherwise(broker, watcher, state, told, after):
    """It went on to its end, and then advised to wait longer."""
    broker.order(700, volume=1.0)
    broker.finish(700, after=after, state=state)
    broker.wait(0)

    answer = broker.watch({"type": watcher, "order_ticket": 700, **({"distance": 0.0} if "near" in watcher else {})})

    assert (answer["error_code"], answer["order_ticket"], broker.passed) == ("wait_event_order_ended", 700, max(after, 0.0))
    assert answer["event_time_utc"] == broker.time(after)
    assert f"Order 700 {told} at {broker.time(after)}, so there will be no {watcher}." == answer["error"]


@pytest.mark.parametrize("deal_known", [True, False])
def test_an_order_that_was_filled_right_before_the_wait_ends_it(broker, deal_known):
    """That is normal after a slow answer. If the deal is still on its way to the terminal, it is news."""
    broker.order(700)
    broker.fill(700, after=-1)
    broker.wait(0)
    if not deal_known:
        deal = broker.deals.pop()
        broker.happen(3, lambda: broker.deals.append(deal))

    answer = broker.watch({"type": "order_filled", "order_ticket": 700})

    assert answer["status"] == ("order_ended" if deal_known else "matched")
    assert broker.passed == (0.0 if deal_known else 3.0)


def test_the_rest_of_an_order_can_still_come_after_its_final_state(broker):
    """The terminal can learn of the state first and of the deal later."""
    broker.order(700, volume=1.0)
    broker.fill(700, after=-60, volume=0.4)
    broker.fill(700, after=5, volume=0.6)
    history = broker.history_deals_get
    broker.history_deals_get = lambda *args, **kwargs: tuple(
        deal for deal in history(*args, **kwargs) if deal.volume == 0.4 or broker.passed >= 8
    )
    broker.wait(0)

    assert broker.watch({"type": "order_filled", "order_ticket": 700})["volume"] == 1.0
    assert broker.passed == 8.0


def test_an_open_order_that_is_partly_filled_has_not_ended(broker):
    broker.order(700, volume=1.0, volume_current=0.6, state=broker.ORDER_STATE_PARTIAL)
    broker.fill(700, after=5)

    assert broker.watch({"type": "order_filled", "order_ticket": 700})["status"] == "matched"
    assert broker.passed == 5.0


def test_a_wait_goes_on_while_another_watcher_can_still_see_something(broker):
    broker.order(700)
    broker.order(701)
    broker.finish(700, after=3)
    broker.fill(701, after=6)

    answer = broker.watch({"type": "order_filled", "order_ticket": 700}, {"type": "order_filled", "order_ticket": 701})

    assert (answer["order_ticket"], broker.passed) == (701, 6.0)


def test_a_filled_order_is_not_cancelled(broker):
    broker.order(700)
    broker.fill(700, after=5)

    assert broker.watch("order_cancelled", seconds=10)["error_code"] == "wait_event_timeout"


def test_what_comes_after_the_end_of_the_candle_does_not_count(broker):
    """The computer was busy, so the first look after the end came late."""
    broker.start = broker.now = broker.start + 57
    broker.oversleep = 0.4
    broker.happen(4.3, lambda: broker.order(700, placed=4.3))

    answer = broker.ask(timeframe="M1", watch_for=[{"type": "order_created"}])

    assert broker.passed >= 4.3 and "event" not in answer


def test_a_basket_ends_with_the_first_order_of_any_symbol_and_quotes_that_one(broker):
    broker.add("GBPUSD", price=1.3)
    broker.happen(5, lambda: broker.order(700, symbol="GBPUSD"))

    answer = broker.watch("order_created", symbol=None, symbols=["EURUSD", "GBPUSD"])

    assert (answer["symbol"], answer["bid"], answer["symbols"]) == ("GBPUSD", 1.3, ["EURUSD", "GBPUSD"])


@pytest.mark.parametrize("existing", [True, False])
def test_an_order_that_is_there_already_counts_only_on_demand(broker, existing):
    broker.order(700)

    answer = broker.watch("order_created", seconds=5, accept_preexisting=existing)

    assert answer.get("status") == ("already_satisfied" if existing else "timeout")
    assert broker.passed == (0.0 if existing else 5.0)


def test_the_other_spelling_of_cancelled_counts_too(broker):
    broker.order(700)
    broker.finish(700, after=5)
    broker.happen(5, lambda: broker.old_orders.append(broker.old_orders.pop()._replace(state="ORDER_STATE_CANCELLED")))

    assert broker.watch("order_cancelled")["status"] == "matched"


@pytest.mark.parametrize("change", [
    lambda broker: broker.close(600, after=5.2, reason="SL"), lambda broker: broker.close(600, after=5.2, volume=0.4),
    lambda broker: broker.trade(701, after=5.2),
])
def test_a_market_order_on_its_way_is_no_order_that_waits(broker, change):
    """The terminal lists it until the broker has carried it out. The one behind a stop passed for a new order to sell."""
    broker.path("EURUSD", {0: 1.1})
    broker.position(600, sl=1.0999)
    change(broker)

    answer = broker.watch("order_created", {"type": "pending_near_fill", "distance": 0.01}, seconds=10)

    assert answer["error_code"] == "wait_event_timeout"


def test_the_rest_of_a_market_order_waits_for_a_price(broker):
    broker.path("EURUSD", {0: 1.1})
    broker.order(700, "BUY", volume=1.0, volume_current=0.4, price=1.1001, state=broker.ORDER_STATE_PARTIAL)

    assert broker.watch({"type": "pending_near_fill", "distance": 0.0001})["order_ticket"] == 700
