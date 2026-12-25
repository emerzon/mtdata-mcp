"""Waits for one position or order by its number: it can be gone already, go in another way, or never have been."""

import pytest

POSITION_EVENTS = ["position_closed", "position_reduced", "sl_hit", "tp_hit", "position_opened"]
HOUR, DAY = 3600.0, 86_400.0


def on(ticket: int, *events: str, **fields) -> list[dict]:
    """Watchers for the events of one position or order."""
    name = "order_ticket" if events[0].startswith(("order", "pending")) else "position_ticket"
    return [{"type": event, name: ticket, **fields} for event in events]


@pytest.fixture
def broker(broker):
    broker.path("EURUSD", {0: 1.1})
    return broker


@pytest.mark.parametrize("ago", [2.0, 3 * HOUR, 40 * DAY])
@pytest.mark.parametrize("request_", [{"max_wait_seconds": 60}, {"timeframe": "H1"}])
@pytest.mark.parametrize("events, words", [
    (["tp_hit", "sl_hit", "position_closed"], "before this wait began"), (["tp_hit"], "so there will be no tp_hit"),
    (["position_closed"], "before this wait began"), (["position_reduced"], "so there will be no position_reduced"),
    (["position_opened"], "so there will be no position_opened"),
])
def test_a_wait_for_a_position_that_is_closed_already_says_so_at_once(broker, ago, request_, events, words):
    """It ran to its end, a day at most, and said that nothing had happened."""
    broker.position(600, sl=1.0950, opened=-ago - HOUR)
    broker.close(600, after=-ago, reason="SL", price=1.0949, profit=-51.0)
    broker.wait(0)

    answer = broker.ask(watch_for=on(600, *events), **request_)

    assert broker.passed == 0.0
    assert (answer["success"], answer["status"], answer["error_code"]) == (False, "position_ended", "wait_event_position_ended")
    assert answer["error"] == f"Position 600 was closed at {broker.time(-ago)} (stop_loss), {words}."
    facts = ("position_ticket", "reason", "price", "profit", "event_time_utc")
    assert [answer[name] for name in facts] == [600, "stop_loss", 1.0949, -51.0, broker.time(-ago)]


@pytest.mark.parametrize("event, status", [
    ("sl_hit", "already_satisfied"), ("position_closed", "already_satisfied"), ("tp_hit", "position_ended"),
])
def test_what_has_happened_to_the_position_counts_on_demand(broker, event, status):
    broker.position(600, opened=-DAY)
    broker.close(600, after=-HOUR, reason="SL", profit=-5.0)
    broker.wait(0)

    answer = broker.watch(*on(600, event), accept_preexisting=True)

    assert (answer["status"], answer["position_ticket"], answer["profit"], broker.passed) == (status, 600, -5.0, 0.0)


def test_the_end_of_a_position_that_was_closed_in_parts_covers_them_all(broker):
    broker.position(600, opened=-DAY)
    broker.close(600, after=-HOUR, volume=0.4, price=1.2, profit=40.0)
    broker.close(600, after=-60, price=1.3, reason="TP", profit=120.0)
    broker.wait(0)

    answer = broker.watch(*on(600, "position_closed"), accept_preexisting=True)

    assert (answer["status"], answer["event"]) == ("already_satisfied", "position_closed")
    assert (answer["closed_volume"], answer["price"], answer["profit"], answer["reason"]) == (1.0, 1.26, 160.0, "take_profit")


@pytest.mark.parametrize("event", ["order_created", "order_cancelled", "pending_near_fill"])
def test_an_order_has_no_position_to_ask_for(broker, event):
    """It was accepted, but never matched."""
    broker.order(700)

    answer = broker.watch({"type": event, "position_ticket": 700, **({"distance": 0.001} if "near" in event else {})})

    assert (answer["error_code"], broker.passed) == ("wait_event_invalid_watch_spec", 0.0)
    assert f"{event} takes order_ticket, not position_ticket." in answer["error"]


@pytest.mark.parametrize("events", [["sl_hit"], ["sl_hit", "position_reduced"]])
@pytest.mark.parametrize("reason, told", [("CLIENT", "client"), ("TP", "take_profit")])
def test_a_wait_ends_when_the_position_is_closed_in_another_way(broker, events, reason, told):
    """A wait for the stop went on for 41 s after the target had closed the position."""
    broker.position(600)
    broker.close(600, after=5, reason=reason)

    answer = broker.watch(*on(600, *events))

    assert (answer["error_code"], answer["reason"], broker.passed) == ("wait_event_position_ended", told, 5.0)
    assert answer["error"].endswith("so there will be no sl_hit.")


@pytest.mark.parametrize("scope", [{"symbol": "EURUSD"}, {"symbol": None, "symbols": ["EURUSD", "GBPUSD"]}])
def test_a_ticket_counts_whatever_symbol_the_wait_has(broker, scope):
    """The symbol of the wait is that of its candle and quote. With another one, the stop never matched."""
    for name in ("GBPUSD", "USDJPY"):
        broker.add(name)
    broker.position(600, symbol="USDJPY")
    broker.close(600, after=5, reason="SL")

    answer = broker.watch(*on(600, "sl_hit"), **scope)

    assert (answer["event"], answer["symbol"], broker.passed) == ("sl_hit", "USDJPY", 5.0)


@pytest.mark.parametrize("ago", [2.0, 3 * HOUR])
@pytest.mark.parametrize("name", ["position_ticket", "order_ticket"])
def test_a_wait_for_a_position_that_is_open_already_says_so_at_once(broker, ago, name):
    """The order was filled right before the call, and the wait ran to its end without a word."""
    broker.order(700, placed=-ago - 60)
    broker.fill(700, after=-ago)
    broker.wait(0)

    answer = broker.watch({"type": "position_opened", name: 700})

    assert (answer["error_code"], answer["state"], broker.passed) == ("wait_event_order_ended", "filled", 0.0)
    assert answer["error"] == f"Order 700 was filled at {broker.time(-ago)}, before this wait began."
    assert broker.watch({"type": "position_opened", name: 700}, accept_preexisting=True)["status"] == "already_satisfied"


def test_a_position_that_opens_but_does_not_fit_ends_the_wait(broker):
    broker.order(700, "BUY_LIMIT")
    broker.fill(700, after=5)

    answer = broker.watch({"type": "position_opened", "order_ticket": 700, "side": "sell"})

    assert broker.passed == 5.0
    assert answer["error"] == f"Order 700 was filled at {broker.time(5)}, so there will be no position_opened."


@pytest.mark.parametrize("part", [0, 1])
@pytest.mark.parametrize("event", ["position_closed", "sl_hit"])
def test_the_number_of_an_order_that_has_closed_the_position_finds_its_end(broker, part, event):
    """trade_close names that order. It never matched."""
    broker.position(600)
    broker.close(600, after=-60, volume=0.4, price=1.2, profit=40.0)
    broker.close(600, after=-30, price=1.3, profit=120.0)
    broker.wait(0)
    closing = [order.ticket for order in broker.old_orders]

    answer = broker.watch({"type": event, "order_ticket": closing[part]})

    assert (answer["error_code"], answer["position_ticket"], broker.passed) == ("wait_event_position_ended", 600, 0.0)
    assert (answer["event_time_utc"], answer["price"], answer["profit"]) == (broker.time(-30), 1.26, 160.0)


def test_a_position_that_does_not_fit_is_not_said_to_be_closed_before(broker):
    broker.position(600)
    broker.close(600, after=5, reason="SL")

    answer = broker.watch(*on(600, "sl_hit", side="sell"))

    assert answer["error"] == f"Position 600 was closed at {broker.time(5)} (stop_loss), so there will be no sl_hit."


def test_a_partial_close_does_not_end_the_position(broker):
    broker.position(600)
    broker.close(600, after=5, volume=0.4)
    broker.close(600, after=9, reason="SL")

    assert broker.watch(*on(600, "sl_hit"))["event"] == "sl_hit"
    assert broker.passed == 9.0


def test_the_wait_goes_on_while_another_watcher_can_still_see_something(broker):
    broker.position(600)
    broker.position(601)
    broker.close(600, after=-60)
    broker.wait(0)
    broker.close(601, after=5)

    assert broker.watch(*on(600, "position_closed"), *on(601, "position_closed"))["position_ticket"] == 601


@pytest.mark.parametrize("watcher", [
    *on(12_345, *POSITION_EVENTS), *on(12_345, "stop_threat", distance=0.001),
    *on(12_345, "order_filled", "order_cancelled", "order_created"), *on(12_345, "pending_near_fill", distance=0.001),
])
@pytest.mark.parametrize("accept", [True, False])
def test_a_number_that_never_was_is_refused_at_once(broker, watcher, accept):
    broker.position(600)
    broker.order(700)

    answer = broker.watch(watcher, "position_closed", accept_preexisting=accept)

    assert (answer["error_code"], broker.passed) == ("ticket_not_found", 0.0)
    assert "12345" in answer["error"]


@pytest.mark.parametrize("state", ["STARTED", "PLACED"])
def test_a_market_order_of_a_slow_broker_is_no_unknown_number(broker, state):
    """trade_place says order_queued then, and names the order. A wait for its fill must not call it unknown, because the
    order would be sent again."""
    broker.carries_out = 9.0
    broker.trade(701, after=5, state=getattr(broker, f"ORDER_STATE_{state}"))
    broker.wait(0)

    answer = broker.watch(*on(701, "order_filled"))

    assert (answer["event"], answer["order_ticket"], broker.passed) == ("order_filled", 701, 5.0)


def test_a_number_that_never_was_is_refused_as_soon_as_the_terminal_answers(broker):
    broker.fail("positions_get", 4)

    answer = broker.watch(*on(12_345, "sl_hit"))

    assert answer["error_code"] == "ticket_not_found"
    assert 0.0 < broker.passed <= 2.0


@pytest.mark.parametrize("ago", [2.0, 3 * HOUR, 40 * DAY])
@pytest.mark.parametrize("event, state, words", [
    ("order_filled", "FILLED", "was filled at {}, before this wait began"),
    ("order_cancelled", "FILLED", "was filled at {}, so there will be no order_cancelled"),
    ("pending_near_fill", "FILLED", "was filled at {}, so there will be no pending_near_fill"),
    ("order_cancelled", "CANCELED", "was cancelled at {}, before this wait began"),
    ("order_cancelled", "EXPIRED", "has expired at {}, before this wait began"),
    ("order_filled", "EXPIRED", "has expired at {}, so there will be no order_filled"),
])
@pytest.mark.parametrize("still_open", [True, False])
def test_a_wait_for_an_order_that_has_ended_says_so_however_long_ago(broker, ago, event, state, words, still_open):
    """After ten minutes, nobody knew any more that the order had been filled."""
    broker.order(700, placed=-ago - HOUR)
    if state == "FILLED":
        broker.fill(700, after=-ago)
        if not still_open:
            broker.close(700, after=-ago + 1)
    else:
        broker.finish(700, after=-ago, state=state)
    broker.wait(0)

    answer = broker.watch(*on(700, event, **({"distance": 0.001} if "near" in event else {})))

    assert (answer["error_code"], answer["order_ticket"], broker.passed) == ("wait_event_order_ended", 700, 0.0)
    assert answer["error"] == f"Order 700 {words.format(broker.time(-ago))}."


def test_an_old_fill_counts_on_demand(broker):
    broker.order(700, volume=0.3, price=1.09)
    broker.fill(700, after=-3 * HOUR)
    broker.wait(0)

    answer = broker.watch(*on(700, "order_filled"), accept_preexisting=True)

    assert (answer["status"], answer["event"], broker.passed) == ("already_satisfied", "order_filled", 0.0)
    assert (answer["price"], answer["volume"], answer["position_ticket"]) == (1.09, 0.3, 700)


@pytest.mark.parametrize("name", ["position_ticket", "order_ticket"])
@pytest.mark.parametrize("event, passed", [("position_opened", 5.0), ("position_reduced", 7.0), ("position_closed", 9.0), ("sl_hit", 9.0)])
def test_the_position_of_an_order_that_still_waits_can_be_named_before_it_is_there(broker, name, event, passed):
    """Its number is that of the order. As order_ticket it was accepted, but never matched."""
    broker.order(700, sl=1.08)
    broker.order(701, sl=1.08)
    for ticket, at in ((701, 1), (700, 5)):
        broker.fill(ticket, after=at)
        broker.close(ticket, after=at + 2, volume=0.4)
        broker.close(ticket, after=at + 4, reason="SL")

    answer = broker.watch({"type": event, name: 700})

    assert (answer["event"], answer["position_ticket"], broker.passed) == (event, 700, passed)


def test_the_stop_of_a_position_can_be_watched_by_its_order(broker):
    broker.position(600, sl=1.0999)
    broker.position(601, sl=1.0998)

    answer = broker.watch({"type": "stop_threat", "order_ticket": 600, "distance": 0.001}, symbol=None)

    assert (answer["event"], answer["position_ticket"]) == ("stop_threat", 600)


def test_an_order_that_will_close_a_position_can_be_named(broker):
    """On a netting account a pending order closes a position, which has another number."""
    broker.position(600)
    broker.order(700, "SELL_LIMIT", price=1.2)
    broker.fill(700, after=5, entry="OUT", position=600)
    broker.happen(5, broker.positions.clear)

    answer = broker.watch({"type": "position_closed", "order_ticket": 700})

    assert (answer["event"], answer["position_ticket"]) == ("position_closed", 600)


def test_the_position_of_an_order_that_is_cancelled_never_comes(broker):
    broker.order(700)
    broker.finish(700, after=5)

    answer = broker.watch(*on(700, "position_opened"))

    assert (answer["error_code"], broker.passed) == ("wait_event_order_ended", 5.0)
    assert answer["error"] == f"Order 700 was cancelled at {broker.time(5)}, so there will be no position_opened."


@pytest.mark.parametrize("read", ["positions_get", "history_deals_get", "history_orders_get"])
def test_what_nobody_could_read_is_not_called_gone(broker, read):
    broker.position(600)
    broker.close(600, after=-60)
    broker.wait(0)
    broker.fail(read, 3)

    answer = broker.watch(*on(600, "sl_hit"))

    assert answer["error_code"] == "wait_event_position_ended"
    assert 0.0 < broker.passed <= 2.0


def test_a_position_that_is_closed_while_the_first_look_fails_is_news(broker):
    broker.position(600)
    broker.fail("positions_get", 4)
    broker.close(600, after=1.2, reason="SL")

    assert broker.watch(*on(600, "position_closed"))["event"] == "position_closed"


def test_an_earlier_partial_close_does_not_count_as_a_part_of_the_next_one(broker):
    """On a netting account, an order closes a part of a position that has another number."""
    broker.position(600)
    broker.order(700, "SELL_LIMIT", volume=0.4, price=1.2)
    broker.fill(700, after=-60, entry="OUT", position=600)
    broker.wait(0)
    broker.positions[:] = [broker.positions[0]._replace(volume=0.6)]
    broker.close(600, after=5, volume=0.1, price=1.3, profit=30.0)

    answer = broker.watch({"type": "position_reduced"}, *on(700, "order_cancelled"))

    assert (answer["closed_volume"], answer["remaining_volume"], answer["price"], answer["profit"]) == (0.1, 0.5, 1.3, 30.0)
