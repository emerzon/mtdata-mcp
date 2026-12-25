"""target=all_exposure: whatever happens while it runs, the answer must not say that the account is flat if it is not."""

import pytest

from tests.trading._broker import BUY, SELL, Broker, close, place

EVERYTHING = {"target": "all_exposure", "close_all": True, "confirm_close_all": True}


def wait_for(broker, order_type="SELL_STOP", price=1.095, volume=0.3, **order):
    """Place a pending order, and forget how it got there."""
    stop = {"SELL_STOP": 1.11, "BUY_LIMIT": 1.08}[order_type]
    ticket = place(order_type=order_type, price=price, volume=volume, stop_loss=stop, **order)["order"]
    broker.sent.clear()
    return ticket


def filled_before(broker, ticket, number):
    """The order is filled right before the request with this number arrives."""
    def meanwhile(_request):
        if len(broker.sent) == number and any(row.ticket == ticket for row in broker.orders):
            broker.fill(ticket)
        return broker.execute(_request)

    broker.replies = [meanwhile] * 10


@pytest.mark.parametrize("scope", [{"close_all": True}, {"symbol": "EURUSD"}, {"magic": 234000}])
@pytest.mark.parametrize("number", [1, 2, 3, 4])
def test_an_order_that_is_filled_while_everything_is_closed_does_not_stay_open(broker, number, scope):
    """The orders came last, so the new position stayed open, and the answer was success=true."""
    for _ in range(3):
        broker.open(BUY, 0.1)
    filled_before(broker, wait_for(broker), number)
    answer = close(target="all_exposure", confirm_close_all=True, **scope)
    assert answer["success"] is True, answer
    assert not broker.book and not broker.orders


def test_an_order_that_the_broker_is_just_filling_is_closed_as_a_position(broker):
    """A real broker needs 0.3 s for a fill, and refuses to cancel the order in this time. Its position stayed open."""
    broker.open(BUY, 0.1)
    broker.fill(wait_for(broker), takes=0.3)
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["closed_count"], answer["cancelled_count"]) == (True, 2, 0), answer
    assert not broker.book and not broker.orders


@pytest.mark.parametrize("what", ["position", "order"])
def test_what_another_program_opens_in_the_meantime_has_to_go_as_well(broker, what):
    broker.open(BUY, 0.1)

    def meanwhile(request):
        done = broker.execute(request)
        if what == "position":
            broker.open(SELL, 0.2, magic=777)
        else:
            broker.orders.append(late._replace(ticket=4711))
        return done

    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)
    (late,) = broker.orders
    broker.replies = [broker.execute, meanwhile]
    answer = close(**EVERYTHING)
    assert answer["success"] is True and not broker.book and not broker.orders
    assert (answer["closed_count"], answer["cancelled_count"]) == ((2, 1) if what == "position" else (1, 2))


def test_waiting_orders_are_cancelled_first(broker):
    broker.open(BUY, 0.1)
    wait_for(broker)
    answer = close(**EVERYTHING)
    assert [request["action"] for request in broker.sent] == [broker.TRADE_ACTION_REMOVE, broker.TRADE_ACTION_DEAL]
    assert (answer["success"], answer["closed_count"], answer["cancelled_count"]) == (True, 1, 1)


def test_an_order_that_cannot_be_cancelled_is_no_success(broker):
    broker.open(BUY, 0.1)
    ticket = wait_for(broker)
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["pending_orders_left"]) == (False, [ticket])
    assert (answer["closed_count"], answer["partial_failure"]) == (1, True) and not broker.book


def test_a_position_that_cannot_be_closed_is_no_success(broker):
    ticket = broker.open(BUY, 0.1)
    wait_for(broker)
    broker.replies = [broker.execute, broker.TRADE_RETCODE_MARKET_CLOSED]
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["positions_left"], answer["cancelled_count"]) == (False, [ticket], 1)
    assert str(ticket) in answer["error"]


def test_nothing_done_is_no_partial_failure(broker):
    """partial_failure was true, although both closes were refused and no order was waiting."""
    for _ in range(2):
        broker.open(BUY, 0.1)
    broker.replies = [broker.TRADE_RETCODE_MARKET_CLOSED] * 2
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["partial_failure"], answer["closed_count"]) == (False, False, 0)


def test_the_side_limits_the_positions_and_not_the_orders(broker):
    broker.open(BUY, 0.1)
    broker.open(SELL, 0.2)
    wait_for(broker, "BUY_LIMIT", 1.09)
    answer = close(target="all_exposure", symbol="EURUSD", side="BUY", confirm_close_all=True)
    assert answer["success"] is True, answer
    assert broker.book == [("SELL", 0.2, 0.0, 0.0)] and not broker.orders


def test_an_order_that_is_filled_on_the_other_side_is_mentioned(broker):
    """side=BUY leaves a new short position alone, and nothing said that there is one."""
    broker.open(BUY, 0.1)
    ticket = wait_for(broker)
    filled_before(broker, ticket, 1)
    answer = close(target="all_exposure", symbol="EURUSD", side="BUY", confirm_close_all=True)
    assert answer["success"] is True and [row.ticket for row in broker.positions] == [ticket]
    assert f"position {ticket} (SELL 0.3 EURUSD) is open" in str(answer["warnings"])


def test_other_symbols_and_strategies_stay_as_they_are(monkeypatch):
    broker = Broker().add().add("GBPUSD", price=1.25).install(monkeypatch)
    broker.open(BUY, 0.1, magic=1)
    broker.open(BUY, 0.2, magic=2)
    broker.open(BUY, 0.3, 1.25, symbol="GBPUSD", magic=1)
    assert close(target="all_exposure", symbol="EURUSD", magic=1, confirm_close_all=True)["success"] is True
    assert [volume for _side, volume, _sl, _tp in broker.book] == [0.2, 0.3]


def test_positions_are_closed_also_if_the_orders_cannot_be_read(broker, monkeypatch):
    """Nothing at all was closed, although only the list of the orders was missing."""
    broker.open(BUY, 0.1)
    monkeypatch.setattr(broker, "orders_get", lambda **_filters: None)
    answer = close(**EVERYTHING)
    assert not broker.book and answer["closed_count"] == 1
    assert (answer["success"], answer["error_code"]) == (False, "orders_snapshot_unavailable")


def test_many_orders_do_not_use_up_the_time_for_the_positions(broker):
    """With a broker that limits the rate, the cancels took all the waiting time, and no position was closed."""
    for _ in range(4):
        broker.open(BUY, 0.1)
    for _ in range(80):
        place(order_type="BUY_LIMIT", price=1.09, volume=0.01, require_stop_loss=False)
    times = []

    def at_most_two_in_half_a_second(_request):
        times[:] = [time for time in times if time > broker.now - 0.5]
        if len(times) >= 2:
            return broker.TRADE_RETCODE_TOO_MANY_REQUESTS
        times.append(broker.now)
        return 0

    broker.refuses = at_most_two_in_half_a_second
    start, answer = broker.now, close(**EVERYTHING)
    assert broker.orders and not broker.book and answer["closed_count"] == 4
    assert answer["success"] is False and broker.now - start < 35


def test_a_list_that_stays_behind_is_named_as_the_reason(broker):
    """'Not all is gone' stood there, although the broker had confirmed every close."""
    ticket, broker.lag = broker.open(BUY, 0.1), 60.0
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["closed_positions"][0]["result"]) == (False, "closed")
    assert answer["error"] == f"The terminal still lists position {ticket}."


def test_an_account_that_cannot_be_read_afterwards_is_not_called_flat(broker, monkeypatch):
    broker.open(BUY, 0.1)
    broker.on_send = lambda _request: monkeypatch.setattr(broker, "positions_get", lambda **_filters: None)
    answer = close(**EVERYTHING)
    assert answer["success"] is False and answer["order_sent"] is True
    assert "could not be read" in answer["error"]


def test_cancelled_orders_are_named_also_if_the_positions_make_no_sense(broker):
    """The answer said that nothing had been sent."""
    place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)
    for _ in range(2):
        broker.open(BUY, 0.1, ticket=7)
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["order_sent"], answer["cancelled_count"]) == (False, True, 1)
    assert "duplicate target tickets" in answer["error"] and not broker.orders


def test_a_flat_account_needs_no_requests(broker):
    answer = close(**EVERYTHING)
    assert (answer["success"], answer["no_action"], broker.sent) == (True, True, [])
