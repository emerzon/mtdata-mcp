"""The made-up broker behaves like the real one on whose demo account the same was tried in December 2026.

If a real broker is seen to do something else, correct the made-up one first. The tests of the tools then show what
is wrong with them.
"""

import pytest

from tests._terminal import utc
from tests.trading._broker import BUY, SELL, TEXTS, Broker

FILL = ("order", "deal", "volume", "price", "bid", "ask")
HELD, WAITING, SHORT, GONE = 1001, 1002, 1003, 4711
COMMON = {"symbol": "EURUSD", "magic": 5}
EMOJI = "\U0001f600"


def deal(side=BUY, volume=0.1, **more):
    return {"action": 1, "volume": volume, "type": side, "price": 1.1, "type_filling": 1, **COMMON, **more}


def wait_for(price=1.09, kind=2, **more):
    return {"action": 5, "volume": 0.1, "type": kind, "price": price, "type_filling": 2, **COMMON, **more}


def change(price=1.091, order=WAITING, **more):
    return {"action": 7, "order": order, "volume": 0.1, "type": 2, "price": price, **COMMON, **more}


def levels(sl=1.095, tp=0.0, position=HELD):
    return {"action": 6, "position": position, "symbol": "EURUSD", "sl": sl, "tp": tp}


def cancel(order=WAITING):
    return {"action": 8, "order": order}


@pytest.fixture
def broker(monkeypatch):
    """A long position of 0.3 lots, a BUY_LIMIT and a short position of 0.2 lots, all with a stop, at 1.1 / 1.1001."""
    broker = Broker().add(volume_min=0.05, volume_max=10.0, filling_mode=2).install(monkeypatch)
    broker.open(BUY, 0.3, sl=1.09, magic=7, comment="mine")
    broker.execute(wait_for(sl=1.08, comment="waits"))
    broker.open(SELL, 0.2, sl=1.11)
    return broker


# What happens while the request is on its way, or just before.
def falls(broker):
    broker.later(0.03, lambda: broker.quote(1.0949, 1.095))


def is_stopped(seconds):
    return lambda broker: broker.hit_stop(HELD, takes=seconds)


def is_filled(seconds):
    return lambda broker: broker.fill(WAITING, takes=seconds)


def closes(broker):
    broker.market_open = False


NOW = 1797955200  # 2026-12-22 16:00 on the broker's clock, when it is 14:00 UTC
SOON = {"type_time": 2, "expiration": NOW + 59}
# What is sent, what happens meanwhile, and the reply of the real broker: code, seconds, and fields that are not zero.
REPLIES = {
    "order": (deal(), None, 10009, 0.31, FILL),
    "order with an unknown filling mode": (deal(type_filling=9), None, 10013, 0, ()),
    "order below the smallest volume": (deal(volume=0.01), None, 10014, 0, ()),
    "order between two steps": (deal(volume=0.105), None, 10014, 0, ()),
    "order of nothing": (deal(volume=0.0), None, 10014, 0, ()),
    "order above the largest volume": (deal(volume=10.01), None, 10014, 0, ()),
    "order with a stop inside the spread": (deal(sl=1.10005), None, 10016, 0, ()),
    "order with a stop that the price overtakes": (deal(sl=1.095), falls, 10016, 0.06, ()),
    "order in a closed market": (deal(), closes, 10018, 0.06, ()),
    "order beyond the margin": (deal(volume=10.0), None, 10019, 0, ()),
    "order to fill or kill": (deal(type_filling=0), None, 10030, 0, ()),
    "close": (deal(SELL, 0.3, position=HELD), None, 10009, 0.31, FILL),
    "close of a position that is gone": (deal(SELL, position=GONE), None, 10013, 0, ()),
    "close of more than there is": (deal(SELL, 0.5, position=HELD), None, 10014, 0, ()),
    "close below the smallest volume": (deal(SELL, 0.03, position=HELD), None, 10014, 0, ()),
    "close while the stop is carried out": (deal(SELL, 0.3, position=HELD), is_stopped(0.3), 10029, 0.06, ()),
    "close when the stop was just carried out": (deal(SELL, 0.3, position=HELD), is_stopped(0.03), 10036, 0.06, ()),
    "close by": ({"action": 10, "position": HELD, "position_by": SHORT, "magic": 5}, None, 10009, 0.31, FILL),
    "levels": (levels(), None, 10009, 0.31, ()),
    "levels of a position that is gone": (levels(position=GONE), None, 10013, 0, ()),
    "levels on the wrong side": (levels(sl=1.2), None, 10016, 0, ()),
    "levels that the price overtakes": (levels(sl=1.099), falls, 10016, 0.06, ()),
    "levels that are there already": (levels(sl=1.09), None, 10025, 0, ()),
    "levels while the stop is carried out": (levels(sl=0.0), is_stopped(0.3), 10029, 0.06, ()),
    "levels when the stop was just carried out": (levels(sl=0.0), is_stopped(0.03), 10036, 0.06, ()),
    "waiting order": (wait_for(sl=1.08), None, 10009, 0.31, ("order", "volume")),
    "waiting order on the wrong side": (wait_for(1.1002), None, 10015, 0, ()),
    "waiting order that the price overtakes": (wait_for(1.0999), falls, 10015, 0.06, ()),
    "waiting order with a limit above its trigger": (wait_for(1.11, 6, stoplimit=1.111), None, 10015, 0, ()),
    "waiting order without its limit": (wait_for(1.11, 6), None, 10015, 0, ()),
    "waiting order with its stop above the limit": (wait_for(1.11, 6, stoplimit=1.105, sl=1.107), None, 10016, 0, ()),
    "waiting order that ends too soon": (wait_for(**SOON), None, 10022, 0.06, ()),
    "change": (change(), None, 10009, 0.31, ("order",)),
    "change of an order that is gone": (change(order=GONE), None, 10013, 0, ()),
    "change to the wrong side": (change(1.1002), None, 10015, 0, ()),
    "change to an end that is too soon": (change(**SOON), None, 10022, 0.06, ()),
    "change during the fill": (change(1.08), is_filled(0.3), 10029, 0.06, ()),
    "cancel": (cancel(), None, 10009, 0.06, ("order",)),
    "cancel of an order that is gone": (cancel(GONE), None, 10013, 0, ()),
    "cancel right after the fill": (cancel(), is_filled(0.03), 10013, 0.06, ()),
    "cancel during the fill": (cancel(), is_filled(0.3), 10029, 0.06, ()),
}


@pytest.mark.parametrize("name", REPLIES)
def test_replies_are_those_of_the_real_broker(broker, name):
    """Only fills have a price. A refusal takes no time and has no number if it comes from the terminal itself."""
    request, meanwhile, code, seconds, filled = REPLIES[name]
    if meanwhile:
        meanwhile(broker)
    start, broker.takes_time = broker.now, True
    reply = broker.order_send(request)
    assert (reply.retcode, reply.comment, reply.retcode_external) == (code, TEXTS[code], 0)
    assert tuple(field for field in FILL if getattr(reply, field)) == filled
    assert broker.now - start == pytest.approx(seconds, abs=1e-3)
    assert reply.request_id == (2 if seconds else 0)  # The waiting order of the fixture was the first one.


@pytest.mark.parametrize("request_, happens, code", [
    (deal(SELL, 0.3, position=HELD), is_stopped(0.0), 10036), (levels(1.08), is_stopped(0.3), 10029),
    (change(1.08), is_filled(0.0), 10013),
])
def test_a_stop_or_a_fill_can_overtake_a_request(broker, request_, happens, code):
    """The server needs 0.25 s to carry out what it has accepted. The real one refused new levels after that time."""
    broker.takes_time = True
    broker.later(0.2, lambda: happens(broker))
    reply = broker.order_send(request_)
    broker.wait(1)
    assert reply.retcode == code and len(broker.deals) == 1


@pytest.mark.parametrize("wrong, name", [
    ({"comment": "x" * 30}, "comment"), ({"comment": EMOJI * 15}, "comment"), ({"comment": None}, "comment"),
    ({"comment": 5}, "comment"), ({"price": 1}, "price"),
])
def test_the_package_itself_refuses_wrong_arguments(broker, wrong, name):
    assert broker.order_send(deal(**wrong)) is None and not broker.sent
    assert broker.last_error() == (-2, f'Invalid "{name}" argument')
    for comment in ("x" * 29, EMOJI * 14 + "x", "\u00dcml\u00e4ut [a] 100%\t\n"):
        broker.order_send(deal(comment=comment))
        assert broker.positions[-1].comment == comment


def test_the_price_and_the_deviation_of_a_market_order_do_not_count(broker):
    for more in ({"price": 0.0, "deviation": 0}, {"price": 9.9, "deviation": 2**63}):
        assert broker.order_send(deal(**more)).price == 1.1001
    with pytest.raises(SystemError):
        broker.order_send(deal(deviation=2**64))


# --- positions


def test_a_partial_close_changes_the_comment_and_nothing_else(broker):
    before = broker.positions[0]
    for volume, comment in ((0.05, "a part"), (0.05, "")):
        broker.wait(60)
        broker.order_send(deal(SELL, volume, position=HELD, comment=comment, magic=99))
        row = broker.positions[0]
        assert row.comment == comment and row.time_update == broker.now
        assert (row.magic, row.sl, row.time, row.identifier) == (before.magic, before.sl, before.time, before.identifier)


def test_what_stays_open_may_be_less_than_the_smallest_volume(broker):
    assert broker.order_send(deal(SELL, 0.27, position=HELD)).retcode == 10009
    assert broker.book[0] == ("BUY", 0.03, 1.09, 0.0)
    assert broker.order_send(deal(SELL, 0.03, position=HELD)).retcode == 10009
    assert [side for side, *_rest in broker.book] == ["SELL"]


@pytest.mark.parametrize("position, sl, tp, code", [
    (HELD, 1.1, 0.0, 10009), (HELD, 0.0, 1.1, 10016), (SHORT, 1.1001, 0.0, 10009), (SHORT, 0.0, 1.1001, 10016),
    (SHORT, 0.0, 1.10005, 10009),
])
def test_a_stop_may_lie_at_the_price_and_a_target_only_beyond_it(broker, position, sl, tp, code):
    changed = broker.positions[0].time_update
    broker.wait(60)
    assert broker.order_send(levels(sl, tp, position)).retcode == code
    assert all(row.time_update == changed for row in broker.positions)


def test_a_stop_is_listed_as_an_order_until_it_is_carried_out(broker):
    broker.hit_stop(HELD, takes=0.3)
    broker.wait(0.29)
    order = broker.orders_get()[-1]
    assert len(broker.positions_get()) == 2 and broker.symbol_info_tick("EURUSD").bid == 1.08999
    assert (order.type, order.state, order.position_id, order.reason) == (SELL, 0, HELD, 4)
    assert (order.price_open, order.volume_current, order.comment) == (1.09, 0.3, "[sl 1.09000]")
    assert broker.order_send(cancel(order.ticket)).retcode == 10013
    broker.wait(0.01)
    assert len(broker.positions_get()) == len(broker.orders_get()) == 1
    (exit_,) = broker.history_deals_get(position=HELD)
    assert (exit_.order, exit_.price, exit_.reason, exit_.magic) == (order.ticket, 1.08999, 4, 7)
    assert exit_.comment == order.comment
    past = broker.history_orders_get(ticket=order.ticket)[0]
    assert (past.state, past.price_open, past.time_done_msc - past.time_setup_msc) == (4, 1.09, 300)


def test_a_stop_and_a_target_are_filled_at_the_market(broker):
    broker.order_send(levels(1.09, 1.12))
    broker.hit_target(HELD)
    broker.hit_stop(SHORT, 1.1123)
    assert [(row.price, row.reason, row.comment) for row in broker.deals] == [
        (1.12001, 5, "[tp 1.12000]"), (1.1123, 4, "[sl 1.11000]"),
    ]


def test_two_positions_close_each_other_at_their_opening_prices(broker):
    broker.open(BUY, 0.3, 1.0998)
    broker.open(SELL, 0.1, 1.1005, comment="short")
    reply = broker.order_send({"action": 10, "position": 1004, "position_by": 1005, "magic": 9})
    assert (reply.volume, reply.price) == (0.1, 1.1005)
    assert [(row.position_id, row.type, row.price, row.profit) for row in broker.deals] == [
        (1004, SELL, 1.1005, 7.0), (1005, BUY, 1.0998, 0.0),
    ]
    text = "#1004 by #1005"
    assert {(row.entry, row.magic, row.comment) for row in broker.deals} == {(3, 9, text)}
    (order,) = broker.history_orders_get(ticket=reply.order)
    assert (order.type, order.position_id, order.position_by_id, order.comment) == (8, 1004, 1005, text)
    assert (broker.positions[-1].volume, broker.positions[-1].comment) == (0.2, "")


# --- waiting orders


@pytest.mark.parametrize("kind, price", [(2, 1.1001), (3, 1.1), (4, 1.1001), (5, 1.1)])
def test_a_price_exactly_at_the_market_is_fine(broker, kind, price):
    beyond = 1e-5 if kind in (2, 5) else -1e-5
    assert broker.order_send(wait_for(price, kind)).retcode == 10009
    assert broker.order_send(wait_for(round(price + beyond, 5), kind)).retcode == 10015
    assert broker.order_send(wait_for(round(price - beyond, 5), kind)).retcode == 10009


@pytest.mark.parametrize("kind, trigger, limit, becomes", [(6, 1.11, 1.105, 2), (7, 1.09, 1.095, 3)])
def test_a_triggered_stop_limit_order_is_a_limit_order_with_the_same_ticket(broker, kind, trigger, limit, becomes):
    ticket = broker.order_send(wait_for(trigger, kind, stoplimit=limit)).order
    broker.wait(60)
    broker.trigger(ticket)
    (row,) = broker.orders_get(ticket=ticket)
    assert (row.type, row.price_open, row.price_stoplimit) == (becomes, limit, 0.0)
    assert row.time_setup == broker.raw(broker.now)
    # A change that comes too late moves the limit to the old trigger, whatever type it names.
    assert broker.order_send(change(trigger, ticket, type=kind, stoplimit=limit)).retcode == 10009
    (row,) = broker.orders_get(ticket=ticket)
    assert (row.type, row.price_open) == (becomes, trigger)


@pytest.mark.parametrize("seconds, code", [(59, 10022), (61, 10009)])
def test_an_end_counts_as_the_full_minute_before_it(broker, seconds, code):
    broker.now = utc("2026-12-22 14:01") - seconds
    end = int(broker.raw(utc("2026-12-22 14:01")))
    reply = broker.order_send(wait_for(type_time=2, expiration=end + 45))
    assert reply.retcode == code
    if code == 10009:
        assert broker.orders_get(ticket=reply.order)[0].time_expiration == end
        broker.wait(30)  # An end that stays is not checked again.
        assert broker.order_send(change(order=reply.order, type_time=2, expiration=end)).retcode == 10009


@pytest.mark.parametrize("ends, shown, hours, comment", [
    ({"type_time": 2, "expiration": NOW + 3600}, NOW + 3600, 1, "expired [2026.12.22 17:00]"),
    # What ends with a day lists the start of that day.
    ({"type_time": 1}, NOW - 16 * 3600, 8, "expired [2026.12.23 00:00]"),
    ({"type_time": 3, "expiration": NOW}, NOW - 16 * 3600, 8, "expired [2026.12.23 00:00]"),
])
def test_an_order_expires_and_loses_its_comment(broker, ends, shown, hours, comment):
    ticket = broker.order_send(wait_for(comment="mine", **ends)).order
    assert broker.orders_get(ticket=ticket)[0].time_expiration == shown
    broker.wait(hours * 3600 - 1)
    assert broker.orders_get(ticket=ticket)
    broker.wait(1)
    (row,) = broker.history_orders_get(ticket=ticket)
    assert (row.state, row.comment, row.volume_current) == (6, comment, 0.1) and not broker.orders_get(ticket=ticket)


def test_a_day_that_is_over_is_no_end(broker):
    codes = [broker.order_send(wait_for(type_time=3, expiration=NOW - days * 86_400)).retcode for days in (0, 1)]
    assert codes == [10009, 10022]


@pytest.mark.parametrize("seconds, takes", [(100, 0.0), (119.9, 0.3)])
def test_an_order_that_is_filled_before_its_end_does_not_expire(broker, seconds, takes):
    """Nobody looks at the broker until both would have happened. While an order is being filled, its end does not count."""
    ticket = broker.order_send(wait_for(type_time=2, expiration=NOW + 120)).order
    broker.later(seconds, lambda: broker.fill(ticket, takes=takes))
    broker.wait(600)
    assert [row.state for row in broker.old_orders if row.ticket == ticket] == [4]
    assert broker.positions[-1].ticket == ticket and broker.positions[-1].time == broker.now - 600 + seconds + takes


def test_a_waiting_order_shows_the_price_of_the_market_until_it_ends(broker):
    """The ask for one that buys."""
    broker.quote(1.0949, 1.095)
    assert broker.orders_get(ticket=WAITING)[0].price_current == 1.095
    broker.order_send(cancel())
    broker.quote(1.1, 1.1001)
    (row,) = broker.history_orders_get(ticket=WAITING)
    assert (row.state, row.price_open, row.price_current, row.position_id) == (2, 1.09, 1.095, 0)


def test_all_lists_change_at_once_when_an_order_is_filled(broker):
    broker.fill(WAITING, 1.0899, takes=0.3)
    broker.wait(0.29)
    assert broker.orders_get(ticket=WAITING) and not broker.positions_get(ticket=WAITING)
    assert broker.symbol_info_tick("EURUSD").ask == 1.0899
    broker.wait(0.01)
    (position,), (order,) = broker.positions_get(ticket=WAITING), broker.history_orders_get(ticket=WAITING)
    assert (position.price_open, position.sl, position.magic, position.comment) == (1.0899, 1.08, 5, "waits")
    assert (order.state, order.volume_current, order.price_open, order.price_current) == (4, 0.0, 1.09, 1.0899)
    assert order.position_id == WAITING


# --- the history and the margin


def test_every_market_order_leaves_an_order_without_a_price(broker):
    broker.takes_time = True
    reply = broker.order_send(deal(sl=1.09, comment="mine"))
    (row,) = broker.history_orders_get(ticket=reply.order)
    assert (row.type, row.state, row.sl, row.reason, row.comment) == (BUY, 4, 1.09, 3, "mine")
    assert (row.price_open, row.price_current, row.position_id) == (0.0, 1.1001, reply.order)
    assert row.time_done_msc - row.time_setup_msc == 250


def test_only_volume_without_an_opposite_position_needs_margin(broker):
    """0.3 lots are bought and 0.2 sold. The check of the terminal says what an order leaves."""
    assert broker.account_info().margin == pytest.approx(110)
    for order, margin in ((deal(SELL), 0), (deal(), 220), (deal(SELL, 0.5), 440)):
        check = broker.order_check(order)
        assert (check.retcode, check.comment) == (0, "Done") and check.margin == pytest.approx(margin, abs=0.1)
        assert check.margin_free == pytest.approx(10_000 - check.margin)
    broker.order_send(deal(SELL))
    assert (broker.account_info().margin, broker.account_info().margin_level) == (0.0, 0.0)
    check = broker.order_check(deal(volume=10.0))
    assert (check.retcode, check.margin, check.margin_free, check.margin_level) == (10019, 0.0, 0.0, 0.0)
    broker.market_open = False
    assert broker.order_check(deal()).retcode == 0


# --- netting accounts, which nobody could try


def test_on_a_netting_account_a_close_of_too_much_turns_the_position_round(monkeypatch):
    """It is the worst that can happen, so the tools have to expect it."""
    broker = Broker(netting=True).add().install(monkeypatch)
    ticket = broker.open(BUY, 0.2)
    assert broker.order_send(deal(SELL, 0.3, position=ticket)).retcode == 10009
    assert broker.book == [("SELL", 0.1, 0.0, 0.0)]


@pytest.mark.parametrize("order, volumes", [(deal(BUY, 0.1), [0.1, 0.3]), (deal(SELL, 0.2), [0.2])])
def test_on_a_netting_account_a_stop_closes_what_is_open_by_then(monkeypatch, order, volumes):
    """Orders name no position there, so they can change or close it while its stop is being carried out."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.hit_stop(broker.open(BUY, 0.2, sl=1.09), takes=0.3)
    broker.order_send(order)
    broker.wait(0.3)
    assert not broker.book and not broker.orders and [row.volume for row in broker.deals] == volumes


# --- several programs


def test_others_can_act_between_two_calls_of_mtdata(broker):
    """The terminal serves one program at a time, so nobody else can act during a request."""
    broker.before_send = lambda _request: broker._change(HELD, volume=0.2)
    assert broker.order_send(deal(SELL, 0.3, position=HELD)).retcode == 10014
    assert broker.book[0][1] == 0.2


def test_with_a_lag_the_server_knows_more_than_the_terminal(broker):
    broker.lag = 0.5
    broker.order_send(deal(SELL, 0.3, position=HELD))
    assert [row.ticket for row in broker.positions_get()] == [HELD, SHORT]
    assert broker.order_send(deal(SELL, 0.3, position=HELD)).retcode == 10036
