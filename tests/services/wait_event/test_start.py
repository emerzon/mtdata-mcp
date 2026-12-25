"""When a wait begins: what happened right before the call is known already, and what happens right after it is news."""

import numpy as np
import pytest

from tests.services.wait_event._broker import Broker

TOUCH = {"type": "price_touch_level", "level": 1.0850}
CHANGES = {
    "position_closed": lambda broker, at: broker.close(600, after=at),
    "sl_hit": lambda broker, at: broker.close(600, after=at, reason="SL"),
    "position_reduced": lambda broker, at: broker.close(600, after=at, volume=0.4),
    "position_opened": lambda broker, at: broker.trade(701, after=at),
    "order_filled": lambda broker, at: broker.fill(700, after=at),
    "order_cancelled": lambda broker, at: broker.finish(700, after=at),
    "order_created": lambda broker, at: broker.happen(at, lambda: broker.order(702, placed=at)),
}


@pytest.fixture(params=[-2.7, 0.0, 1.5])
def broker(request, monkeypatch):
    """The PC clock of the demo tests was 2.7 s slow. Quotes come at any fraction of a second."""
    broker = Broker("2026-03-18 12:00:00.9", pc_error=request.param)
    broker.path("EURUSD", {-600: 1.0840}, every=0.37)
    broker.position(600)
    broker.order(700)
    return broker.install(monkeypatch)


@pytest.mark.parametrize("event", CHANGES)
@pytest.mark.parametrize("at, told", [(-0.3, False), (-0.02, False), (0.13, True)])
def test_only_what_happens_after_the_call_is_news(broker, event, at, told):
    """The present was up to 1.1 s behind the broker, so a wait told what had happened that long before it."""
    CHANGES[event](broker, at)
    broker.wait(0)

    answer = broker.watch(event, seconds=5)

    assert answer["success"] is told
    if told:
        assert answer["event_time_utc"] == broker.time(at, "milliseconds")


@pytest.mark.parametrize("at, told", [(-0.3, False), (-0.02, False), (0.13, True)])
def test_only_a_price_that_comes_after_the_call_is_news(broker, at, told):
    broker.tape("EURUSD", [-1.4, -0.5, at], [1.0840, 1.0841, 1.0851])

    answer = broker.watch(TOUCH, seconds=5)

    assert answer["success"] is told


def test_the_next_wait_does_not_tell_the_same_event_again(broker):
    """Agents wait again at once after an answer."""
    broker.close(600, after=2.45, reason="SL")
    broker.path("EURUSD", {-600: 1.0840, 4.7: 1.0855}, every=0.37)

    assert broker.watch("sl_hit", TOUCH)["event"] == "sl_hit"
    assert broker.watch("sl_hit", TOUCH)["event"] == "price_touch_level"
    assert broker.watch("sl_hit", TOUCH, seconds=5)["error_code"] == "wait_event_timeout"


@pytest.mark.parametrize("event, change", [
    ("sl_hit", lambda broker: broker.close(600, after=1.4, reason="SL")),
    ("order_created", lambda broker: broker.happen(1.4, lambda: broker.order(702, placed=1.4))),
    (TOUCH, lambda broker: broker.path("EURUSD", {-600: 1.0840, 1.4: 1.0855, 1.8: 1.0840}, every=0.1)),
])
def test_what_happens_while_a_wait_is_prepared_is_news(broker, event, change):
    """MetaTrader can need seconds to show a symbol."""
    change(broker)
    select, delays = broker.symbol_select, iter([3.0])
    broker.symbol_select = lambda *args: (broker.wait(next(delays, 0.0)), select(*args))[1]

    assert broker.watch(event)["success"]
    assert broker.passed <= 3.6


def test_the_quotes_of_a_hidden_symbol_show_the_present_as_well(broker):
    """The others are quiet, so nothing else shows how late it is."""
    broker.tape("EURUSD", [-9.0, -4.0], 1.1)
    broker.tape("GBPUSD", [-1.4, -0.5, -0.3, -0.1, 0.8], [1.0840, 1.0841, 1.0851, 1.0852, 1.0853])
    broker.symbols["GBPUSD"].visible = False

    assert broker.watch(TOUCH, symbol="GBPUSD", seconds=5)["error_code"] == "wait_event_timeout"


def test_prices_from_before_the_call_do_not_count_however_long_the_start_takes(broker):
    """The price came to the level right before the call, and goes on to change."""
    seconds = np.arange(-600.0, 60.0, 0.1)
    broker.tape("EURUSD", seconds, np.where(seconds < -0.25, 1.0840, 1.0851 + 1e-5 * (seconds.astype(int) % 2)))
    select, delays = broker.symbol_select, iter([3.0])
    broker.symbol_select = lambda *args: (broker.wait(next(delays, 0.0)), select(*args))[1]

    assert broker.watch(TOUCH, seconds=8)["error_code"] == "wait_event_timeout"
