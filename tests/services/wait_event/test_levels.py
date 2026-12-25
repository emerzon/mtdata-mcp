"""Waits for a price that touches or breaks a level, or enters a zone."""

import numpy as np
import pytest

LEVEL = 1.0850


def touch(**fields) -> dict:
    return {"type": "price_touch_level", "level": LEVEL, "price_source": "bid", **fields}


def breaks(**fields) -> dict:
    return {"type": "price_break_level", "level": LEVEL, "price_source": "bid", **fields}


def zone(**fields) -> dict:
    return {"type": "price_enter_zone", "lower": 1.0850, "upper": 1.0860, "price_source": "bid", **fields}


@pytest.mark.parametrize("prices, direction, seen", [
    ({0: 1.0840, 5: 1.0850}, "up", 5.0),
    ({0: 1.0840, 5: 1.0860}, "up", 5.0),  # it jumps over the level
    ({0: 1.0840, 5: 1.0850}, "down", None),
    ({0: 1.0860, 5: 1.0850}, "down", 5.0),
    ({0: 1.0860, 5: 1.0840}, "either", 5.0),
    ({0: 1.0860, 5: 1.0840}, "up", None),
    ({0: 1.0840, 5: 1.0849}, "either", None),
])
def test_a_level_is_touched_from_below_or_from_above(broker, prices, direction, seen):
    broker.path("EURUSD", prices)

    answer = broker.watch(touch(direction=direction), seconds=10)

    assert (broker.passed if answer["success"] else None) == seen


def test_a_touch_counts_as_soon_as_the_price_is_within_the_tolerance(broker):
    broker.path("EURUSD", {0: 1.0840, 5: 1.08485})
    assert broker.watch(touch(tolerance=0.0002))["success"]
    assert broker.passed == 5.0


def test_a_touch_between_two_looks_is_seen(broker):
    broker.tape("EURUSD", [-1, 4.6, 4.7, 4.8], [1.0840, 1.0841, 1.0851, 1.0842])
    assert broker.watch(touch())["event"] == "price_touch_level"
    assert broker.passed == 5.0


def test_a_touch_from_before_the_wait_is_not_new(broker):
    broker.path("EURUSD", {-60: 1.0840, -10: 1.0851, -5: 1.0840})
    assert broker.watch(touch(), seconds=10)["error_code"] == "wait_event_timeout"


@pytest.mark.parametrize("prices, direction, confirm, seen", [
    ({0: 1.0840, 5: 1.0850}, "up", 1, 5.0),
    ({0: 1.0840, 5: 1.0850, 6: 1.0840}, "up", 2, None),
    ({0: 1.0840, 5: 1.0851}, "up", 3, 7.0),
    ({0: 1.0860, 5: 1.0849}, "down", 2, 6.0),
    ({0: 1.0860, 5: 1.0849}, "up", 1, None),
    ({-60: 1.0840, -2: 1.0851}, "up", 5, None),  # the first two of the five ticks came before the wait
])
def test_a_break_needs_so_many_ticks_beyond_the_level(broker, prices, direction, confirm, seen):
    broker.path("EURUSD", prices)

    answer = broker.watch(breaks(direction=direction, confirm_ticks=confirm), seconds=10)

    assert (broker.passed if answer["success"] else None) == seen


@pytest.mark.parametrize("prices, direction, seen", [
    ({0: 1.0840, 5: 1.0855}, "up", 5.0),
    ({0: 1.0870, 5: 1.0855}, "down", 5.0),
    ({0: 1.0840, 5: 1.0880}, "up", 5.0),  # it jumps over the zone
    ({0: 1.0840, 5: 1.0855}, "down", None),
    ({0: 1.0855, 5: 1.0856}, "either", None),  # it was there already
])
def test_a_zone_is_entered_from_outside(broker, prices, direction, seen):
    broker.path("EURUSD", prices)

    answer = broker.watch(zone(direction=direction), seconds=10)

    assert (broker.passed if answer["success"] else None) == seen


@pytest.mark.parametrize("watcher", [touch(), breaks(), zone()])
def test_a_crossing_of_the_last_minute_counts_on_demand(broker, watcher):
    broker.path("EURUSD", {-60: 1.0840, -10: 1.0855})

    answer = broker.watch(watcher, accept_preexisting=True)

    assert (answer["status"], broker.passed) == ("already_satisfied", 0.0)


def test_the_last_quote_counts_even_if_the_history_of_ticks_lags_behind(broker):
    """MetaTrader keeps both. An order would be filled at the quote."""
    broker.path("EURUSD", {0: 1.0840, 5: 1.0855})
    history = broker.copy_ticks_range
    broker.copy_ticks_range = lambda name, start, end, flags: history(name, start, end, flags)[:-4]

    assert broker.watch(touch())["success"]
    assert broker.passed == 5.0


def test_the_quote_and_the_history_together_make_no_crossing_of_their_own(broker):
    """The price rises from below to above the level. Only a wrong order of the ticks would make it fall."""
    broker.path("EURUSD", {0: 1.0840, 5: 1.0855})
    history = broker.copy_ticks_range
    broker.copy_ticks_range = lambda name, start, end, flags: history(name, start, end, flags)[:-4]

    assert not broker.watch(touch(direction="down"), seconds=15)["success"]


def test_a_quote_with_an_ask_below_the_bid_is_no_price(broker):
    broker.path("EURUSD", {0: 1.0840})
    tape = broker.tapes["EURUSD"]
    tape["bid"][tape["time_msc"] == round((broker.start + 5) * 1000)] = 1.0855

    assert not broker.watch(touch(), seconds=10)["success"]


def test_a_basket_watches_the_level_of_the_named_symbol(broker):
    broker.path("EURUSD", {0: 1.0855})
    broker.path("GBPUSD", {0: 1.0840, 5: 1.0855})

    answer = broker.watch(touch(symbol="GBPUSD"), symbol=None, symbols=["EURUSD", "GBPUSD"])

    assert (answer["symbol"], broker.passed) == ("GBPUSD", 5.0)


def test_random_walks_give_the_first_crossing(broker):
    """Compare with a plain search through all ticks."""
    draw = np.random.default_rng(1)
    for _ in range(20):
        broker.start = broker.now
        seconds = np.sort(draw.uniform(-30, 25, 200))
        prices = np.round(LEVEL + np.cumsum(draw.normal(0, 3e-5, 200)) - 1e-4, 5)
        broker.tape("EURUSD", seconds, prices)
        at = np.round(broker.tapes["EURUSD"]["time_msc"] / 1000 - broker.start, 3)
        crossings = at[1:][((prices[:-1] < LEVEL) & (prices[1:] >= LEVEL)) & (at[1:] > 0)]

        answer = broker.watch(touch(direction="up"), seconds=25)

        assert answer["success"] is bool(len(crossings))
        if len(crossings):
            assert 0 <= broker.passed - crossings[0] <= 0.5
