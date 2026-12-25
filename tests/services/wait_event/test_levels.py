"""Waits for a price that touches or breaks a level, or enters a zone."""

import numpy as np
import pytest
from scipy.signal import lfilter

from tests.services.wait_event._broker import Broker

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


@pytest.mark.parametrize("level, tolerance, price", [
    (1.1, 0.0003, 1.0997), (156.432, 0.01, 156.442), (1.1, 0.00005, 1.10005), (1.0852, 0.00005, 1.08515),
])
@pytest.mark.parametrize("event", ["price_touch_level", "price_break_level"])
def test_the_edge_of_the_tolerance_belongs_to_it(broker, event, level, tolerance, price):
    """1.1 - 0.0003 is 1.0997000000000001 for a computer."""
    away = 10 * tolerance * (1 if (price > level) is (event == "price_touch_level") else -1)
    broker.path("EURUSD", {0: level + away, 5: price})

    answer = broker.watch({"type": event, "level": level, "tolerance": tolerance}, seconds=10)

    assert (answer["price"], broker.passed) == (price, 5.0)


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


def test_a_crossing_from_before_the_wait_is_not_new_when_the_history_tells_it_late(broker):
    broker.path("EURUSD", {-60: 1.0840, -3: 1.0855})
    history = broker.copy_ticks_range
    broker.copy_ticks_range = lambda name, start, end, flags: history(name, start, end, flags)[:-5]

    assert broker.watch(touch(), seconds=10)["error_code"] == "wait_event_timeout"


@pytest.mark.parametrize("crossing, seen", [(-0.2, None), (0.2, 0.5)])
def test_a_wait_that_starts_within_a_second_knows_what_came_before(broker, crossing, seen):
    broker.tape("EURUSD", [-0.9, crossing], [1.0840, 1.0855])

    answer = broker.watch(touch(), seconds=5)

    assert (broker.passed if answer["success"] else None) == seen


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


@pytest.mark.parametrize("tolerance", [0.0, 0.00001, 0.0001, 0.0002])
def test_a_price_that_rises_point_by_point_breaks_a_level_with_a_tolerance(broker, tolerance):
    """The tick before the break had to be below the tolerance and the next one above it. Normal prices move in between."""
    seconds = np.arange(-60.0, 60.0)
    broker.tape("EURUSD", seconds, 1.0848 + 1e-5 * np.maximum(seconds, 0))

    answer = broker.watch(breaks(direction="up", tolerance=tolerance), seconds=59)

    assert answer["price"] == pytest.approx(LEVEL + tolerance)
    assert broker.passed == pytest.approx(20 + tolerance * 1e5)


@pytest.mark.parametrize("before, prices, seen", [
    (1.0855, {0: 1.0850, 10: 1.0855}, None),  # broken before the wait, and it never came back
    (1.0855, {0: 1.0850, 5: 1.0840, 10: 1.0855}, 10.0),
    (1.0840, {0: 1.0850, 10: 1.0855}, 10.0),
    (1.0849, {0: 1.0849, 10: 1.0855}, 10.0),  # within the tolerance all the time, but below the level
    (1.0850, {0: 1.0850, 10: 1.0855}, 10.0),
    (1.0851, {0: 1.0851, 10: 1.0855}, None),
])
def test_a_level_breaks_again_only_after_the_price_was_back(broker, before, prices, seen):
    broker.path("EURUSD", {-600: before, **prices})

    answer = broker.watch(breaks(direction="up", tolerance=0.0002), seconds=20)

    assert (broker.passed if answer["success"] else None) == seen


@pytest.mark.parametrize("pause", [0.0, 50.0, 120.0, 300.0])
@pytest.mark.parametrize("watcher", [touch(), breaks(confirm_ticks=3), zone(upper=1.0851)])
def test_a_crossing_is_seen_however_late_the_next_look_comes(broker, pause, watcher):
    """Another tool can block the terminal, or the computer sleeps. Only the last minute of ticks was looked at then."""
    broker.path("EURUSD", {0: 1.0840, 20: 1.0851, 30: 1.0840})
    select, pauses = broker.symbol_info_tick, iter([pause])
    broker.symbol_info_tick = lambda name: (broker.wait(next(pauses, 0.0) if broker.passed >= 5 else 0.0), select(name))[1]

    answer = broker.watch(watcher, seconds=600)

    assert answer["status"] == "matched"
    assert answer["event_time_utc"] == broker.time(22 if "confirm_ticks" in watcher else 20)


@pytest.mark.parametrize("watcher, price, status", [
    (touch(tolerance=0.0002), 1.0851, "already_satisfied"),
    (touch(tolerance=0.0002), 1.0853, "timeout"),
    (zone(), 1.0855, "already_satisfied"),
    (zone(), 1.0861, "timeout"),
    (breaks(direction="up"), 1.0855, "already_satisfied"),
    (breaks(direction="up", confirm_ticks=5), 1.0855, "already_satisfied"),
    (breaks(direction="down"), 1.0855, "timeout"),
    (breaks(direction="down"), 1.0845, "already_satisfied"),
    (breaks(), 1.0855, "timeout"),  # beyond in which direction?
])
def test_a_price_that_has_been_there_for_minutes_counts_on_demand(broker, watcher, price, status):
    """Only crossings of the last minute were found, not the state itself."""
    broker.path("EURUSD", {0: price})
    assert broker.watch(watcher, seconds=5, accept_preexisting=True)["status"] == status
    broker.start = broker.now
    assert broker.watch(watcher, seconds=5)["status"] == "timeout"


@pytest.mark.parametrize("chart_mode, source", [(0, "bid"), (1, "last")])
def test_a_level_is_compared_with_the_price_that_the_candles_are_made_of(broker, chart_mode, source):
    """Levels come from charts. The middle reaches a support half a spread later than the bid."""
    broker.add("TEST", path="Other", chart_mode=chart_mode)
    seconds = np.arange(-60.0, 60.0)
    values = np.where(seconds >= 5, 1.0849, 1.0855)
    broker.tape("TEST", seconds, values if source == "bid" else 1.07, last=values if source == "last" else 0.0, spread=0.01)

    answer = broker.watch({"type": "price_touch_level", "level": LEVEL}, symbol="TEST")

    assert (answer["price_source"], answer["price"], broker.passed) == (source, 1.0849, 5.0)


@pytest.mark.parametrize("source", ["auto", "bid", "ask", "mid"])
def test_a_quote_with_a_spread_of_zero_is_a_price(broker, source):
    """Accounts with raw spreads have them in most minutes, and they were left out."""
    seconds = np.arange(-60.0, 60.0)
    spike = seconds == 5
    broker.tape("EURUSD", seconds, np.where(spike, 1.0851, 1.0840), spread=np.where(spike, 0.0, 1e-4))

    assert broker.watch(touch(price_source=source))["price"] == 1.0851


@pytest.mark.parametrize("pc_error", [-8.0, 0.0, 8.0])
def test_a_wrong_pc_clock_delays_no_alarm(monkeypatch, pc_error):
    broker = Broker(pc_error=pc_error).install(monkeypatch)
    broker.path("EURUSD", {0: 1.0840, 5: 1.0855})

    answer = broker.watch(touch())

    assert answer["event_time_utc"] == broker.time(5)
    assert broker.passed <= 5.5


def test_a_jump_at_the_opening_is_measured_from_the_last_price_before_it(broker):
    """There has been no quote for hours. The first one is beyond the level."""
    broker.tape("EURUSD", [-40_000.0, *np.arange(5.0, 60.0)], [1.0840] + [1.0870] * 55)
    assert broker.watch(touch())["event_time_utc"] == broker.time(5)


def test_a_quiet_market_costs_two_short_calls_for_each_look(broker):
    """It was nine, twice a second, for hours. One asks for the price and one for the time, in 0.01 ms each."""
    broker.path("EURUSD", {0: 1.0840}, every=5.0)
    broker.watch(touch(), seconds=60)

    reads = broker.reads
    assert reads["symbol_info_tick"] <= 260  # 121 looks, and some at the start
    assert reads["copy_ticks_range"] <= 16  # one for each of the twelve ticks
    assert reads["symbol_select"] + reads["symbol_info"] + reads["terminal_info"] <= 30


def test_small_prices_keep_their_digits(broker):
    broker.add("PEPEUSD", path="Crypto", digits=10, point=1e-10)
    broker.tape("PEPEUSD", [-1.0, 5.0], [0.0, 0.0])
    broker.tapes["PEPEUSD"]["bid"] = [1.2340e-6, 1.2351e-6]
    broker.tapes["PEPEUSD"]["ask"] = 1.24e-6

    assert broker.watch({"type": "price_touch_level", "level": 1.235e-6}, symbol="PEPEUSD")["price"] == 1.2351e-6


def test_a_basket_watches_the_level_of_the_named_symbol(broker):
    broker.path("EURUSD", {0: 1.0855})
    broker.path("GBPUSD", {0: 1.0840, 5: 1.0855})

    answer = broker.watch(touch(symbol="GBPUSD"), symbol=None, symbols=["EURUSD", "GBPUSD"])

    assert (answer["symbol"], broker.passed) == ("GBPUSD", 5.0)


def _first_break(at, prices, tolerance: float, confirm: int) -> float | None:
    """The plain rule: from below the tolerance, then so many ticks in a row above it, all of them after the start."""
    armed, run = False, 0
    for second, price in zip(at, prices):
        if price < LEVEL - tolerance:
            armed, run = True, 0
        elif price < LEVEL + tolerance:
            run = 0
        elif second <= 0:
            armed = False
        else:
            run += armed
        if armed and run >= confirm:
            return second
    return None


@pytest.mark.parametrize("watcher, tolerance, confirm", [
    (touch(direction="up"), 0.0, 1), (breaks(direction="up"), 0.0, 1), (breaks(direction="up", confirm_ticks=3), 0.0, 3),
    (breaks(direction="up", tolerance=5e-5), 5e-5, 1), (breaks(direction="up", tolerance=5e-5, confirm_ticks=2), 5e-5, 2),
])
def test_prices_that_swing_around_a_level_give_the_first_crossing(broker, watcher, tolerance, confirm):
    """Compare with a plain search through all ticks."""
    draw = np.random.default_rng(1)
    found = 0
    for _ in range(15):
        broker.start = broker.now
        seconds = np.sort(draw.uniform(-30, 25, 200))
        prices = np.round(LEVEL - 1.2e-4 + lfilter([1], [1, -0.9], draw.normal(0, 4e-5, 200)), 5)
        broker.tape("EURUSD", seconds, prices)
        at = np.round(broker.tapes["EURUSD"]["time_msc"] / 1000 - broker.start, 3)
        expected = _first_break(at, prices, tolerance, confirm)

        answer = broker.watch(watcher, seconds=25)

        assert answer["success"] is (expected is not None)
        if expected is not None:
            found += 1
            assert 0 <= broker.passed - expected <= 0.5
    assert 3 <= found < 15


@pytest.mark.parametrize("watcher", [
    touch(price_source="last"), zone(price_source="last"),
    {"type": "price_change", "threshold_mode": "fixed_pct", "threshold_value": 1.0, "price_source": "last"},
    {"type": "stop_threat", "distance": 0.1, "price_source": "last"},
])
@pytest.mark.parametrize("accept", [True, False])
def test_a_price_that_the_market_does_not_have_is_refused(broker, watcher, accept):
    """Most brokers have no last prices. The wait ran to its end, although the bid was at the level."""
    broker.path("EURUSD", {0: 1.0850})
    broker.position(600, sl=1.0849)

    answer = broker.watch(watcher, accept_preexisting=accept)

    assert (answer["error_code"], broker.passed) == ("wait_event_invalid_watch_spec", 0.0)
    assert answer["error"] == "EURUSD has no last prices. Use bid, ask, mid or auto as price_source."


@pytest.mark.parametrize("source", ["volume", "volume_real"])
def test_a_volume_that_the_market_does_not_have_is_refused(broker, source):
    broker.path("EURUSD", {0: 1.0850})

    answer = broker.watch({"type": "volume_spike", "source": source, "threshold_value": 2})

    assert (answer["error_code"], broker.passed) == ("wait_event_invalid_watch_spec", 0.0)
    assert answer["error"] == "EURUSD has no traded volume. Use tick_count or auto as source."


def test_a_market_that_has_only_no_trades_at_present_is_not_refused(broker):
    """Quotes repeat the last trade of an exchange."""
    broker.path("EURUSD", {0: 1.0850}, last=60.0)
    broker.tapes["EURUSD"]["last"] = 1.0849

    for watcher in (touch(level=1.2, price_source="last"), {"type": "volume_spike", "source": "volume", "threshold_value": 2}):
        assert broker.watch(watcher, seconds=5)["error_code"] == "wait_event_timeout"
