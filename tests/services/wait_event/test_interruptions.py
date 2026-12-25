"""Waits while MetaTrader fails, comes back, or answers late, and the last moment of a wait."""

import pytest

from mtdata.core.data.requests import WaitEventRequest

TOUCH = {"type": "price_touch_level", "level": 1.0850, "price_source": "bid"}
READS = ("copy_ticks_range", "positions_get", "history_deals_get")


@pytest.fixture
def broker(broker):
    broker.path("EURUSD", {0: 1.0840, 30: 1.0860, 31: 1.0840})
    broker.position(600)
    return broker


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("event", ["sl_hit", "price_touch_level"])
@pytest.mark.parametrize("after", [0.0, 25.0])
def test_a_failure_of_a_few_seconds_loses_nothing(broker, read, event, after):
    """A single failed read ended a wait that had been running for hours."""
    broker.fail(read, 15, after=after)
    broker.close(600, after=after + 3, reason="SL")
    broker.path("EURUSD", {0: 1.0840, after + 3: 1.0860, after + 4: 1.0840})

    answer = broker.watch(*{"sl_hit": ("sl_hit", {**TOUCH, "level": 1.2}), "price_touch_level": (TOUCH, "sl_hit")}[event])

    assert answer["event"] == event
    assert broker.passed == pytest.approx(after + 7.5, abs=0.6)


def test_a_terminal_that_was_closed_and_started_again_loses_nothing(broker):
    initialize, terminal_info = broker.initialize, broker.terminal_info
    broker.initialize = lambda *_args, **_kwargs: not 5 <= broker.passed < 12 and initialize()
    broker.terminal_info = lambda: None if 5 <= broker.passed < 12 else terminal_info()
    broker.fail("positions_get", 1, after=5)
    broker.close(600, after=8, reason="SL")

    assert (broker.watch("sl_hit")["event"], broker.passed) == ("sl_hit", 12.0)


@pytest.mark.parametrize("old_quote, seen", [(False, 8.0), (True, 10.0)])
def test_a_symbol_that_another_program_hides_is_shown_again(broker, old_quote, seen):
    """Tools hide a symbol when they are done with it. Then MetaTrader has no quote of it any more, or always the same."""
    broker.path("EURUSD", {0: 1.0840, 8: 1.0855})
    read, told = broker.symbol_info_tick, [None]
    broker.symbol_info_tick = lambda name: told.append(read(name) or (told[-1] if old_quote else None)) or told[-1]
    broker.happen(3, lambda: broker.symbol_select("EURUSD", False))

    answer = broker.watch(TOUCH)

    assert (answer["status"], broker.passed) == ("matched", seen)
    assert answer["event_time_utc"] == broker.time(8)


def test_an_event_that_is_read_right_before_a_failure_is_not_forgotten(broker):
    """The deals come first and the ticks after them. If the ticks fail, the deals must still count at the next look."""
    broker.close(600, after=4.9, reason="SL")
    broker.fail("copy_ticks_range", 1, after=5.0)

    assert broker.watch("sl_hit", TOUCH)["event"] == "sl_hit"
    assert broker.passed == 5.5


@pytest.mark.parametrize("read", READS)
def test_after_ten_seconds_of_failures_nobody_knows_what_has_happened(broker, read):
    broker.fail(read, 10_000, after=5.0)

    answer = broker.watch("sl_hit", TOUCH, seconds=300)

    assert broker.passed <= 30.0
    assert (answer["status"], answer["error_code"]) == ("error", "wait_event_read_failed")
    assert answer["last_look_utc"] >= broker.time(4)
    assert answer["last_look_utc"] in answer["remediation"]


def test_the_failure_is_named(broker):
    broker.fail("positions_get", 10_000, after=5.0)
    assert "did not return the positions" in broker.watch("sl_hit", seconds=60)["error"]


@pytest.mark.parametrize("touched, seen", [(9.55, True), (9.99, True), (10.05, False)])
def test_a_wait_looks_once_more_at_its_end(broker, touched, seen):
    """What came in the last half second was never told."""
    broker.tape("EURUSD", [-1.0, touched], [1.0840, 1.0855])

    answer = broker.watch(TOUCH, seconds=10)

    assert (answer["success"], broker.passed) == (seen, 10.0)


def test_a_wait_of_no_time_still_looks_at_what_is_there(broker):
    answer = broker.watch({"type": "position_opened"}, seconds=0, accept_preexisting=True)
    assert (answer["status"], answer["position_ticket"], broker.passed) == ("already_satisfied", 600, 0.0)


def test_a_late_end_fails_only_after_a_good_look(broker):
    """The terminal fails in the last seconds. The stop was hit before."""
    broker.close(600, after=8.0, reason="SL")
    broker.fail("positions_get", 8, after=7.5)

    assert broker.watch("sl_hit", seconds=10)["event"] == "sl_hit"


def test_looking_costs_few_calls_while_nothing_happens(broker):
    broker.watch("sl_hit", seconds=60)
    assert broker.reads["positions_get"] <= 125
    assert broker.reads["terminal_info"] <= 15


def test_waits_for_a_time_have_a_limit_and_those_for_a_candle_have_none():
    """A client that has gone away holds one of 16 places until its wait ends."""
    with pytest.raises(ValueError, match="less than or equal to 86400"):
        WaitEventRequest(max_wait_seconds=86_401)
    WaitEventRequest(max_wait_seconds=86_400)
    WaitEventRequest(timeframe="MN1")
