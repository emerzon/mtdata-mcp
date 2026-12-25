"""Waits for unusual movement: the last minutes or ticks compared with the time before."""

import numpy as np
import pytest

MINUTE = {"window": {"kind": "minutes", "value": 1}, "baseline_window": {"kind": "minutes", "value": 12}}
TICKS = {"window": {"kind": "ticks", "value": 5}, "baseline_window": {"kind": "ticks", "value": 20}}
RATIO = {"threshold_mode": "ratio_to_baseline"}


def wobble(broker, *, jump=0.0, at=5.0, spread=1e-4, **fields):
    """A price that goes up and down by a pip, and moves by ``jump`` once."""
    seconds = np.arange(-900.0, 60.0)
    prices = 1.1 + 1e-4 * np.sin(seconds) + jump * (seconds >= at)
    broker.tape("EURUSD", seconds, prices, spread=spread, **fields)


def test_a_move_of_so_many_percent_ends_the_wait(broker):
    wobble(broker, jump=0.0055)
    fixed = {"type": "price_change", "threshold_mode": "fixed_pct", "threshold_value": 0.4}

    assert broker.watch({**fixed, "direction": "down"}, seconds=20)["error_code"] == "wait_event_timeout"
    broker.now = broker.start
    answer = broker.watch({**fixed, "direction": "up"})

    assert (answer["event"], broker.passed) == ("price_change", 5.0)


@pytest.mark.parametrize("windows", [MINUTE, TICKS])
@pytest.mark.parametrize("event", ["price_change", "range_expansion"])
def test_a_move_that_is_large_for_this_symbol_ends_the_wait(broker, event, windows):
    wobble(broker, jump=0.003)

    answer = broker.watch({"type": event, **RATIO, "threshold_value": 10, **windows})

    assert (answer["event"], broker.passed) == (event, 5.0)
    assert answer["ratio"] > 10


def test_what_was_unusual_already_counts_only_after_it_was_usual_again(broker):
    """The jump from before the start leaves the window after 5 ticks. A second one comes later."""
    seconds = np.arange(-900.0, 60.0)
    broker.tape("EURUSD", seconds, 1.1 + 1e-4 * np.sin(seconds) + 0.003 * (seconds >= -2) + 0.003 * (seconds >= 15))
    watcher = {"type": "price_change", **RATIO, "threshold_value": 10, **TICKS}

    assert broker.watch(watcher)["success"]
    assert broker.passed == 15.0

    broker.now = broker.start
    answer = broker.watch(watcher, accept_preexisting=True)
    assert (answer["status"], broker.passed) == ("already_satisfied", 0.0)


def test_a_wider_spread_ends_the_wait(broker):
    seconds = np.arange(-900.0, 60.0)
    wobble(broker, spread=np.where(seconds >= 5, 5e-4, 1e-4))

    answer = broker.watch({"type": "spread_spike", **RATIO, "threshold_value": 4, **MINUTE})

    assert (answer["ratio"], broker.passed) == (5.0, 5.0)


def test_more_ticks_than_usual_end_the_wait(broker):
    """One tick in ten seconds, then one per second: 12 instead of 6 in a minute are there after seven seconds."""
    broker.tape("EURUSD", np.r_[np.arange(-895.0, 0, 10), np.arange(0.5, 60)], 1.1)

    answer = broker.watch({"type": "tick_count_spike", **RATIO, "threshold_value": 2, **MINUTE})

    assert (answer["ratio"], broker.passed) == (2.0, 6.5)


@pytest.mark.parametrize("flags, volume, source", [
    (24, {"volume": 1}, "volume"), (24, {"volume_real": 1.0}, "volume_real"), (6, {}, "tick_count"),
])
def test_a_volume_spike_takes_the_traded_volume_if_there_is_any(broker, flags, volume, source):
    """Without trades, the number of ticks is all there is."""
    seconds = np.r_[np.arange(-895.0, 0, 10), np.arange(0.5, 60)]
    broker.tape("EURUSD", seconds, 1.1, flags=flags, **{name: np.full(len(seconds), 2 * size) for name, size in volume.items()})

    answer = broker.watch({"type": "volume_spike", **RATIO, "threshold_value": 2, **MINUTE})

    assert (answer["volume_source"], answer["ratio"], broker.passed) == (source, 2.0, 6.5)


def test_quotes_that_only_repeat_the_last_trade_add_no_volume(broker):
    """MetaTrader copies price and volume of the last trade into every later quote."""
    seconds = np.arange(-900.0, 60.0)
    trades = (seconds % 10 == 0) & (seconds < 5)
    broker.tape("EURUSD", seconds, 1.1, volume=5, flags=np.where(trades, 24, 6))

    answer = broker.watch({"type": "volume_spike", "source": "volume", **RATIO, "threshold_value": 1.5, **MINUTE}, seconds=20)

    assert answer["error_code"] == "wait_event_timeout"


def test_silence_ends_the_wait_for_a_quiet_market(broker):
    """No tick needs to arrive for that: 30 instead of 60 in a minute are left half a minute after the last one."""
    broker.add("GBPUSD")
    broker.tape("EURUSD", np.arange(-900.0, 1.0), 1.1)

    answer = broker.watch({"type": "tick_count_drought", "threshold_value": 0.5, **MINUTE}, seconds=60)

    assert (answer["event"], broker.passed) == ("tick_count_drought", 30.0)


def test_a_market_without_any_tick_is_not_quieter_than_usual(broker):
    broker.add("GBPUSD")
    broker.tape("EURUSD", [], [])

    answer = broker.watch({"type": "tick_count_drought", "threshold_value": 0.5, **MINUTE}, seconds=10)

    assert answer["error_code"] == "wait_event_timeout"


def test_a_z_score_compares_with_the_usual_scatter(broker):
    draw = np.random.default_rng(3)
    seconds = np.sort(draw.uniform(-900, 0, 900))
    broker.tape("EURUSD", np.r_[seconds, np.arange(0.2, 60, 0.2)], 1.1)

    answer = broker.watch({"type": "tick_count_spike", "threshold_mode": "zscore", "threshold_value": 6, **MINUTE})

    assert answer["success"] and answer["zscore"] >= 6
    assert 5 < broker.passed < 20
