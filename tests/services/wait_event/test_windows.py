"""Waits for unusual movement: the last minutes or ticks compared with the time before."""

from statistics import median

import numpy as np
import pytest
from pydantic import ValidationError

from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.data.wait_events import ticks as store
from mtdata.core.data.wait_events.market import amounts, movements
from mtdata.services.data_service import tick_array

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


def test_equal_trades_of_one_millisecond_all_count_but_a_quote_that_is_there_twice_does_not(broker):
    """One large order against many equal ones makes several equal trades. They were counted as one."""
    seconds = np.r_[np.arange(-900.0, 5), [5.0] * 10, 6.0]
    broker.tape("EURUSD", seconds, 1.1, volume=1, flags=24)
    trades = broker.watch({"type": "volume_spike", "threshold_value": 1.1, **MINUTE}, seconds=10)
    assert trades["success"] and trades["current_window_volume"] == 69

    broker.start = broker.now
    broker.tape("EURUSD", seconds, 1.1)
    assert broker.watch({"type": "tick_count_spike", "threshold_value": 1.1, **MINUTE}, seconds=10)["status"] == "timeout"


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


def _spec(event: str, **fields):
    needed = {"threshold_mode": "ratio_to_baseline", "threshold_value": 0.5 if event == "tick_count_drought" else 2.0}
    watcher = {"type": event, "symbol": "EURUSD", **needed, **fields}
    return WaitEventRequest(max_wait_seconds=1, watch_for=[watcher]).watch_for[0]


def _plain(event: str, ticks: list[dict], now: float, window: dict, baseline: dict) -> list[float]:
    """Cut the list of ticks into windows and measure each of them, the present one last."""
    size, before = window["value"], baseline["value"]
    if window["kind"] == "ticks":
        ends = (*range(len(ticks) - before, len(ticks) - size + 1), len(ticks))
        parts = [(ticks[:end - size], ticks[end - size:end]) for end in ends]
    else:
        edges = [now - size * 60 * number for number in range(int(before / size) + 1, -1, -1)]
        parts = [
            ([tick for tick in ticks if tick["time"] <= first], [tick for tick in ticks if first < tick["time"] <= last])
            for first, last in zip(edges, edges[1:])
        ]
    sizes = []
    for older, inside in parts:
        if event == "tick_count_spike":
            sizes.append(len(inside))
        elif event == "volume_spike":
            sizes.append(sum(tick["volume"] for tick in inside if tick["flags"] & 8))
        elif not inside:
            sizes.append(float("nan"))
        elif event == "spread_spike":
            sizes.append(max(tick["ask"] - tick["bid"] for tick in inside))
        else:
            middle = [(tick["bid"] + tick["ask"]) / 2 for tick in [*older[-1:], *inside]]
            change = middle[-1] - middle[0] if event == "price_change" else max(middle) - min(middle)
            sizes.append(change / middle[0] * 100)
    return sizes


HALF_MINUTES = {"window": {"kind": "minutes", "value": 0.5}, "baseline_window": {"kind": "minutes", "value": 3.75}}


@pytest.mark.parametrize("event, windows", [
    ("tick_count_spike", MINUTE), ("tick_count_spike", HALF_MINUTES), *(
        (event, windows) for event in ("price_change", "range_expansion", "spread_spike", "volume_spike")
        for windows in (MINUTE, HALF_MINUTES, TICKS)
    ),
])
def test_windows_are_measured_like_by_hand(event, windows):
    """Many ticks lie exactly on an edge, some at the same time, and some windows are empty."""
    draw = np.random.default_rng(5)
    now = 1_800_000_000.0
    for _ in range(20):
        seconds = np.sort(draw.choice(np.arange(-900, 1, 5), 60))
        seconds = seconds[(seconds < -400) | (seconds > -300)]
        bids = 1.1 + np.cumsum(draw.normal(0, 1e-4, len(seconds)))
        ticks = [
            {"time": now + second, "bid": bid, "ask": bid + spread, "volume": volume, "flags": flags}
            for second, bid, spread, volume, flags in zip(
                seconds.tolist(), bids, draw.integers(0, 5, len(seconds)) * 1e-5, draw.integers(1, 9, len(seconds)).tolist(),
                draw.choice([6, 24], len(seconds)).tolist(),
            )
        ]
        spec, rows = _spec(event, **windows), tick_array(ticks)
        counts = event in ("tick_count_spike", "volume_spike")
        measured = amounts(spec, rows, now)[1] if counts else movements(spec, rows, now)

        np.testing.assert_allclose(measured, _plain(event, ticks, now, **{
            "window": windows["window"], "baseline": windows["baseline_window"],
        }), atol=1e-10)


def paused(broker, since: float) -> None:
    """No quote for a while, and then one that is a percent higher."""
    seconds = np.r_[np.arange(since - 3_600, since), np.arange(5.0, 60)]
    broker.tape("EURUSD", seconds, np.where(seconds < 0, 1.1 + 1e-5 * np.sin(seconds), 1.111))


@pytest.mark.parametrize("minutes", [1, 5, 15])
def test_a_jump_after_a_pause_is_a_move(broker, minutes):
    """It was measured from the first tick after the pause, so that nobody saw it: every opening gap was missed."""
    paused(broker, since=-200_000)

    answer = broker.watch({
        "type": "price_change", "threshold_mode": "fixed_pct", "threshold_value": 0.5,
        "window": {"kind": "minutes", "value": minutes},
    })

    assert answer["current_change_pct"] == pytest.approx(1.0, abs=0.01) and 5 <= broker.passed <= 5.5


@pytest.mark.parametrize("event", ["price_change", "range_expansion"])
def test_a_jump_after_a_pause_is_compared_with_the_moves_before_it(broker, event):
    paused(broker, since=-400)

    answer = broker.watch({"type": event, **RATIO, "threshold_value": 10})

    assert answer["success"] and answer["ratio"] > 100 and 5 <= broker.passed <= 5.5


@pytest.mark.parametrize("hours", [1, 8, 30])
def test_a_long_time_of_comparison_is_loaded_at_the_start(broker, hours):
    """With more than four hours the watcher saw nothing at all, and the wait ended as if nothing had happened."""
    broker.tape("EURUSD", np.r_[np.arange(-120_000.0, 0, 20), np.arange(0.0, 90, 2)], 1.1)

    answer = broker.watch({
        "type": "tick_count_spike", **RATIO, "threshold_value": 2, "baseline_window": {"kind": "minutes", "value": 60 * hours},
    }, seconds=90)

    assert answer["success"] and answer["baseline_window"]["value"] == 60 * hours
    assert (answer["baseline_median_window_volume"], broker.passed) == (15, 32.0)


@pytest.mark.parametrize("window, baseline", [
    ({"kind": "minutes", "value": 60}, 720.0), ({"kind": "minutes", "value": 5}, 60.0), ({"kind": "ticks", "value": 50}, 600.0),
])
def test_twelve_windows_are_compared_unless_told_otherwise(broker, window, baseline):
    """It was always an hour, so that a window of an hour or of 50 ticks was refused."""
    broker.path("EURUSD", {0: 1.1, 5: 1.2}, first=-50_000)

    answer = broker.watch({"type": "range_expansion", "threshold_value": 1.5, "window": window}, accept_preexisting=True)

    assert answer["success"] is False  # A price that never moves has no usual range.
    seconds = np.arange(-50_000.0, 60)
    broker.start = broker.now
    broker.tape("EURUSD", seconds, 1.1 + 1e-4 * np.sin(seconds) + 0.01 * (seconds >= 5))
    answer = broker.watch({"type": "range_expansion", "threshold_value": 5, "window": window})
    assert answer["window"] == window and answer["baseline_window"] == {**window, "value": baseline}


@pytest.mark.parametrize("watcher, words", [
    ({"type": "price_change", "threshold_value": 0.1}, "threshold_mode"),
    ({"type": "price_change", **RATIO, "threshold_value": 0.1}, "must be above 1"),
    ({"type": "volume_spike", "threshold_value": 1}, "must be above 1"),
    ({"type": "tick_count_drought", "threshold_value": 1}, "must be below 1"),
    ({"type": "tick_count_drought", "threshold_mode": "zscore"}, "needs a threshold_value"),
    ({"type": "volume_spike", "threshold_mode": "fixed_pct", "threshold_value": 2}, "ratio_to_baseline"),
    ({"type": "spread_spike"}, "threshold_value"),
    ({"type": "spread_spike", "threshold_value": 0}, "greater than 0"),
    ({"type": "spread_spike", "threshold_value": 2, "baseline_window": {"kind": "ticks", "value": 60}}, "both be in minutes"),
    ({"type": "spread_spike", "threshold_value": 2, "baseline_window": {"kind": "minutes", "value": 5}}, "longer than window"),
    ({"type": "spread_spike", "threshold_mode": "zscore", "threshold_value": 2,
      "baseline_window": {"kind": "minutes", "value": 9}}, "twice as long"),
    ({"type": "spread_spike", "threshold_value": 2, "window": {"kind": "ticks", "value": 40_000}}, "at most 500,000"),
])
def test_a_threshold_that_would_not_mean_what_it_says_is_refused(watcher, words):
    """0.1 without a mode meant a tenth of the usual move, which is true nearly all the time."""
    with pytest.raises(ValidationError, match=words):
        WaitEventRequest(symbol="EURUSD", max_wait_seconds=1, watch_for=[watcher])


def test_a_drought_is_half_the_usual_number_of_ticks_unless_told_otherwise():
    assert _spec("tick_count_drought").threshold_value == 0.5
    assert WaitEventRequest(max_wait_seconds=1, watch_for=[{"type": "tick_count_drought"}]).watch_for[0].threshold_value == 0.5
    assert _spec("tick_count_drought", threshold_mode="zscore", threshold_value=2).threshold_value == 2


def test_the_window_and_the_time_before_are_measured_with_one_volume():
    """Real volume came only once, ordinary volume with each trade."""
    ticks = [{"time": 1000 + number, "flags": 24, "volume": 1, "volume_real": 0} for number in range(20)]
    source, volumes = amounts(_spec("volume_spike", **TICKS), tick_array(ticks), 1019)
    assert source == "volume" and set(volumes) == {5}

    ticks[3]["volume_real"] = float("nan")
    ticks[4]["volume_real"] = 7
    source, volumes = amounts(_spec("volume_spike", **TICKS), tick_array(ticks), 1019)
    assert source == "volume_real" and volumes.tolist()[-1] == 0 and max(volumes) == 7


def test_minutes_without_a_tick_count_as_quiet_ones(broker):
    """Three of twelve minutes had ticks. So the last one without any is as usual."""
    broker.add("GBPUSD")
    broker.tape("EURUSD", [-700, -500, -300, -90], 1.1)

    answer = broker.watch({"type": "tick_count_drought", "threshold_value": 0.5, **MINUTE}, seconds=10, accept_preexisting=True)

    assert answer["status"] == "timeout"


@pytest.mark.parametrize("start, passed", [(-600, 0.0), (-450, 52.0)])
def test_more_ticks_than_a_wait_can_keep_end_it_with_a_way_out(broker, monkeypatch, start, passed):
    monkeypatch.setattr(store, "WAIT_EVENT_MAX_TICKS", 500)
    broker.tape("EURUSD", np.arange(start, 200.0), 1.1)

    answer = broker.watch({"type": "tick_count_spike", "threshold_value": 2, **MINUTE}, seconds=100)

    assert (answer["error_code"], broker.passed) == ("wait_event_tick_retention_cap", pytest.approx(passed, abs=2))
    assert "more than 500 ticks" in answer["error"] and "shorter window" in answer["error"]


def test_a_terminal_that_searches_too_long_for_old_ticks_is_named(broker):
    broker.path("EURUSD", {0: 1.1})
    read = broker.copy_ticks_range

    def slow(name, start, end, flags):
        rows = read(name, start, end, flags)
        broker.wait(0.0 if len(rows) else 4.0)
        return rows

    broker.copy_ticks_range = slow

    answer = broker.watch({
        "type": "tick_count_spike", "threshold_value": 2, "baseline_window": {"kind": "minutes", "value": 480},
    }, seconds=100)

    assert answer["error_code"] == "wait_event_read_failed"
    assert "takes too long" in answer["error"] and "shorter window" in answer["error"]
    assert broker.passed < 30


def test_small_prices_keep_their_digits(broker):
    broker.add("SHIBUSD", digits=8, point=1e-8)
    seconds = np.arange(-900.0, 60.0)
    broker.tape("SHIBUSD", seconds, 1.2345e-5, spread=np.where(seconds >= 5, 9e-8, 1e-8))

    answer = broker.watch({"type": "spread_spike", "threshold_value": 4, **MINUTE}, symbol="SHIBUSD")

    assert answer["baseline_median_window_max_spread"] == pytest.approx(1e-8, rel=1e-6)
    assert answer["ratio"] == 9


def test_the_usual_value_is_the_median_of_the_windows_before(broker):
    broker.path("EURUSD", {0: 1.1})
    broker.tape("EURUSD", np.r_[-790.0, -730, -725, np.arange(-660, 0, 20), np.arange(0.5, 60)], 1.1)

    answer = broker.watch({"type": "tick_count_spike", "threshold_value": 4, **MINUTE})

    assert answer["baseline_median_window_volume"] == median([1, 2, *[3] * 11])
    assert answer["current_window_volume"] == 4 * 3
