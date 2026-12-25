from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.data.wait_events import market, ticks
from mtdata.core.data.wait_events.compile import compile_watchers


def test_fresh_unchanged_live_quote_can_replace_stale_history_for_alerts():
    quote = {"bid": 99, "ask": 100}
    state = {"TEST": {"ticks": [{"epoch": 10, **quote}], "observed_epoch": 1000}}
    ticks._reconcile_market_state_quotes(
        gateway=SimpleNamespace(symbol_info_tick=lambda _: {"time": 999, **quote}),
        market_state=state, market_specs=[{"symbol": "TEST", "type": "pending_near_fill"}],
        observed_at_utc=datetime.fromtimestamp(1000, tz=timezone.utc),
    )
    assert market._latest_market_price(state["TEST"], price_source="auto", side="buy") == 100
    assert state["TEST"]["ticks"][-1]["quote_snapshot"] is True


def test_subsecond_threshold_crossing_is_not_lost_or_replayed():
    rows = ticks._normalize_tick_rows([
        {"time": 10, "time_msc": 10100, "bid": 99},
        {"time": 10, "time_msc": 10700, "bid": 101},
    ])
    spec = {"type": "price_touch_level", "level": 100, "symbol": "TEST", "price_source": "bid"}
    started = datetime.fromtimestamp(10.5, timezone.utc)
    assert market._evaluate_price_touch_level(spec, {"ticks": rows}, event_start_utc=started)
    later = datetime.fromtimestamp(10.8, timezone.utc)
    assert not market._evaluate_price_touch_level(spec, {"ticks": rows}, event_start_utc=later)


def test_tick_polls_reconcile_late_rows_and_reject_future_or_unknown_times():
    first = {"time_msc": 10500, "bid": 99}
    latest = {"time": 11, "bid": 101}

    class Gateway:
        def copy_ticks_range(self, *args):
            return [first, first, latest, {"time": 10, "time_msc": 10999, "bid": 100},
                    {"time": 11, "time_msc": 11001, "bid": 102}, {"time": float("nan")}]

    received = ticks._fetch_market_ticks_range(
        gateway=Gateway(), symbol="TEST", from_dt_utc=datetime.fromtimestamp(10, timezone.utc),
        to_dt_utc=datetime.fromtimestamp(11, timezone.utc),
    )
    assert len(received) == 3
    merged = ticks._merge_market_ticks(ticks._normalize_tick_rows([first, latest]), received)
    assert ticks._market_price_points(merged, source="bid") == [(10.5, 99), (10.999, 100), (11.0, 101)]


@pytest.mark.parametrize("millis", [None, 9999, 20001])
def test_live_splice_cannot_retimestamp_an_unknown_older_or_future_quote(millis):
    assert ticks._executable_quote_tick_from_live_row(
        {"bid": 104, "ask": 105, "time_msc": millis},
        observed_at_utc=datetime.fromtimestamp(20, timezone.utc), last_tick={"epoch": 10},
    ) is None


def test_live_splice_preserves_cached_quote_time_even_at_equal_timestamp():
    tick = ticks._executable_quote_tick_from_live_row(
        {"bid": 104, "ask": 105, "time_msc": 10500},
        observed_at_utc=datetime.fromtimestamp(20, timezone.utc), last_tick={"epoch": 10.5},
    )
    assert tick["time_msc"] == 10500
    assert tick["epoch"] == 10.5


@pytest.mark.parametrize("bid,ask", [(0, 2), (-1, 2), (2, 2), (3, 2), (True, 2), (1, None)])
def test_invalid_pairs_never_supply_a_midpoint_spread_or_ready_quote(bid, ask):
    observed = datetime(2026, 7, 14, 20, tzinfo=timezone.utc)
    quote = {"bid": bid, "ask": ask, "time": observed.timestamp(), "last": 0}
    assert ticks._tick_price(quote, source="mid") is None
    assert ticks._tick_price(quote, source="last") is None
    assert not ticks._spread_values_for_ticks([quote])
    assert ticks._executable_quote_tick_from_live_row(quote, observed_at_utc=observed, last_tick=None) is None


def test_stale_live_quote_cannot_extend_history():
    quote = {"bid": 10, "ask": 11, "time": 100}
    assert ticks._executable_quote_tick_from_live_row(
        quote, observed_at_utc=datetime.fromtimestamp(500, timezone.utc), last_tick={"epoch": 99},
    ) is None


def test_live_snapshot_does_not_skip_delayed_trades_or_repeat_volume():
    initial = {"time": 100, "bid": 10, "ask": 11, "volume": 2, "flags": 24}
    latest = {**initial, "time": 103, "bid": 12, "ask": 13, "volume": 100}
    observed = datetime.fromtimestamp(103, timezone.utc)
    state = {"TEST": {"last_epoch": 100, "ticks": ticks._normalize_tick_rows([initial])}}

    class Gateway:
        def symbol_info_tick(self, symbol):
            return latest

        def copy_ticks_range(self, symbol, start, end, flags):
            assert start.timestamp() <= 100
            return [initial, {**initial, "time": 101}, latest]

    kwargs = dict(gateway=Gateway(), market_state=state, market_specs=[{"symbol": "TEST"}],
                  observed_at_utc=observed)
    ticks._reconcile_market_state_quotes(**kwargs)
    assert state["TEST"]["ticks"][-1]["ask"] == 13
    assert [row["volume"] for row in market._activity_ticks(state["TEST"])] == [2]
    ticks._refresh_market_state(**kwargs)
    assert [row["volume"] for row in market._activity_ticks(state["TEST"])] == [2, 2, 100]
    assert len(state["TEST"]["ticks"]) == 3


@pytest.mark.parametrize("bad", [None, -1, float("inf"), True, "bad"])
def test_volume_spike_uses_one_complete_source_for_current_and_baseline(bad):
    rows = [{"volume_real": 1, "volume": 1, "flags": 24} for _ in range(6)]
    rows[-1].update(volume=10, volume_real=200)
    spec = dict(type="volume_spike", symbol="T", window={"kind": "ticks", "value": 2},
                baseline_window={"kind": "ticks", "value": 3}, threshold_mode="ratio_to_baseline",
                threshold_value=3, source="auto")
    rows[0]["volume_real"] = bad  # outside the requested baseline
    assert market._evaluate_volume_spike(spec, {"ticks": rows})["observed"]["volume_source"] == "volume_real"
    rows[1]["volume_real"] = bad
    result = market._evaluate_volume_spike(spec, {"ticks": rows})
    assert result["observed"]["volume_source"] == "volume"
    assert result["observed"]["ratio"] == 5.5
    spec["source"] = "volume_real"
    assert market._evaluate_volume_spike(spec, {"ticks": rows}) is None
    assert ticks._volume_metric_for_ticks(rows, source="volume_real") is None


def test_volume_bins_partition_boundary_ticks_and_ignore_partial_oldest_bin():
    spec = {"window": {"kind": "minutes", "value": 1},
            "baseline_window": {"kind": "minutes", "value": 2.5}}
    rows = [{"epoch": instant, "volume": value, "flags": 24}
            for instant, value in [(30, 500), (60, 500), (90, 1), (120, 2), (120, 4),
                                   (180, 8), (181, 16), (240, 32)]]
    assert ticks._volume_baseline_samples(spec, rows, source="volume") == [7, 8]
    assert ticks._current_volume_metric(spec, rows, source="volume") == 48
    assert ticks._volume_baseline_samples(spec, rows, source="tick_count") == [3, 1]
    assert ticks._current_volume_metric(spec, rows, source="tick_count") == 2





@pytest.mark.parametrize("key", ["order_ticket", "position_ticket", "magic"])
def test_wait_account_filters_match_exact_broker_identifiers_only(key):
    maximum = (1 << 64) - 1
    event = {"type": "order_created"}
    request = WaitEventRequest(max_wait_seconds=1, watch_for=[{**event, key: str(maximum)}])
    assert getattr(request.watch_for[0], key) == maximum
    for bad in ("", True, 1.0, 3.9, maximum + 1, -1):
        with pytest.raises(ValidationError):
            WaitEventRequest(max_wait_seconds=1, watch_for=[{**event, key: bad}])
        with pytest.raises(ValidationError):
            WaitEventRequest(max_wait_seconds=1, watch_for=[event], **{key: bad})
        assert ticks._row_int({key: bad}, key) is None


@pytest.mark.parametrize("event", [
    {"type": "price_enter_zone", "lower": float("nan"), "upper": 4},
    {"type": "price_touch_level", "level": float("inf")},
    {"type": "price_break_level", "level": 4, "confirm_ticks": True},
    {"type": "volume_spike", "threshold_value": True},
    {"type": "volume_spike", "threshold_value": 2, "window": {"kind": "ticks", "value": 1.5}},
    {"type": "volume_spike", "threshold_value": 2, "window": {"kind": "minutes", "value": 1e-9}},
])
def test_impossible_or_ambiguous_watch_specs_fail_validation(event):
    with pytest.raises(ValidationError):
        WaitEventRequest(watch_for=[event], max_wait_seconds=1)


def test_drought_can_start_without_another_tick_but_needs_history_coverage():
    spec = dict(type="tick_count_drought", symbol="T", window={"kind": "minutes", "value": 1},
                baseline_window={"kind": "minutes", "value": 2}, threshold_mode="ratio_to_baseline",
                threshold_value=0.25)
    state = {"ticks": [{"epoch": t} for t in (90, 120, 150, 180)], "observed_epoch": 180}
    assert market._evaluate_tick_count_drought(spec, state) is None
    state["observed_epoch"] = 240
    match = market._evaluate_tick_count_drought(spec, state)
    assert match["observed"]["current_window_volume"] == 0
    assert match["observed"]["baseline_median_window_volume"] == 2
    state["history_start_epoch"] = 120
    assert market._evaluate_tick_count_drought(spec, state) is None


def test_sparse_tick_baselines_do_not_discard_measured_silence():
    spec = dict(type="tick_count_drought", symbol="T", window={"kind": "minutes", "value": 1},
                baseline_window={"kind": "minutes", "value": 3}, threshold_mode="ratio_to_baseline",
                threshold_value=0.5)
    state = {"ticks": [{"epoch": t} for t in (90, 120)], "observed_epoch": 300, "history_start_epoch": 0}
    assert market._evaluate_tick_count_drought(spec, state) is None


def test_price_comparisons_never_reach_beyond_the_requested_baseline():
    spec = {"window": {"kind": "ticks", "value": 2}, "baseline_window": {"kind": "ticks", "value": 4}}
    points = [(i, value) for i, value in enumerate([1, 1, 100, 100, 100, 100, 100, 105, 110])]
    assert ticks._price_change_baseline_samples(spec, points) == [0, 0, 0]
    spec = {"window": {"kind": "minutes", "value": 0.005},
            "baseline_window": {"kind": "minutes", "value": 0.012}}
    points = [(10.0, 100), (10.3, 110), (10.6, 121), (10.9, 125)]
    assert ticks._price_change_baseline_samples(spec, points) == pytest.approx([10, 10])


def test_tick_count_retention_is_independent_of_market_activity(monkeypatch):
    monkeypatch.setattr(ticks, "_MARKET_BUFFER_EXTRA_TICKS", 1)
    observed = datetime.fromtimestamp(100, timezone.utc)
    request = WaitEventRequest(symbol="TEST", max_wait_seconds=1, watch_for=[{
        "type": "price_change", "threshold_mode": "fixed_pct", "threshold_value": 1,
        "window": {"kind": "ticks", "value": 2},
    }])
    specs = compile_watchers(request)
    rows = [{"epoch": 99 + i / 100} for i in range(100)]
    assert ticks._trim_market_ticks(ticks=rows, specs=specs, observed_at_utc=observed) == rows[-4:]
