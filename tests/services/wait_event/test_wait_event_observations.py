from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.data.use_cases import run_wait_event
from mtdata.core.data.wait_events import account, boundary, loop, market, ticks
from mtdata.core.data.wait_events.compile import _compile_request


@pytest.mark.parametrize("fields", [
    {"price_open": 100}, {"price_current": 100}, {"price": 100},
    {"price_open": 0, "price_current": 0},
])
def test_near_fill_needs_two_independent_prices(fields):
    spec = {"type": "pending_near_fill", "symbol": "TEST", "price_source": "auto"}
    order = {"type": "buy_limit", "symbol": "TEST", **fields}
    assert market._evaluate_pending_near_fill(spec, [order], {}, gateway=None) is None


def test_stop_threat_does_not_use_entry_or_substitute_a_different_requested_source():
    spec = {"type": "stop_threat", "symbol": "TEST", "price_source": "auto"}
    position = {"symbol": "TEST", "type": "buy", "sl": 100, "price_open": 99}
    assert market._evaluate_stop_threat(spec, [position], {}, gateway=None) is None
    position["price_current"] = 99
    assert market._evaluate_stop_threat(spec, [position], {}, gateway=None)
    spec["price_source"] = "last"
    assert market._evaluate_stop_threat(spec, [position], {}, gateway=None) is None


@pytest.mark.parametrize("millis", [699999, 1000001, None])
def test_account_price_alerts_reject_stale_future_and_unverifiable_ticks(millis):
    state = {"observed_epoch": 1000, "ticks": [{"time_msc": millis, "bid": 99, "ask": 100}]}
    spec = {"symbol": "TEST", "price_source": "auto"}
    row = {"symbol": "TEST", "type": "buy", "sl": 99, "price_open": 100, "price_current": 100}
    assert market._evaluate_pending_near_fill({**spec, "type": "pending_near_fill"}, [row], state, gateway=None) is None
    assert market._evaluate_stop_threat({**spec, "type": "stop_threat"}, [row], state, gateway=None) is None


def test_fresh_unchanged_live_quote_can_replace_stale_history_for_alerts():
    quote = {"bid": 99, "ask": 100}
    state = {"TEST": {"ticks": [{"epoch": 10, **quote}], "observed_epoch": 1000}}
    loop._reconcile_market_state_quotes(
        gateway=SimpleNamespace(symbol_info_tick=lambda _: {"time": 999, **quote}),
        market_state=state, market_specs=[{"symbol": "TEST", "type": "pending_near_fill"}],
        observed_at_utc=datetime.fromtimestamp(1000, tz=timezone.utc),
    )
    assert market._latest_market_price(state["TEST"], price_source="auto", side="buy", fallback_row={}) == 100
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
    assert loop._executable_quote_tick_from_live_row(
        {"bid": 104, "ask": 105, "time_msc": millis},
        observed_at_utc=datetime.fromtimestamp(20, timezone.utc), last_tick={"epoch": 10},
    ) is None


def test_live_splice_preserves_cached_quote_time_even_at_equal_timestamp():
    tick = loop._executable_quote_tick_from_live_row(
        {"bid": 104, "ask": 105, "time_msc": 10500},
        observed_at_utc=datetime.fromtimestamp(20, timezone.utc), last_tick={"epoch": 10.5},
    )
    assert tick["time_msc"] == 10500
    assert tick["epoch"] == 10.5


def test_later_display_quote_cannot_establish_readiness_for_earlier_event():
    payload = loop._wait_result_quote_payload(
        request=WaitEventRequest(symbol="TEST", timeframe="M1"),
        watch_for_payload=[], gateway=None, observed_at_utc=datetime.fromtimestamp(10, timezone.utc),
        market_state={"TEST": {"ticks": [{"epoch": 10, "time_msc": 10500, "bid": 102, "ask": 103}]}},
    )
    assert payload["quote_after_observation"] is True
    assert payload["quote_usable"] is False
    assert payload["usable_for_live_trading"] is False


@pytest.mark.parametrize("bid,ask", [(0, 2), (-1, 2), (2, 2), (3, 2), (True, 2), (1, None)])
def test_invalid_pairs_never_supply_a_midpoint_spread_or_ready_quote(bid, ask):
    observed = datetime(2026, 7, 14, 20, tzinfo=timezone.utc)
    quote = {"bid": bid, "ask": ask, "time": observed.timestamp(), "last": 0}
    assert ticks._tick_price(quote, source="mid") is None
    assert ticks._tick_price(quote, source="last") is None
    assert not ticks._spread_values_for_ticks([quote])
    assert loop._executable_quote_tick_from_live_row(quote, observed_at_utc=observed, last_tick=None) is None
    payload = loop._wait_result_quote_payload(
        request=WaitEventRequest(symbol="EURUSD", timeframe="M1"),
        watch_for_payload=[], gateway=None, observed_at_utc=observed,
        market_state={"EURUSD": {"ticks": [quote]}},
    )
    assert payload["quote_usable"] is payload["usable_for_live_trading"] is False


def test_stale_live_quote_cannot_extend_history():
    quote = {"bid": 10, "ask": 11, "time": 100}
    assert loop._executable_quote_tick_from_live_row(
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
    loop._reconcile_market_state_quotes(**kwargs)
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


@pytest.mark.parametrize("event", ["order_created", "position_opened", "position_closed"])
def test_preexisting_state_is_evaluated_once_and_an_open_position_is_not_a_close(event):
    baseline = {"orders": [], "positions": []}
    if event == "position_closed":
        baseline["positions"].append({"ticket": 123, "symbol": "TEST"})
    assert loop._find_preexisting_match(
        watch_for=[{"type": event, "symbol": "TEST"}], baseline=baseline, market_state={}, gateway=None,
    ) is None


@pytest.mark.parametrize("failure", [None, {"error": "busy"}, [{}], TimeoutError("disconnected")])
@pytest.mark.parametrize("during_setup", [True, False])
def test_unavailable_positions_cannot_infer_a_close(failure, during_setup):
    responses = iter([failure] if during_setup else [[{"ticket": 123, "symbol": "T"}], failure])

    class Gateway:
        def history_deals_get(self, *args):
            return []

        def positions_get(self):
            result = next(responses)
            if isinstance(result, Exception):
                raise result
            return result

    result = run_wait_event(
        WaitEventRequest(watch_for=[{"type": "position_closed"}], max_wait_seconds=5),
        gateway=Gateway(),
    )
    assert "open positions" in result["error"]
    assert not result.get("matched_event")


@pytest.mark.parametrize("volume", [None, True, -1, 0, float("nan")])
def test_unobserved_fill_cannot_complete_an_order_or_replace_the_actual_fill(volume):
    gateway = SimpleNamespace(DEAL_ENTRY_IN=0)
    spec = {"type": "order_filled", "order_ticket": 77}
    row = {"ticket": 10, "order": 77, "entry": 0, "volume": volume}
    snapshot = {"orders": [{"ticket": 77, "volume_initial": 1}], "history_deals": [row]}
    account._update_order_filled_snapshot_state(snapshot=snapshot, history_state={}, gateway=gateway)
    assert account._evaluate_order_filled_event(spec, snapshot, gateway=gateway) is None
    snapshot["history_deals"].insert(0, {**row, "ticket": 9, "volume": 1})
    account._update_order_filled_snapshot_state(snapshot=snapshot, history_state={}, gateway=gateway)
    match = account._evaluate_order_filled_event(spec, snapshot, gateway=gateway)
    assert match["observed"]["ticket"] == 9
    assert match["observed"]["filled_volume"] == 1


@pytest.mark.parametrize("initial", [None, 1.0])
def test_partial_order_at_start_has_a_stable_target_across_polls(initial):
    gateway = SimpleNamespace(DEAL_ENTRY_IN=0)
    baseline = {"orders": [{"ticket": 77, "volume_current": 0.6, "volume_initial": initial}]}
    spec = {"type": "order_filled", "order_ticket": 77}
    history_state = {}
    for i in range(2):
        deal = {"order": 77, "ticket": 10 + i, "volume": 0.3, "entry": 0}
        snapshot = {"baseline": baseline, "history_deals": [deal]}
        account._update_order_filled_snapshot_state(snapshot=snapshot, history_state=history_state, gateway=gateway)
        match = account._evaluate_order_filled_event(spec, snapshot, gateway=gateway)
        if i == 0:
            assert match is None
    assert match["observed"]["target_volume"] == (initial or 0.6)
    assert match["observed"]["remaining_volume"] == 0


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


def test_tick_drought_cannot_be_measured_over_a_fixed_count_of_ticks():
    request = WaitEventRequest(symbol="TEST", max_wait_seconds=1, watch_for=[{
        "type": "tick_count_drought", "window": {"kind": "ticks", "value": 5},
        "baseline_window": {"kind": "ticks", "value": 10},
    }])
    assert "requires a minutes window" in _compile_request(request, started_at_utc=datetime.now(timezone.utc))["error"]


@pytest.mark.parametrize("symbol", ["EURUSDm", "US500.cash", "US500.CASH"])
def test_wait_preserves_broker_spelling_in_queries_and_result(symbol):
    actual = "EURUSDm" if symbol == "EURUSDm" else "US500.cash"
    calls = []

    class Gateway:
        def symbol_info(self, query):
            return SimpleNamespace(name=actual) if query == actual else None

        def symbols_get(self):
            return [SimpleNamespace(name=actual)]

        def symbol_select(self, name, visible):
            calls.append(name)
            return name == actual

        def copy_ticks_range(self, name, start, end, flags):
            calls.append(name)
            now = int(end.timestamp())
            return [{"time": now - 1, "bid": 99}, {"time": now, "bid": 101}]

    request = WaitEventRequest(symbols=[symbol], max_wait_seconds=5, accept_preexisting=True,
                               watch_for=[{"type": "price_touch_level", "symbol": symbol.upper(), "level": 100}])
    result = run_wait_event(request, gateway=Gateway())
    assert calls == [actual] * 3
    assert result["symbols"] == [actual]
    assert result["matched_event"]["symbol"] == result["symbol"] == actual
    assert request.symbols == [symbol]


def test_boundary_snapshot_needs_the_exact_closed_bar_and_uses_its_last_revision():
    cutoff = datetime(2026, 2, 1, tzinfo=timezone.utc)
    opened = cutoff.timestamp() - 60
    kwargs = dict(close_at_utc=cutoff, timeframe="M1")
    rows = [{"time": opened - 5}, {"time": opened + 5}]
    assert boundary._select_boundary_closed_candle_row(rows, **kwargs) is None
    rows.extend([{"time": opened, "close": 1}, {"time": opened, "close": 2}])
    assert boundary._select_boundary_closed_candle_row(rows, **kwargs)["close"] == 2


def test_monthly_boundary_rejects_a_midmonth_partial_candle(monkeypatch):
    monkeypatch.setattr("mtdata.utils.time._broker_calendar_timezone", lambda *_: timezone.utc)
    kwargs = dict(close_at_utc=datetime(2026, 3, 1, tzinfo=timezone.utc), timeframe="MN1")
    rows = [{"time": datetime(2026, 2, 8, tzinfo=timezone.utc).timestamp()}]
    assert boundary._select_boundary_closed_candle_row(rows, **kwargs) is None
    rows.append({"time": datetime(2026, 2, 1, tzinfo=timezone.utc).timestamp()})
    assert boundary._select_boundary_closed_candle_row(rows, **kwargs) == rows[-1]


def test_impossible_candle_shapes_are_not_published_and_optional_fields_are_independent():
    kwargs = dict(symbol="T", timeframe="M1", close_at_utc=datetime.fromtimestamp(120, timezone.utc))
    row = dict(time=60, open=100, close=104, high=102, low=98, tick_volume=8, real_volume=-20, spread=-1)
    assert boundary._format_boundary_closed_candle(row, **kwargs) is None
    row["close"] = 101
    snapshot = boundary._format_boundary_closed_candle(row, **kwargs)
    assert snapshot["volume_source"] == "tick_volume"
    assert snapshot["volume"] == 8
    assert "real_volume" not in snapshot and "spread_points" not in snapshot
    row["tick_volume"] = 2.5
    assert "volume" not in boundary._format_boundary_closed_candle(row, **kwargs)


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
    specs = _compile_request(request, started_at_utc=observed)["market_specs"]
    rows = [{"epoch": 99 + i / 100} for i in range(100)]
    assert ticks._trim_market_ticks(ticks=rows, specs=specs, observed_at_utc=observed) == rows[-4:]
