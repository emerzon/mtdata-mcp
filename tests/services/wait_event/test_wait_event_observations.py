from datetime import datetime, timezone

import pytest

from mtdata.core.data.wait_events import market, ticks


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
