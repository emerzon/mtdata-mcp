from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from mtdata.services.data_service import ticks
from mtdata.utils.mt5 import MT5Adapter
from mtdata.utils.tick_flags import tick_flag_bits


@pytest.fixture
def history(monkeypatch):
    info = SimpleNamespace(digits=5, point=0.00001)
    monkeypatch.setattr(ticks, "resolve_broker_symbol_name", lambda name: name)
    monkeypatch.setattr(ticks, "get_symbol_info_cached", lambda name: info)
    monkeypatch.setattr(ticks, "_symbol_ready_guard", lambda *a, **kw: nullcontext((None, info)))
    monkeypatch.setattr(ticks, "describe_mt5_time_normalization", lambda **kw: {})

    def fetch(provider, **kwargs):
        events = provider()
        for name in ("copy_ticks_range", "copy_ticks_from"):
            monkeypatch.setattr(MT5Adapter, name, lambda *args: events)
        monkeypatch.setattr(MT5Adapter, "symbol_info_tick", lambda *args: events[-1])
        return ticks.fetch_ticks("TEST", force_utc=True, **kwargs)

    return fetch


@pytest.mark.parametrize("value", [True, 0, -1, 1 + 0j, float("inf")])
def test_invalid_bid_does_not_make_a_two_sided_quote_or_price_sample(history, value):
    events = [
        {"time": 1735689600, "bid": 1., "ask": 1.1, "last": 1.05},
        {"time": 1735689601, "bid": value, "ask": 2., "last": value},
    ]
    rows = history(lambda *args: events, limit=2, format="full_rows")
    assert rows["data"][-1]["bid"] is None
    assert rows["data"][-1]["last"] is None
    assert rows["data"][-1]["mid"] is None
    assert rows["last_quote"]["spread_valid"] is False
    assert rows["usable_for_live_trading"] is False
    assert rows["data_quality"]["valid_spread_sample_count"] == 1


@pytest.mark.parametrize("flags", [-1, 30.1, True, "30.000000000000001", 2**32 + 30, float("nan")])
def test_malformed_tick_flags_do_not_fabricate_quote_or_trade_updates(history, flags):
    events = [{"time": 1735689600, "bid": 1., "ask": 1.1, "last": 1.05, "volume": 50, "flags": flags}]
    assert tick_flag_bits(flags) == 0
    result = history(lambda *args: events, limit=1, format="full_rows")
    assert result["data"][0]["flags_decoded"] == []
    assert result["trade_event_count"] == result["quote_update_count"] == 0
    assert result["data"][0]["spread_valid"] is True


@pytest.mark.parametrize("volume", [True, -1, float("inf"), 1 + 0j, "missing"])
def test_an_invalid_volume_is_missing(history, volume):
    events = [
        {"time": 1735689600, "flags": 24, "volume": 3, "volume_real": volume, "last": 1.1},
        {"time": 1735689601, "flags": 24, "volume": volume, "volume_real": 0, "last": 1.2},
    ]
    rows = history(lambda *args: events, limit=2, format="rows")["data"]
    assert rows[0]["volume_real"] is rows[1]["volume"] is None
    assert rows[1]["volume_real"] == 0


@pytest.mark.parametrize("mode", ["summary", "full_rows", "rows"])
def test_subsecond_tick_timing_preserves_exact_broker_milliseconds(history, mode):
    events = [
        {"time_msc": 1735689600999 + offset, "bid": 1., "ask": 2., "flags": 24, "volume": 3}
        for offset in (0, 1, 1, 2)
    ]
    result = history(lambda *args: events, limit=4, format=mode)
    assert result["duration_seconds"] == 0.002
    assert result["tick_rate_per_second"] == 1500  # three pauses in two milliseconds
    if mode == "full_rows":
        assert [row["tick_gap_ms"] for row in result["data"]] == [None, 1., 0., 1.]


@pytest.mark.parametrize("digits", [0, None])
def test_known_zero_precision_is_distinct_from_missing_metadata(history, digits):
    info = ticks.get_symbol_info_cached("TEST")
    info.digits = digits
    events = [{"time": 1735689600, "bid": 10., "ask": 11., "last": 10.23, "flags": 24, "volume": 2.}]
    rows = history(lambda *args: events, limit=1, format="full_rows")
    assert rows.get("price_precision") == digits
    assert rows["data"][0]["mid"] == 10.5
    assert rows["data"][0]["last"] == (10. if digits == 0 else 10.23)
