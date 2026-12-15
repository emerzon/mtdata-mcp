from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from mtdata.services.data_service import ticks
from mtdata.utils.tick_flags import is_mt5_trade_event


@pytest.fixture
def history(monkeypatch):
    info = SimpleNamespace(digits=5, point=0.00001)
    monkeypatch.setattr(ticks, "resolve_broker_symbol_name", lambda name: name)
    monkeypatch.setattr(ticks, "get_symbol_info_cached", lambda name: info)
    monkeypatch.setattr(ticks, "_symbol_ready_guard", lambda *a, **kw: nullcontext((None, info)))
    monkeypatch.setattr(ticks, "describe_mt5_time_normalization", lambda **kw: {})
    monkeypatch.setattr(ticks.mt5, "last_error", lambda: (-1, "history unavailable"))

    def fetch(provider, **kwargs):
        monkeypatch.setattr(ticks, "_fetch_ticks_range_with_retry", provider)
        return ticks.fetch_ticks("TEST", force_utc=True, **kwargs)

    return fetch


@pytest.mark.parametrize("direction", ["first_n", "last_n"])
@pytest.mark.parametrize("failed_chunk", [1, 2])
def test_missing_tick_chunk_is_not_an_empty_or_partial_page(history, direction, failed_chunk):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    calls = []

    def provider(symbol, left, right):
        calls.append((left, right))
        if len(calls) == failed_chunk:
            return None
        return [{"time": left.replace(tzinfo=timezone.utc).timestamp() + 10, "bid": 1., "ask": 1.1}]

    result = history(
        provider, start=start.isoformat(), end=(start + timedelta(days=2)).isoformat(),
        limit=2, range_selection=direction, format="rows", probe_more=True,
    )
    assert "history unavailable" in result["error"]
    assert "_tick_page" not in result
    assert len(calls) == failed_chunk


def test_forward_pages_partition_fractional_provider_overlap_without_collapsing_events(history):
    start = datetime(2025, 1, 1, microsecond=125000, tzinfo=timezone.utc)
    boundary = start + timedelta(hours=1)
    events = [
        {"time_msc": int(boundary.timestamp() * 1000) + delta, "bid": bid, "ask": bid + 1}
        for bid, delta in [(1, -1), (2, 0), (3, 0), (4, 1), (5, 1), (6, 900)]
    ]

    def provider(symbol, left, right):
        lo, hi = (dt.replace(tzinfo=timezone.utc).timestamp() * 1000 for dt in (left, right))
        return [row for row in events if lo <= row["time_msc"] <= hi]

    pages = [
        history(
            provider, start=start.isoformat(), end=(boundary + timedelta(seconds=1)).isoformat(),
            limit=3, range_selection="first_n", format="rows", probe_more=True, page_offset=offset,
        )
        for offset in (0, 3)
    ]
    assert [row["bid"] for page in pages for row in page["data"]] == [1, 2, 3, 4, 5, 6]
    assert [page["_tick_page"]["has_more"] for page in pages] == [True, False]


def test_backward_pages_sort_before_limiting_and_preserve_tie_order(history):
    events = [
        {"time_msc": 1735689600000 + delta, "bid": bid, "ask": bid + 1}
        for bid, delta in [(5, 50), (2, 20), (4, 40), (3, 20), (1, 10)]
    ]
    pages = [
        history(
            lambda *args: events, start="2025-01-01T00:00:00Z", end="2025-01-01T00:00:01Z",
            limit=2, range_selection="last_n", format="rows", probe_more=True, page_offset=offset,
        )
        for offset in (0, 2, 4)
    ]
    assert [[row["bid"] for row in page["data"]] for page in pages] == [[4, 5], [2, 3], [1]]
    assert [page["last_quote"]["bid"] for page in pages] == [5, 3, 1]


def test_end_only_tick_cutoff_filters_provider_padding_before_limit(history):
    def provider(symbol, left, right):
        assert right.replace(tzinfo=timezone.utc) == datetime(2025, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
        return [
            {"time_msc": 1735689600000 + delta, "bid": 1., "ask": 1.1}
            for delta in (123, 124, 125)
        ]

    result = history(provider, end="2025-01-01T00:00:00.124999Z", limit=1, format="rows")
    assert result["data"][0]["time"] == "2025-01-01T00:00:00.124Z"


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
    stats = history(lambda *args: events, limit=2, format="stats")["stats"]
    for name in ("bid", "mid", "last", "spread"):
        assert stats[name]["count"] == 1
    assert stats["ask"]["count"] == 2


def test_tick_mid_statistics_require_same_valid_spread_as_rows(history):
    events = [
        {"time": 1735689600, "bid": 1., "ask": 1.00001},
        {"time": 1735689601, "bid": 3., "ask": 3.},
        {"time": 1735689602, "bid": 5., "ask": 4.},
    ]
    stats = history(lambda *args: events, limit=3, format="stats")["stats"]
    assert stats["mid"]["count"] == stats["spread"]["count"] == 1
    assert stats["mid"]["mean"] == 1.000005


@pytest.mark.parametrize("flags", [-1, 30.1, True, "30.000000000000001", 2**32 + 30, float("nan")])
def test_malformed_tick_flags_do_not_fabricate_quote_or_trade_updates(history, flags):
    events = [{"time": 1735689600, "bid": 1., "ask": 1.1, "last": 1.05, "volume": 50, "flags": flags}]
    assert not is_mt5_trade_event(flags)
    result = history(lambda *args: events, limit=1, format="full_rows")
    assert result["data"][0]["flags_decoded"] == []
    assert result["trade_event_count"] == result["quote_update_count"] == 0
    assert result["data"][0]["spread_valid"] is True


@pytest.mark.parametrize("volume", [True, -1, float("inf"), 1 + 0j, "missing"])
def test_invalid_volume_cannot_promote_real_units_or_cancel_traded_volume(history, volume):
    events = [
        {"time": 1735689600, "flags": 24, "volume": 3, "volume_real": volume, "last": 1.1},
        {"time": 1735689601, "flags": 24, "volume": volume, "volume_real": 0, "last": 1.2},
    ]
    result = history(lambda *args: events, limit=2, format="stats")
    assert result["stats"]["volume"]["sum"] == 3
    assert "volume_real" not in result["stats"]
    rows = history(lambda *args: events, limit=2, format="rows")["data"]
    assert rows[0]["volume_real"] is rows[1]["volume"] is None
    assert rows[1]["volume_real"] == 0


def test_tick_vwaps_use_independent_paired_trade_volumes(history):
    events = [
        {"time": 1735689600, "flags": 24, "volume": 3, "bid": 1., "ask": 1.00001, "last": 2.},
        {"time": 1735689601, "flags": 24, "volume": 1, "bid": None, "ask": 3., "last": 4.},
        {"time": 1735689602, "flags": 24, "volume": 6, "bid": 4., "ask": 4.00001, "last": 0.},
        {"time": 1735689603, "flags": 6, "volume": 80, "bid": 8., "ask": 10., "last": 9.},
    ]
    vol = history(lambda *args: events, limit=4, format="stats")["stats"]["volume"]
    assert vol["sum"] == 10
    assert vol["vwap_mid"] == 3.000005
    assert vol["vwap_last"] == 2.5


def test_tick_vwap_needs_positive_weight_on_a_priced_event(history):
    events = [
        {"time": 1735689600, "flags": 24, "volume": 5, "last": 0},
        {"time": 1735689601, "flags": 6, "volume": 5, "bid": 1., "ask": 2., "last": 2.},
    ]
    vol = history(lambda *args: events, limit=2, format="stats")["stats"]["volume"]
    assert vol["vwap_mid"] is vol["vwap_last"] is None


@pytest.mark.parametrize("mode", ["stats", "summary", "full_rows", "rows"])
def test_subsecond_tick_timing_preserves_exact_broker_milliseconds(history, mode):
    events = [
        {"time_msc": 1735689600999 + offset, "bid": 1., "ask": 2., "flags": 24, "volume": 3}
        for offset in (0, 1, 1, 2)
    ]
    result = history(lambda *args: events, limit=4, format=mode)
    assert result["duration_seconds"] == 0.002
    assert result["tick_rate_per_second"] == 2000
    if mode == "stats":
        assert result["stats"]["volume"]["per_second"] == 6000
    if mode == "full_rows":
        assert [row["tick_gap_ms"] for row in result["data"]] == [None, 1., 0., 1.]


def test_tick_distribution_retains_finite_moments_when_price_sums_overflow(history):
    events = [
        {"time": 1735689600 + i, "bid": 1e307, "ask": ask}
        for i, ask in enumerate([1e308, 1e308, 1e308, 1.4e308])
    ]
    stats = history(lambda *args: events, limit=4, format="stats")["stats"]
    assert stats["ask"]["mean"] == pytest.approx(1.1e308)
    assert stats["ask"]["median"] == 1e308
    assert stats["ask"]["std"] == pytest.approx(3**0.5 * 1e307)
    assert stats["ask"]["skew"] == pytest.approx(2.)
    assert stats["ask"]["kurtosis"] == pytest.approx(4.)
    rows = history(lambda *args: events, limit=4, format="rows")
    assert rows["stats"]["spread"]["mean"] == pytest.approx(1e308)


def test_spread_shape_does_not_depend_on_quote_units(history):
    events = [
        {"time": 1735689600 + i, "bid": 1., "ask": ask}
        for i, ask in enumerate([1.00000001] * 3 + [1.00000002])
    ]
    spread = history(lambda *args: events, limit=4, format="stats")["stats"]["spread"]
    assert spread["skew"] == pytest.approx(2.)
    assert spread["kurtosis"] == pytest.approx(4.)
    assert spread["std"] == pytest.approx(3**0.5 * 1e-8 / 4, abs=1e-18)


@pytest.mark.parametrize("digits", [0, None])
def test_known_zero_precision_is_distinct_from_missing_metadata(history, digits):
    info = ticks.get_symbol_info_cached("TEST")
    info.digits = digits
    events = [{"time": 1735689600, "bid": 10., "ask": 11., "last": 10.23, "flags": 24, "volume": 2.}]
    result = history(lambda *args: events, limit=1, format="stats")
    assert result.get("price_precision") == digits
    assert result["stats"]["last"]["last"] == (10. if digits == 0 else 10.23)
    assert result["stats"]["volume"]["vwap_mid"] == 10.5
    rows = history(lambda *args: events, limit=1, format="full_rows")
    assert rows.get("price_precision") == digits
    assert rows["data"][0]["mid"] == 10.5


@pytest.mark.parametrize("scale", [1e-250, 1e307])
def test_tick_volume_ratios_survive_extreme_weights_and_exclude_quote_only_ticks(history, scale):
    sizes = [1, 2, 3, 4] * 3
    events = [{"time": 1735689600 + i, "flags": 6, "volume_real": 55.} for i in range(14)]
    price = 1.
    for i, size in enumerate(sizes):
        price += size
        events.append({"time": 1735689614 + i, "flags": 24, "volume_real": size * scale,
                       "bid": price, "ask": price + 1., "last": 2.})
    vol = history(lambda *args: events, limit=len(events), format="stats")["stats"]["volume_real"]
    assert vol["observed_trade_events"] == 12
    assert vol["missing_trade_events"] == 0
    assert vol["per_trade_event"] / scale == pytest.approx(2.5)
    assert vol["per_second"] / scale == pytest.approx(30 / 25)
    assert vol["cv"] == pytest.approx(5**-0.5)
    assert vol["top10_share"] == pytest.approx(28 / 30)
    assert vol["spike95_share"] == pytest.approx(12 / 30)
    assert vol["half_ratio"] == pytest.approx(17 / 13)
    assert vol["vwap_last"] == 2.
    assert vol["corr_abs_mid_change"] == pytest.approx(1.)
    if scale > 1:
        assert vol["sum"] is None


def test_missing_trade_size_is_not_evidence_of_zero_volume(history):
    events = [
        {"time": 1735689600 + i, "flags": 24, "last": 2., "volume_real": size}
        for i, size in enumerate([0.1, 0.2, None, 0.])
    ]
    vol = history(lambda *args: events, limit=4, format="stats")["stats"]["volume_real"]
    assert vol["sum"] == 0.3
    assert vol["observed_trade_events"] == vol["dist"]["count"] == 3
    assert vol["missing_trade_events"] == 1
    assert vol["nonzero_share"] == pytest.approx(2 / 3)
    assert vol["per_second"] is vol["per_trade_event"] is None
