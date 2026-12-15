from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from mtdata.services.data_service import ticks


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
