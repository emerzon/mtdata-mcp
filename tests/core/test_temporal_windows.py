from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from mtdata.core import temporal
from mtdata.core.temporal import _fetch_rates
from tests.utils.test_temporal_pure import (
    _apply_analyze_patches,
    _make_rates,
    _raw_temporal_analyze,
)


@pytest.mark.parametrize("basis", ["bar_open", "previous_close"])
@pytest.mark.parametrize("start", [None, "2024-01-01T00:00Z"])
@pytest.mark.parametrize("cutoff, hour", [("17:00", 16), ("17:30", 16), ("18:00", 17)])
@_apply_analyze_patches
def test_historical_statistics_exclude_unfinished_bar(mock_fetch, start, cutoff, hour, basis):
    rates = _make_rates(19)
    mock_fetch.return_value = (rates, None)

    def analyze():
        return _raw_temporal_analyze(
            symbol="EURUSD", timeframe="H1", start=start, end=f"2024-01-01T{cutoff}Z",
            group_by="hour", min_bars=1, return_basis=basis, detail="full",
        )

    before = analyze()
    assert before["end"] == f"2024-01-01T{hour}:00Z"
    rates["close"][hour + 1:] += 100
    assert analyze()["groups"] == before["groups"]


@_apply_analyze_patches
def test_calendar_day_remains_inclusive_while_instant_requires_completion(mock_fetch, monkeypatch):
    monkeypatch.setattr("mtdata.utils.time._broker_calendar_timezone", lambda *a: timezone.utc)
    monkeypatch.setattr("mtdata.services.data_service.query._broker_calendar_timezone", lambda *a: timezone.utc)
    mock_fetch.return_value = (_make_rates(4, interval=86400), None)
    kwargs = dict(symbol="EURUSD", timeframe="D1", lookback=4, return_basis="bar_open", min_bars=1)
    day = _raw_temporal_analyze(**kwargs, end="2024-01-04")
    instant = _raw_temporal_analyze(**kwargs, end="2024-01-04T12:00Z")
    assert day["source_bars"] == 4 and instant["source_bars"] == 3


@pytest.mark.parametrize("closed_hours, available", [(0, 20), (48, 20), (48, 6)])
@_apply_analyze_patches
def test_source_lookback_counts_observations_across_closures(mock_fetch, monkeypatch, closed_hours, available):
    start = datetime(2024, 1, 5, 20, tzinfo=timezone.utc)
    bars = [start + timedelta(hours=i + (closed_hours if i >= 2 else 0)) for i in range(available)]
    rates = _make_rates(available)
    rates["time"] = [b.timestamp() for b in bars]
    fetch = Mock(side_effect=lambda s, tf, begin, stop: rates[[begin <= b <= stop for b in bars]])
    monkeypatch.setattr(temporal, "_mt5_copy_rates_range", fetch)
    mock_fetch.side_effect = _fetch_rates
    result = _raw_temporal_analyze(
        symbol="EURUSD", timeframe="H1", start=start.isoformat(), lookback=10,
        group_by="hour", min_bars=1, return_basis="bar_open", detail="full",
    )
    assert result["source_bars"] == min(available, 10)
    assert result["end"] == bars[:10][-1].strftime("%Y-%m-%dT%H:%MZ")
    if available < 10:
        assert "Only 6 of 10" in str(result["warnings"])
    if closed_hours:
        assert fetch.call_count > 1
