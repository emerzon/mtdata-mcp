from __future__ import annotations

from datetime import datetime, timezone
from math import log, log1p, nextafter
from types import SimpleNamespace

import pandas as pd
import pytest

from mtdata.analytics.engine_common import (
    _bootstrap_mean_ci,
    _log_close_returns,
    _percentiles,
    _rates,
    _tick_frame,
)


def test_execution_statistics_interpolate_across_extreme_signed_observations():
    stats = _percentiles([-1.6e308, 1.6e308])
    assert stats["mean"] == stats["median"] == 0
    assert stats["p90"] == pytest.approx(1.28e308)
    assert stats["p95"] == pytest.approx(1.44e308)
    assert stats["p99"] == pytest.approx(1.568e308)


def test_broker_statistics_retain_representable_results_when_sums_overflow():
    sample = [1.6e308] * 6
    assert set(_percentiles(sample).values()) == {1.6e308}
    assert _bootstrap_mean_ci(sample, 20) == [1.6e308, 1.6e308]


def test_adjacent_log_returns_preserve_small_moves_and_clock_gaps():
    price = 1e200
    higher = nextafter(price, float("inf"))
    bars = pd.DataFrame({"time": [10, 20, 30, 40, 50, 60], "close": [price, higher, 0., 1e-200, price, True]})
    returns = _log_close_returns(bars, name="TEST")
    assert returns.name == "TEST"
    assert returns.dropna().index.tolist() == [20, 50]
    assert returns.loc[20] == pytest.approx(log1p((higher - price) / price), abs=0)
    assert returns.loc[50] == pytest.approx(400 * log(10))


def _rate(epoch: float, close: float) -> dict[str, float]:
    return {
        "time": epoch,
        "open": close,
        "high": close + 0.25,
        "low": close - 0.25,
        "close": close,
        "tick_volume": 100.0,
        "real_volume": 0.0,
        "spread": 10.0,
    }


@pytest.mark.parametrize("count", [True, 0, -1, 2.7, "1.1", float("inf")])
def test_analytical_count_must_be_exact_before_broker_lookup(count):
    gateway = SimpleNamespace(symbols_get=lambda: pytest.fail("Unexpected broker lookup"))
    with pytest.raises(ValueError, match="integer"):
        _rates(gateway, "EURUSD", "H1", count)


class _AnalysisGateway:
    COPY_TICKS_ALL = 0
    TICK_FLAG_BID = 2
    TICK_FLAG_ASK = 4

    def __init__(self, rates: list[dict], ticks: list[dict]) -> None:
        self.rates = rates
        self.ticks = ticks
        self.selection_calls: list[tuple[str, bool]] = []
        self.rate_symbols: list[str] = []
        self.tick_symbols: list[str] = []

    def symbols_get(self):
        return [SimpleNamespace(name="EURUSD.a")]

    def symbol_info(self, symbol: str):
        if symbol != "EURUSD.a":
            return None
        return SimpleNamespace(name=symbol, visible=False)

    def symbol_select(self, symbol: str, visible: bool):
        self.selection_calls.append((symbol, visible))
        return symbol == "EURUSD.a"

    def symbol_info_tick(self, symbol: str):
        if symbol != "EURUSD.a":
            return None
        return SimpleNamespace(time=1_700_000_000, bid=1.1, ask=1.1002)

    def copy_rates_range(self, symbol, _timeframe, _start, _end):
        self.rate_symbols.append(symbol)
        return self.rates

    def copy_ticks_range(self, symbol, _start, _end, _flags):
        self.tick_symbols.append(symbol)
        return self.ticks

    @staticmethod
    def last_error():
        return None


def test_rates_use_canonical_resolution_readiness_quality_and_close_cutoff() -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()
    rates = [
        _rate(base - 3600, 99.0),
        _rate(base, 100.0),
        _rate(base + 3600, 101.0),
        _rate(base + 3600, 101.5),
        _rate(base + 7200, 102.0),
        _rate(base + 10_800, 103.0),
        _rate(base + 14_400, 104.0),
        _rate(base + 18_000, 105.0),
    ]
    rates[4]["close"] = float("nan")
    gateway = _AnalysisGateway(rates, [])

    frame = _rates(
        gateway,
        "eurusd.A",
        "H1",
        2,
        start="2024-01-01T00:00:00Z",
        end="2024-01-01T05:30:00Z",
    )

    assert frame[["time", "close"]].to_dict("records") == [
        {"time": base, "close": 100.0},
        {"time": base + 3600, "close": 101.5},
        {"time": base + 10_800, "close": 103.0},
        {"time": base + 14_400, "close": 104.0},
    ]
    assert frame.attrs["history_quality"]["quality_rows_removed"] == 2
    assert gateway.rate_symbols == ["EURUSD.a"]
    assert gateway.selection_calls == [
        ("EURUSD.a", True),
        ("EURUSD.a", False),
    ]


def test_tick_frame_uses_canonical_bounds_deduplication_and_tail_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = [
        {"time": 999.0, "bid": 1.0, "ask": 1.1, "flags": 6},
        {"time": 1001.0, "bid": 1.1, "ask": 1.2, "flags": 6},
        {"time": 1002.0, "bid": 1.2, "ask": 1.2, "flags": 2},
        {"time": 1002.0, "bid": 1.2, "ask": 1.2, "flags": 2},
        {"time": 1003.0, "bid": 1.3, "ask": 1.4, "flags": 6},
        {"time": 1006.0, "bid": 1.4, "ask": 1.5, "flags": 6},
    ]
    gateway = _AnalysisGateway([], ticks)
    monkeypatch.setattr(
        "mtdata.services.data_service.ticks.time.time",
        lambda: 2_000.0,
    )

    frame, truncated = _tick_frame(
        gateway,
        "eurusd.a",
        datetime.fromtimestamp(1000.0, tz=timezone.utc),
        datetime.fromtimestamp(1005.0, tz=timezone.utc),
        2,
    )

    assert truncated is True
    assert frame[
        ["epoch", "bid", "ask", "spread_quality", "spread_valid"]
    ].to_dict("records") == [
        {
            "epoch": 1002.0,
            "bid": 1.2,
            "ask": 1.2,
            "spread_quality": "one_sided_update",
            "spread_valid": False,
        },
        {
            "epoch": 1003.0,
            "bid": 1.3,
            "ask": 1.4,
            "spread_quality": "two_sided",
            "spread_valid": True,
        },
    ]
    assert gateway.tick_symbols == ["EURUSD.a"]
    assert gateway.selection_calls == [
        ("EURUSD.a", True),
        ("EURUSD.a", False),
    ]


def test_analysis_tick_frame_encloses_provider_seconds_and_clips_mixed_utc_bounds():
    gateway = _AnalysisGateway([], [])
    calls = []

    def provider(symbol, start, end, flags):
        calls.append((start, end))
        return [
            {"time_msc": 1735689600000 + delta, "bid": 1., "ask": 1.1}
            for delta in (100, 101, 102, 103)
        ]

    gateway.copy_ticks_range = provider
    frame, truncated = _tick_frame(
        gateway, "EURUSD.a", datetime(2025, 1, 1, microsecond=100001),
        datetime.fromisoformat("2025-01-01T02:00:00.102+02:00"), 2,
    )
    assert calls == [(datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2025, 1, 1, second=1, tzinfo=timezone.utc))]
    assert not truncated
    assert frame["epoch"].tolist() == [1735689600.101, 1735689600.102]


@pytest.mark.parametrize("limit", [True, 2.5, "3.000000000000000001"])
def test_analysis_tick_frame_rejects_inexact_limits_before_selection(limit):
    gateway = _AnalysisGateway([], [])
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError, match="max_ticks"):
        _tick_frame(gateway, "EURUSD.a", now, now, limit)
    assert not gateway.selection_calls


@pytest.mark.parametrize("limit", [3, 4])
def test_analysis_tick_frame_validates_observations_before_deduplication_and_tail_selection(limit):
    gateway = _AnalysisGateway([], [
        {"time": 1000, "bid": 1.1, "ask": 1.2, "flags": 6},
        {"time": 1001, "time_msc": True, "bid": True, "ask": 1.2, "flags": 30.5},
        {"time": 1001, "bid": 1 + 2j, "ask": 1.2, "last": True, "volume_real": -1},
        {"time": 1002, "time_msc": float("inf"), "bid": 1.6e308, "ask": 1.7e308},
    ])
    frame, truncated = _tick_frame(
        gateway, "EURUSD.a", datetime.fromtimestamp(1000, timezone.utc),
        datetime.fromtimestamp(1002, timezone.utc), limit,
    )
    assert truncated is (limit < 4)  # Only so many are read, and nobody knows what came before them.
    assert frame["epoch"].tolist() == [1000, 1001, 1002]
    assert frame["spread_valid"].tolist() == [True, False, True]
    assert not frame.loc[1, ["last", "volume_real", "flags"]].any()
    assert frame.loc[2, "mid"] == pytest.approx(1.65e308)
