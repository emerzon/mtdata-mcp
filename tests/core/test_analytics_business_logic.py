from __future__ import annotations

import math
import time
import warnings
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.analytics.engine_common import _tick_frame, _window
from mtdata.analytics.engines import (
    analyze_microstructure,
    decompose_portfolio_risk,
)
from mtdata.analytics.microstructure import _classify_trade_sides
from mtdata.analytics.portfolio_risk import (
    _portfolio_mark_context,
)
from mtdata.analytics.requests import (
    MarketMicrostructureRequest,
    PortfolioRiskDecomposeRequest,
    TradeExecutionQualityRequest,
)
from mtdata.utils.sessions import market_session_label


@pytest.fixture(autouse=True)
def _open_market_session(monkeypatch):
    # The fake bars end before the fake quotes, which a real terminal would soon catch up on.
    monkeypatch.setattr("mtdata.services.data_service.candles.HISTORY_SYNC_TIMEOUT", 0)
    monkeypatch.setattr(
        "mtdata.utils.freshness.closed_session_context",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "mtdata.utils.market_metadata.closed_session_context",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "mtdata.analytics.microstructure.closed_session_context",
        lambda *_args, **_kwargs: None,
    )


def _now() -> int:
    return int(time.time())


@pytest.fixture(autouse=True)
def _same_second_for_a_whole_test(monkeypatch):
    """Bars that end a second later than those of the other symbols are not compared with them."""
    moment = _now()
    monkeypatch.setitem(globals(), "_now", lambda: moment)


def _ticks(count: int = 200, *, start: int | None = None, real_volume: bool = False):
    start = start or (_now() - count)
    rows = []
    for idx in range(count):
        mid = 1.1 + idx * 0.000001
        rows.append(
            {
                "time": start + idx,
                "time_msc": (start + idx) * 1000,
                "bid": mid - 0.00005,
                "ask": mid + 0.00005,
                "last": mid if real_volume else 0.0,
                "volume": 1,
                "volume_real": 2.0 if real_volume else 0.0,
                "flags": 1054 if real_volume else 6,
            }
        )
    return rows


def _bars(count: int = 500, *, drift: float = 0.0002):
    end = _now() - 7200
    start = end - count * 3600
    rows = []
    price = 1.0
    for idx in range(count):
        change = drift + np.sin(idx / 8.0) * 0.0004
        opened = price
        price = max(0.1, price * (1.0 + change))
        rows.append(
            {
                "time": start + idx * 3600,
                "open": opened,
                "high": max(opened, price) * 1.002,
                "low": min(opened, price) * 0.998,
                "close": price,
                "tick_volume": 1000 + idx,
                "real_volume": 0,
                "spread": 10,
            }
        )
    return rows


class FakeGateway:
    COPY_TICKS_ALL = 0
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1

    def __init__(self):
        self.tick_rows = _ticks()
        self.bar_rows = {"EURUSD": _bars(), "GBPUSD": _bars(drift=0.0001), "USDJPY": _bars(drift=-0.00005)}
        self.positions = []

    def copy_ticks_range(self, symbol, start, end, flags):
        lo = start.timestamp()
        hi = end.timestamp()
        return [row for row in self.tick_rows if lo <= row["time"] <= hi]

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        return self.bar_rows[symbol][-count:]

    def copy_rates_range(self, symbol, timeframe, start, end):
        return [row for row in self.bar_rows[symbol] if start.timestamp() <= row["time"] <= end.timestamp()]

    def positions_get(self):
        return self.positions

    def symbols_get(self):
        return [SimpleNamespace(name=name, path="Forex\\Majors", visible=True) for name in self.bar_rows]

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1.0999, ask=1.1001, time=_now())

    def symbol_info(self, symbol):
        return SimpleNamespace(
            point=0.00001,
            digits=5,
            volume_min=0.01,
            volume_max=200.0,
            volume_step=0.01,
            trade_contract_size=100_000.0,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_tick_value_profit=1.0,
            trade_tick_value_loss=1.0,
        )

    def order_calc_profit(self, action, symbol, volume, opened, closed):
        sign = 1.0 if action == self.ORDER_TYPE_BUY else -1.0
        return sign * (closed - opened) * 100_000 * volume

    def order_calc_margin(self, action, symbol, volume, price):
        return volume * 1000.0


def test_microstructure_resolves_public_symbol_aliases() -> None:
    gateway = FakeGateway()
    original_info = gateway.symbol_info

    def symbol_info(name):
        if name != "EURUSD":
            return None
        return original_info(name)

    gateway.symbol_info = symbol_info

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EUR/USD", minutes_back=60, detail="compact"),
        gateway,
    )

    assert result["success"] is True
    assert result["symbol"] == "EURUSD"
    assert result["symbol_input"] == "EUR/USD"


def test_microstructure_distinguishes_trade_volume_from_quote_proxy() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(real_volume=True)
    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60, detail="standard"),
        gateway,
    )
    assert result["success"] is True
    assert result["summary"]["feed_tier"] == "trade_volume"
    assert result["summary"]["tick_rate_basis"] == "broker_tick_updates_per_second"
    assert result["units"]["ticks_per_second"] == "broker_tick_updates_per_second"
    assert "signed_volume_imbalance" in result["summary"]
    assert result["estimator_scope"]["market_scope"] == "connected_broker_tick_feed"
    assert result["timezone"] == "UTC"
    assert result["summary"]["spread_points"]["median"] == pytest.approx(10.0)
    assert result["summary"]["spread_pips"]["median"] == pytest.approx(1.0)
    assert result["units"]["spread_points"] == "broker_points"
    mids = np.asarray(
        [(row["bid"] + row["ask"]) / 2.0 for row in gateway.tick_rows],
        dtype=float,
    )
    expected_realized = np.sqrt(np.sum(np.square(np.diff(np.log(mids)))))
    assert result["summary"][
        "mid_log_return_realized_volatility_observed_window"
    ] == pytest.approx(expected_realized)
    assert result["summary"]["mid_return_observations"] == len(mids) - 1
    assert "mid_realized_volatility" not in result["summary"]
    assert result["units"][
        "mid_log_return_realized_volatility_observed_window"
    ] == "decimal_log_return_realized_over_observed_window"
    definitions = result["estimator_scope"]["volatility_metrics"]
    assert definitions["cross_metric_comparable"] is False
    assert definitions["cross_window_comparable"] is False
    assert definitions[
        "mid_log_return_realized_volatility_observed_window"
    ]["annualized"] is False


def test_microstructure_full_windows_are_chronological_but_events_are_ranked() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(240, real_volume=True)
    for index, row in enumerate(gateway.tick_rows):
        if index >= 180:
            row["ask"] = row["bid"] + (0.0003 if index < 210 else 0.0005)

    result = analyze_microstructure(
        MarketMicrostructureRequest(
            symbol="EURUSD",
            minutes_back=60,
            bucket_seconds=30,
            detail="full",
        ),
        gateway,
    )

    starts = [row["start_epoch"] for row in result["windows"]]
    assert starts == sorted(starts)
    assert result["windows_order"] == "chronological"
    assert result["liquidity_events_order"] == "spread_median_desc"
    assert [row["spread_median"] for row in result["liquidity_events"]] == pytest.approx([0.0005, 0.0003])
    assert all("start" in item and "end" in item for item in result["liquidity_events"])
    assert all("start_epoch" not in item for item in result["liquidity_events"])
    first_window = result["windows"][0]
    first_mids = np.asarray(
        [
            (row["bid"] + row["ask"]) / 2.0
            for row in gateway.tick_rows[: first_window["ticks"]]
        ],
        dtype=float,
    )
    expected_std = np.nanstd(np.diff(np.log(first_mids)))
    assert first_window[
        "mid_log_return_std_per_quote_update"
    ] == pytest.approx(expected_std)
    assert first_window["mid_return_observations"] == len(first_mids) - 1
    assert "mid_volatility" not in first_window
    assert result["units"]["mid_log_return_std_per_quote_update"] == (
        "decimal_log_return_stddev_per_quote_update"
    )


def test_microstructure_rejects_unknown_symbol_before_tick_fetch() -> None:
    gateway = FakeGateway()
    gateway.symbol_info = lambda _symbol: None
    gateway.copy_ticks_range = MagicMock()

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="NOTREAL", minutes_back=5), gateway
    )

    assert result["error_code"] == "symbol_not_found"
    assert result["related_tools"] == ["symbols_list"]
    gateway.copy_ticks_range.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minutes_back": 0},
        {
            "start": "2026-08-12T10:00:00Z",
            "end": "2026-08-12T10:00:00Z",
        },
        {
            "start": "2026-08-12T11:00:00Z",
            "end": "2026-08-12T10:00:00Z",
        },
    ],
)
def test_microstructure_request_rejects_invalid_windows(kwargs) -> None:
    with pytest.raises(ValueError):
        MarketMicrostructureRequest(symbol="EURUSD", **kwargs)


def test_microstructure_request_rejects_overflowing_minutes_back() -> None:
    with pytest.raises(ValidationError, match="less than or equal"):
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=999_999_999_999)


def test_execution_quality_request_rejects_unordered_window() -> None:
    with pytest.raises(ValueError, match="start must be earlier"):
        TradeExecutionQualityRequest(
            start="2026-08-12T10:00:00Z",
            end="2026-08-12T10:00:00Z",
        )


def test_microstructure_compact_output_omits_research_events() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(real_volume=True)

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60),
        gateway,
    )

    assert result["summary"]["feed_tier"] == "trade_volume"
    # In the short answer, spread was in pips here and in points there, and in units of the price in the longer one.
    assert "spread" not in result["summary"] and "unit" not in result["summary"]["spread_pips"]
    assert result["summary"]["spread_pips"]["latest"] == pytest.approx(1.0)
    assert result["summary"]["spread_pips"]["recent_5m_median"] == pytest.approx(1.0)
    assert result["summary"]["spread_pips"]["window_median"] == pytest.approx(1.0)
    assert result["summary"]["spread_pips"]["window_p95"] == pytest.approx(1.0)
    assert result["summary"]["spread_pips"]["regime"] == "near_window_median"
    assert result["summary"]["spread_pips"]["basis"] == "historical_tick_window_distribution"
    assert result["summary"]["spread_pips"]["source"] == "mt5.copy_ticks_range"
    assert result["window"]["source"] == "minutes_back"
    assert result["window"]["requested"] == {"minutes_back": 60}
    assert result["observed_window"]["start"].endswith("Z")
    assert result["observed_window"]["end"].endswith("Z")
    assert "liquidity_events" not in result
    assert "method_applicability" not in result
    assert set(result["data_quality"]) == {
        "quote_coverage",
        "invalid_partial_quote_ticks",
        "locked_quote_ticks",
        "latest_raw_update_quality",
        "truncated",
        "retained",
        "requested_start",
        "requested_end",
        "requested_duration_seconds",
        "observed_duration_seconds",
        "temporal_coverage_pct",
    }
    assert any("broker's tick feed" in warning for warning in result["warnings"])


def test_microstructure_spread_distribution_excludes_non_executable_snapshots() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(count=60)
    for index, row in enumerate(gateway.tick_rows):
        mid = (row["bid"] + row["ask"]) / 2.0
        if index < 30:
            row["bid"] = mid
            row["ask"] = mid - 0.00001
            row["flags"] = 6
        elif index < 40:
            row["bid"] = mid - 0.000005
            row["ask"] = mid + 0.000005
            row["flags"] = 2
        else:
            row["bid"] = mid - 0.00004
            row["ask"] = mid + 0.00004
            row["flags"] = 6

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=5),
        gateway,
    )

    assert result["summary"]["spread_pips"]["window_median"] == pytest.approx(0.8)
    assert result["data_quality"]["quote_coverage"] == 0.5
    assert result["data_quality"]["invalid_partial_quote_ticks"] == 30


def test_microstructure_compact_discloses_latest_tail_coverage() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(count=60, real_volume=True)

    result = analyze_microstructure(
        MarketMicrostructureRequest(
            symbol="EURUSD", minutes_back=5, max_ticks=20
        ),
        gateway,
    )

    quality = result["data_quality"]
    assert quality["truncated"] is True
    assert quality["retained"] == "latest"
    assert quality["requested_duration_seconds"] == 300.0
    assert quality["observed_duration_seconds"] == pytest.approx(19.0)
    assert quality["temporal_coverage_pct"] == pytest.approx(19.0 / 3.0)
    assert any("Only the newest ticks of the window were read" in item for item in result["warnings"])


def test_microstructure_untruncated_sparse_window_reports_elapsed_coverage() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(count=60, real_volume=True)

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=5, max_ticks=100),
        gateway,
    )

    quality = result["data_quality"]
    assert quality["truncated"] is False
    assert quality["observed_duration_seconds"] == pytest.approx(59.0)
    assert quality["temporal_coverage_pct"] == pytest.approx(59.0 / 3.0)
    assert any("less than 90%" in item for item in result["warnings"])


def test_microstructure_compact_distinguishes_latest_from_window_spread() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(count=900)
    for row in gateway.tick_rows[-300:]:
        mid = (row["bid"] + row["ask"]) / 2.0
        row["bid"] = mid - 0.00025
        row["ask"] = mid + 0.00025

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60),
        gateway,
    )

    spread = result["summary"]["spread_pips"]
    assert spread["window_median"] == pytest.approx(1.0)
    assert spread["latest"] == pytest.approx(5.0)
    assert spread["recent_5m_median"] == pytest.approx(5.0)
    assert spread["latest_as_of"].endswith("Z")
    assert spread["regime"] == "wider_than_window"
    assert spread["latest_to_window_median_ratio"] == pytest.approx(5.0)
    assert any("differs materially" in warning for warning in result["warnings"])


def test_microstructure_does_not_recount_last_trade_snapshots() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(real_volume=True)
    for row in gateway.tick_rows:
        row["last"] = 1.101
        row["volume_real"] = 5.0
        row["flags"] = 6
    gateway.tick_rows[0]["flags"] = 1032

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60, detail="standard"),
        gateway,
    )

    assert result["success"] is True
    assert result["summary"]["trade_count"] == 1
    assert result["data_quality"]["trade_tick_coverage"] == pytest.approx(1 / 200)


def test_microstructure_tick_rule_uses_immediately_preceding_trade() -> None:
    trades = pd.DataFrame({"last": [100.0, 101.0, 100.5]}, index=[0, 1, 2])
    prevailing_mid = pd.Series([100.0, 100.5, 100.5], index=[0, 1, 2])

    sides = _classify_trade_sides(trades, prevailing_mid)

    assert list(sides) == [0.0, 1.0, -1.0]


def test_microstructure_trade_sign_uses_preceding_quote() -> None:
    trades = pd.DataFrame({"last": [100.0, 101.0]}, index=[0, 1])
    contemporaneous_mid = pd.Series([100.0, 101.5], index=[0, 1])
    prevailing_mid = contemporaneous_mid.ffill().shift(1)

    sides = _classify_trade_sides(trades, prevailing_mid)

    assert list(sides) == [0.0, 1.0]


def test_microstructure_keeps_single_sided_quote_updates() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(real_volume=False)
    for index, row in enumerate(gateway.tick_rows):
        row["flags"] = 2 if index % 2 == 0 else 4

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60),
        gateway,
    )

    assert result["success"] is True
    assert result["data_quality"]["quote_coverage"] == pytest.approx(1.0)
    assert result["data_quality"]["invalid_partial_quote_ticks"] == 0


def test_tick_frame_keeps_distinct_same_timestamp_events() -> None:
    gateway = FakeGateway()
    epoch = _now() - 10
    gateway.tick_rows = [
        {
            "time": epoch,
            "time_msc": epoch * 1000,
            "bid": 1.1,
            "ask": 1.2,
            "last": 1.15,
            "volume": 5,
            "volume_real": 5.0,
            "flags": 1032,
        },
        {
            "time": epoch,
            "time_msc": epoch * 1000,
            "bid": 1.1,
            "ask": 1.2,
            "last": 1.15,
            "volume": 5,
            "volume_real": 5.0,
            "flags": 6,
        },
    ]

    frame, truncated = _tick_frame(
        gateway,
        "EURUSD",
        datetime.fromtimestamp(epoch - 1, tz=timezone.utc),
        datetime.fromtimestamp(epoch + 1, tz=timezone.utc),
        10,
    )

    assert truncated is False
    assert len(frame) == 2


def test_tick_frame_empty_result_retains_analysis_schema() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = []
    now = datetime.now(timezone.utc)

    frame, truncated = _tick_frame(gateway, "EURUSD", now, now, 10)

    assert truncated is False
    assert frame.empty
    assert {"epoch", "bid", "ask", "mid", "spread"}.issubset(frame.columns)


def test_microstructure_reports_closed_session_for_short_tick_stream(monkeypatch) -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks(3)
    monkeypatch.setattr(
        "mtdata.analytics.microstructure.closed_session_context",
        lambda *args, **kwargs: {
            "market_status": "closed",
            "market_status_reason": "weekend",
        },
    )

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60), gateway
    )

    assert result["error_code"] == "market_closed"
    assert result["ticks_available"] == 3
    assert result["minimum_ticks_required"] == 20
    assert result["window_mode"] == "relative"
    assert result["requested_start"].endswith("Z")
    assert result["requested_end"].endswith("Z")
    assert result["market_status_reason"] == "weekend"
    assert "--minutes-back" in result["remediation"]
    assert result["related_tools"] == ["market_status"]


def test_microstructure_short_explicit_window_has_supported_remediation(
    monkeypatch,
) -> None:
    gateway = FakeGateway()
    gateway.tick_rows = []
    monkeypatch.setattr(
        "mtdata.analytics.microstructure.closed_session_context",
        lambda *args, **kwargs: None,
    )

    result = analyze_microstructure(
        MarketMicrostructureRequest(
            symbol="EURUSD",
            start="2026-08-20T00:00:00Z",
            end="2026-08-20T01:00:00Z",
        ),
        gateway,
    )

    assert result["error_code"] == "insufficient_data"
    assert result["window_mode"] == "explicit"
    assert result["requested_start"] == "2026-08-20T00:00:00Z"
    assert result["requested_end"] == "2026-08-20T01:00:00Z"
    assert result["ticks_available"] == 0
    assert result["minimum_ticks_required"] == 20
    assert "--start" in result["remediation"]
    assert "--end" in result["remediation"]
    assert "bars" not in result["remediation"]
    assert "timeframe" not in result["remediation"]


def test_microstructure_uses_completed_session_window_when_weekend_is_closed(
    monkeypatch,
) -> None:
    gateway = FakeGateway()
    completed_end = datetime(2026, 7, 31, 21, tzinfo=timezone.utc)
    completed_start = completed_end - timedelta(minutes=60)
    rows = _ticks(30, start=int(completed_start.timestamp()))
    gateway.copy_ticks_range = lambda _symbol, start, _end, _flags: (
        rows if start == completed_start else []
    )
    monkeypatch.setattr(
        "mtdata.analytics.microstructure.closed_session_context",
        lambda *args, **kwargs: {
            "market_status": "closed",
            "market_status_reason": "weekend",
            "note": "Market is closed; showing the latest completed session tick stream.",
        },
    )
    monkeypatch.setattr(
        "mtdata.analytics.microstructure.forex_closure_window",
        lambda _now: (
            completed_end,
            datetime(2026, 8, 2, 21, tzinfo=timezone.utc),
        ),
    )

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60), gateway
    )

    assert result["success"] is True
    assert result["summary"]["ticks"] == 30
    assert result["market_status"] == "closed"
    assert any("completed-session" in warning for warning in result["warnings"])


def test_tick_frame_judges_quotes_by_their_prices_whatever_side_was_updated() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = [
        {"time": 1, "bid": 1.1, "ask": 1.1, "flags": 2},
        {"time": 2, "bid": 1.1, "ask": 1.1002, "flags": 2},
        {"time": 3, "bid": 1.2, "ask": 1.1, "flags": 2},
        {"time": 4, "bid": 1.2, "ask": 0.0, "flags": 6},
    ]

    frame, _ = _tick_frame(
        gateway,
        "EURUSD",
        datetime.fromtimestamp(0, tz=timezone.utc),
        datetime.fromtimestamp(4, tz=timezone.utc),
        100,
    )

    assert frame["spread_quality"].tolist() == ["two_sided", "two_sided", "inverted", "one_sided"]
    assert frame["spread_valid"].tolist() == [True, True, False, False]
    assert frame["spread"].tolist()[:2] == pytest.approx([0.0, 0.0002])
    assert frame["mid"].tolist()[:2] == pytest.approx([1.1, 1.1001])
    assert frame.loc[2:, ["mid", "spread"]].isna().all(axis=None)


def test_microstructure_reconciles_latest_crossed_update_with_live_quote() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks()
    latest = gateway.tick_rows[-1]
    latest["ask"] = latest["bid"] - 0.0001

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60),
        gateway,
    )

    spread = result["summary"]["spread_pips"]
    assert spread["latest"] == pytest.approx(2.0)
    assert spread["spread_valid"] is True
    assert spread["spread_quality"] == "two_sided"
    assert spread["raw_update_quality"] == "inverted"
    assert spread["source"] == "mt5.symbol_info_tick"
    assert spread["regime"] == "wider_than_window"
    assert spread["latest_to_window_median_ratio"] == pytest.approx(2.0)
    assert result["data_quality"]["latest_raw_update_quality"] == "inverted"
    assert any("canonical reconciled" in warning for warning in result["warnings"])


def test_microstructure_counts_a_live_quote_without_a_spread() -> None:
    gateway = FakeGateway()
    gateway.tick_rows = _ticks()
    latest = gateway.tick_rows[-1]
    latest["ask"] = latest["bid"]
    gateway.symbol_info_tick = lambda _symbol: SimpleNamespace(
        bid=latest["bid"],
        ask=latest["bid"],
        time=latest["time"],
    )

    result = analyze_microstructure(
        MarketMicrostructureRequest(symbol="EURUSD", minutes_back=60),
        gateway,
    )

    spread = result["summary"]["spread_pips"]
    assert spread["latest"] == 0.0
    assert spread["spread_valid"] is True
    assert spread["regime"] == "tighter_than_window"
    assert not any("not executable" in warning for warning in result["warnings"])


def test_execution_session_clock_tracks_london_new_york_dst_mismatch() -> None:
    winter = datetime(2026, 1, 12, 12, 30, tzinfo=timezone.utc)
    summer = datetime(2026, 7, 13, 12, 30, tzinfo=timezone.utc)

    assert market_session_label(winter, session_calendar="fx") == "london"
    assert market_session_label(summer, session_calendar="fx") == (
        "london_ny_overlap"
    )


def test_execution_quality_rejects_overflowing_minutes_back() -> None:
    with pytest.raises(ValidationError, match="less than or equal"):
        TradeExecutionQualityRequest(minutes_back=999_999_999_999)


@pytest.mark.parametrize(
    ("request_type", "kwargs"),
    [
        (
            MarketMicrostructureRequest,
            {
                "symbol": "EURUSD",
                "start": "2026-08-12T10:00:00Z",
                "end": "2026-08-12T11:00:00Z",
                "minutes_back": 30,
            },
        ),
        (
            TradeExecutionQualityRequest,
            {
                "start": "2026-08-12T10:00:00Z",
                "end": "2026-08-12T11:00:00Z",
                "minutes_back": 30,
            },
        ),
    ],
)
def test_analytics_requests_reject_conflicting_time_controls(
    request_type,
    kwargs,
) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        request_type(**kwargs)


@pytest.mark.parametrize("magic", [-1, 1 << 64])
def test_execution_quality_request_rejects_magic_outside_mt5_domain(magic) -> None:
    with pytest.raises(ValueError):
        TradeExecutionQualityRequest(magic=magic)


def test_execution_quality_request_accepts_mt5_magic_boundaries() -> None:
    assert TradeExecutionQualityRequest(magic=0).magic == 0
    assert TradeExecutionQualityRequest(magic=(1 << 64) - 1).magic == (1 << 64) - 1


def test_analytics_window_expands_date_only_end_through_utc_day() -> None:
    start, end = _window("2026-08-13", "2026-08-13", 60)

    assert start == datetime(2026, 8, 13, tzinfo=timezone.utc)
    assert end == datetime(2026, 8, 13, 23, 59, 59, 999999, tzinfo=timezone.utc)


def test_analytics_window_keeps_explicit_equal_instants_invalid() -> None:
    with pytest.raises(ValueError, match="start must be earlier than end"):
        _window(
            "2026-08-13T10:00:00Z",
            "2026-08-13T10:00:00Z",
            60,
        )


def test_microstructure_rejects_future_only_history_window() -> None:
    gateway = FakeGateway()
    gateway.copy_ticks_range = MagicMock()
    result = analyze_microstructure(
        MarketMicrostructureRequest(
            symbol="EURUSD",
            start="2028-01-01T10:00:00Z",
            end="2028-01-01T11:00:00Z",
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "future_date_range"
    assert "at or before" in result["remediation"]
    gateway.copy_ticks_range.assert_not_called()


def test_execution_quality_request_accepts_one_sided_explicit_window() -> None:
    start_only = TradeExecutionQualityRequest(start="2026-08-24T10:00:00Z")
    end_only = TradeExecutionQualityRequest(end="2026-08-24T11:00:00Z")

    assert start_only.start == "2026-08-24T10:00:00Z"
    assert start_only.end is None
    assert end_only.start is None
    assert end_only.end == "2026-08-24T11:00:00Z"


def test_portfolio_risk_marks_empty_position_book() -> None:
    gateway = FakeGateway()
    gateway.positions = []
    gateway.account_info = lambda: SimpleNamespace(equity=12_345.67, currency="USD")

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(),
        gateway,
    )

    assert result["success"] is True
    assert result["empty"] is True
    assert result["status"] == "no_open_positions"
    assert result["portfolio_status"] == "no_open_positions"
    assert result["actionability"] == "informational_no_exposure"
    assert result["positions"] == 0
    assert result["equity"] == 12_345.67
    assert result["currency"] == "USD"
    assert result["valuation_time"].endswith("Z")
    assert result["model_context"]["valuation_time"] == result["valuation_time"]
    assert result["model_context"]["valuation_basis"] == (
        "account_snapshot_no_position_marks"
    )
    assert result["risk"] == []
    assert result["timeframe"] == "D1"
    assert result["model_context"]["random_seed"] == 42


@pytest.mark.parametrize(
    ("volume", "nearest"),
    [
        (0.0001, 0.01),
        (0.015, 0.01),
        (201.0, 200.0),
    ],
)
def test_portfolio_risk_rejects_invalid_proposed_broker_volume_before_history(
    volume: float,
    nearest: float,
) -> None:
    gateway = FakeGateway()
    gateway.copy_rates_from_pos = MagicMock()

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            proposed_trade={
                "symbol": "EURUSD",
                "side": "buy",
                "volume": volume,
            },
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "invalid_proposed_trade_volume"
    assert result["field"] == "proposed_trade.volume"
    assert result["requested_volume"] == volume
    assert result["constraints"] == {
        "volume_min": 0.01,
        "volume_max": 200.0,
        "volume_step": 0.01,
    }
    assert result["nearest_valid_volume"] == nearest
    gateway.copy_rates_from_pos.assert_not_called()


def test_portfolio_risk_resolves_and_accepts_valid_proposed_broker_volume() -> None:
    gateway = FakeGateway()

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            proposed_trade={
                "symbol": "eur/usd",
                "side": "buy",
                "volume": 0.01,
            },
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["summary"]["positions_after_proposed"] == 1
    proposed = result["proposed_trade"]
    assert proposed["symbol"] == "EURUSD"
    assert proposed["side"] == "buy"
    assert proposed["volume"] == 0.01
    assert proposed["model_status"] == "modeled"
    assert "model_status_reason" not in proposed
    assert result["data_quality"]["proposed_trade_modeled"] is True
    assert proposed["margin_required"] == 10.0
    assert proposed["symbol_input"] == "EUR/USD"
    assert proposed["mark_price"] == pytest.approx(1.1001)
    assert proposed["mark_price_basis"] == "ask"
    assert proposed["quote_time"]


def test_portfolio_risk_same_symbol_proposal_keeps_base_exposure() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]
    common = {
        "lookback": 300,
        "horizon_bars": [1],
        "confidence": [0.95],
        "method": "bootstrap_historical",
        "simulations": 500,
        "seed": 42,
    }

    baseline = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", **common),
        gateway,
    )["risk"][0]
    proposed = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            **common,
            proposed_trade={
                "symbol": "EURUSD",
                "side": "buy",
                "volume": 0.01,
            },
        ),
        gateway,
    )["risk"][0]

    assert proposed["before_cvar"] == pytest.approx(baseline["cvar"])
    assert proposed["incremental_cvar"] == pytest.approx(
        proposed["cvar"] - baseline["cvar"]
    )


def test_portfolio_risk_unmodeled_proposal_omits_incremental_cvar() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]
    gateway.bar_rows["GBPUSD"] = _bars(50)

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            seed=42,
            allow_partial=True,
            proposed_trade={
                "symbol": "GBPUSD",
                "side": "buy",
                "volume": 0.01,
            },
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["proposed_trade"]["model_status"] == "unmodeled"
    assert (
        result["proposed_trade"]["model_status_reason"]
        == "insufficient_return_history"
    )
    assert result["data_quality"]["proposed_trade_modeled"] is False
    assert result["data_quality"]["symbols_omitted"] == ["GBPUSD"]
    assert all("before_cvar" not in row for row in result["risk"])
    assert all("incremental_cvar" not in row for row in result["risk"])
    assert any(
        "incremental CVaR is unavailable" in warning
        for warning in result["warnings"]
    )


def test_portfolio_risk_rejects_unknown_position_side() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 99,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "portfolio_pricing_incomplete"
    assert result["failures"] == [
        {
            "symbol": "EURUSD",
            "ticket": 1,
            "reason": "unknown position side: 99",
        }
    ]


def test_portfolio_mark_freshness_is_aggregated_by_symbol() -> None:
    gateway = FakeGateway()
    calls = []

    def _tick(symbol):
        calls.append(symbol)
        return SimpleNamespace(bid=1.0999, ask=1.1001, time=_now())

    gateway.symbol_info_tick = _tick
    context = _portfolio_mark_context(
        gateway,
        [
            {"ticket": 1, "symbol": "EURUSD"},
            {"ticket": 2, "symbol": "EURUSD"},
            {"ticket": 3, "symbol": "GBPUSD"},
        ],
    )

    assert calls == ["EURUSD", "GBPUSD"]
    assert [
        (row["symbol"], row["positions"])
        for row in context["mark_freshness"]
    ] == [("EURUSD", 2), ("GBPUSD", 1)]


def test_empty_portfolio_marks_are_not_subject_to_live_quote_gate() -> None:
    context = _portfolio_mark_context(FakeGateway(), [])

    assert context["mark_freshness_status"] == "not_applicable"
    assert context["valuation_basis"] == "no_position_marks"
    assert "usable_for_live_trading" not in context


def test_portfolio_mark_conflict_uses_canonical_execution_gate() -> None:
    gateway = FakeGateway()
    now = _now()
    gateway.symbol_info_tick = lambda _symbol: SimpleNamespace(
        bid=1.1000,
        ask=1.1002,
        time=now,
        time_msc=now * 1000,
    )
    gateway.tick_rows = [
        {
            "bid": 1.1001,
            "ask": 1.1003,
            "time": now,
            "time_msc": now * 1000,
        }
    ]

    context = _portfolio_mark_context(
        gateway,
        [{"ticket": 1, "symbol": "EURUSD"}],
    )

    assert context["usable_for_live_trading"] is True
    assert context["mark_freshness"][0]["quote_source_conflict"]
    assert context["unusable_marks"] == []


def test_portfolio_risk_compact_keeps_quote_conflict_warning() -> None:
    gateway = FakeGateway()
    now = _now()
    gateway.symbol_info_tick = lambda _symbol: SimpleNamespace(
        bid=1.1000,
        ask=1.1002,
        time=now,
        time_msc=now * 1000,
    )
    gateway.tick_rows = [
        {
            "bid": 1.1001,
            "ask": 1.1003,
            "time": now,
            "time_msc": now * 1000,
        }
    ]
    gateway.positions = [
        {"ticket": 1, "symbol": "EURUSD", "type": 0, "volume": 1.0, "price_current": 1.1},
    ]

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            detail="compact",
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["warnings"]
    assert any(str(warning).startswith("EURUSD:") for warning in result["warnings"])
    marks = result["model_context"]["mark_freshness"]
    assert marks[0]["symbol"] == "EURUSD"
    assert marks[0]["warning"]
    assert "quote_source_state" in marks[0]
    assert "quote_source_conflict" not in marks[0]


def test_portfolio_risk_accepts_long_short_proposed_side() -> None:
    gateway = FakeGateway()

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            proposed_trade={
                "symbol": "EURUSD",
                "side": "long",
                "volume": 0.01,
            },
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["proposed_trade"]["side"] == "buy"
    assert result["proposed_trade"]["mark_price_basis"] == "ask"


def test_portfolio_risk_bootstrap_historical_omits_unused_ewma_half_life() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {"ticket": 1, "symbol": "EURUSD", "type": 0, "volume": 1.0, "price_current": 1.1},
    ]

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            method="bootstrap_historical",
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["method"] == "bootstrap_historical"
    assert result["model_context"]["scenario_generation"] == "historical_windows"
    # Every past window is used once, so neither filtering nor sampling applies.
    assert not {"ewma_half_life", "simulations", "random_seed"} & set(result["model_context"])


def test_portfolio_risk_bootstrap_historical_rejects_non_default_ewma_half_life() -> None:
    with pytest.raises(ValidationError, match="filtered_historical"):
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            method="bootstrap_historical",
            ewma_half_life=90.0,
        )


def test_portfolio_risk_reconciles_component_expected_shortfall() -> None:
    gateway = FakeGateway()
    gateway.account_info = lambda: SimpleNamespace(currency="USD", equity=25000.0)
    gateway.positions = [
        {"ticket": 1, "symbol": "EURUSD", "type": 0, "volume": 1.0, "price_current": 1.1},
        {"ticket": 2, "symbol": "GBPUSD", "type": 1, "volume": 0.5, "price_current": 1.1},
    ]
    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", lookback=300, horizon_bars=[1], confidence=[0.95], simulations=500),
        gateway,
    )
    assert result["success"] is True
    assert result["currency"] == "USD"
    assert result["equity"] == 25000.0
    row = result["risk"][0]
    component_total = sum(item["value"] for item in row["component_cvar"])
    assert component_total == pytest.approx(row["cvar"], abs=0.011)
    assert row["var_pct_of_equity"] == pytest.approx(row["var"] / 25000.0 * 100.0, abs=1e-4)
    assert row["cvar_pct_of_equity"] == pytest.approx(row["cvar"] / 25000.0 * 100.0, abs=1e-4)
    assert sum(item["pct_of_equity"] for item in row["component_cvar"]) == pytest.approx(
        row["cvar_pct_of_equity"], abs=2e-4,
    )
    assert "correlation_to_one_loss_proxy" not in result["stresses"]
    assert result["stresses"]["perfect_positive_correlation_1sigma"][0]["horizon_bars"] == 1
    stress = result["stresses"]["two_times_worst_simulated_loss"][0]
    assert stress["horizon_bars"] == 1
    assert stress["basis"] == "2 * worst_simulated_pnl"
    assert result["stresses"]["two_times_worst_simulated_loss_worst_across_horizons"] == (
        stress
    )
    assert "volatility_double_worst_pnl" not in result["stresses"]
    assert result["timeframe"] == "H1"
    assert [text.split(" until ")[0] for text in result["holding_periods"]] == ["1 H1 bar, 1h 0m"]
    assert result["model_context"] == {
        "timeframe": "H1",
        "horizon_bars": [1],
        "lookback": 300,
        "confidence_levels": [0.95],
        "simulations": 500,
        "ewma_half_life": 30.0,
        "scenario_generation": "filtered_historical_simulation",
        "random_seed": 42,
        "completion_policy": "fail_closed",
        "valuation_time": result["model_context"]["valuation_time"],
        "valuation_basis": "live_position_marks_with_completed_bar_return_history",
        "data_stale": False,
        "usable_for_live_trading": True,
        "marks_evaluated": 2,
        "unusable_marks": [],
        "aligned_returns": result["summary"]["aligned_rows"],
        "data_start": result["model_context"]["data_start"],
        "data_end": result["model_context"]["data_end"],
    }
    assert datetime.fromisoformat(
        result["model_context"]["valuation_time"].replace("Z", "+00:00")
    ).tzinfo == timezone.utc
    assert "mark_freshness" not in result["model_context"]
    assert "as_of" not in result["model_context"]


def test_portfolio_risk_fails_closed_on_unusable_material_mark() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]
    stale_mark_time = _now() - 3_600
    gateway.symbol_info_tick = lambda symbol: SimpleNamespace(
        bid=1.0999,
        ask=1.1001,
        time=stale_mark_time,
    )
    gateway.tick_rows = _ticks(10, start=stale_mark_time - 10)

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "portfolio_mark_unusable"
    assert result["failures"][0]["stage"] == "mark_freshness"
    assert result["model_context"]["usable_for_live_trading"] is False
    assert "risk" not in result


def test_portfolio_risk_partial_mode_omits_unusable_mark() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        },
        {
            "ticket": 2,
            "symbol": "GBPUSD",
            "type": 1,
            "volume": 0.5,
            "price_current": 1.1,
        },
    ]
    now = _now()
    stale = now - 3_600

    def _tick(symbol: str):
        return SimpleNamespace(
            bid=1.0999,
            ask=1.1001,
            time=now if symbol == "EURUSD" else stale,
        )

    def _copy_ticks(symbol, start, end, flags):
        timestamp = now if symbol == "EURUSD" else stale
        return [
            {
                "time": timestamp,
                "time_msc": timestamp * 1000,
                "bid": 1.0999,
                "ask": 1.1001,
            }
        ]

    gateway.symbol_info_tick = _tick
    gateway.copy_ticks_range = _copy_ticks

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            allow_partial=True,
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["data_quality"]["symbols_modeled"] == ["EURUSD"]
    assert result["data_quality"]["symbols_omitted"] == ["GBPUSD"]
    assert result["data_quality"]["mark_omissions"][0]["symbol"] == "GBPUSD"
    assert any("non-live marks" in warning for warning in result["warnings"])


def test_portfolio_risk_horizons_share_one_stable_calibration_window() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {"ticket": 1, "symbol": "EURUSD", "type": 0, "volume": 1.0, "price_current": 1.1},
        {"ticket": 2, "symbol": "GBPUSD", "type": 1, "volume": 0.5, "price_current": 1.1},
    ]

    common = dict(
        lookback=300,
        confidence=[0.95],
        method="bootstrap_historical",
        simulations=500,
        seed=7,
    )
    short = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", horizon_bars=[1, 5], **common),
        gateway,
    )
    long = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", horizon_bars=[1, 50], **common),
        gateway,
    )

    assert short["model_context"]["aligned_returns"] == 300
    assert long["model_context"]["aligned_returns"] == 300
    short_one = next(row for row in short["risk"] if row["horizon_bars"] == 1)
    long_one = next(row for row in long["risk"] if row["horizon_bars"] == 1)
    assert short_one == long_one
    assert short_one["calibration_observations"] == 300
    assert short_one["horizon_windows_available"] == 300


def test_portfolio_risk_converts_log_scenarios_to_simple_return_pnl() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]
    bars = _bars(130)
    price = 2.0
    for row in bars:
        row["open"] = price
        price *= 0.99
        row["close"] = price
        row["high"] = row["open"]
        row["low"] = price
    gateway.bar_rows["EURUSD"] = bars

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=120,
            horizon_bars=[2],
            confidence=[0.95],
            method="bootstrap_historical",
            simulations=500,
        ),
        gateway,
    )

    sensitivity = 110_010.0
    expected_two_bar_pnl = sensitivity * ((0.99**2) - 1.0)
    assert result["risk"][0]["worst_simulated_pnl"] == pytest.approx(
        expected_two_bar_pnl
    )
    assert result["stresses"]["worst_historical_bar_pnl"] == pytest.approx(
        sensitivity * -0.01
    )


def test_portfolio_risk_fails_closed_when_symbol_history_is_missing() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {"ticket": 1, "symbol": "EURUSD", "type": 0, "volume": 1.0, "price_current": 1.1},
        {"ticket": 2, "symbol": "GBPUSD", "type": 1, "volume": 0.5, "price_current": 1.1},
    ]
    gateway.bar_rows["GBPUSD"] = _bars(50)

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "portfolio_pricing_incomplete"
    assert result["failures"] == [
        {
            "symbol": "GBPUSD",
            "stage": "return_history",
            "bars_available": 50,
            "bars_required": 101,
            "returns_available": 49,
            "returns_required": 100,
            "reason": "insufficient completed return history",
        }
    ]


def test_portfolio_risk_rejects_unknown_proposed_symbol() -> None:
    gateway = FakeGateway()
    gateway.symbol_info = lambda symbol: None

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            proposed_trade={
                "symbol": "NOPE",
                "side": "buy",
                "volume": 0.01,
            },
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "symbol_not_found"
    assert result["symbol"] == "NOPE"


def test_portfolio_risk_fails_closed_when_pricing_unavailable() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]
    gateway.order_calc_profit = lambda *args, **kwargs: None

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "portfolio_pricing_incomplete"
    assert result["failures"][0]["symbol"] == "EURUSD"


def test_portfolio_risk_fails_closed_when_aligned_history_is_short() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        },
        {
            "ticket": 2,
            "symbol": "GBPUSD",
            "type": 1,
            "volume": 0.5,
            "price_current": 1.1,
        },
    ]
    eurusd = _bars(200)
    gbpusd = _bars(200)
    for row in gbpusd:
        row["time"] -= 1_800
    gateway.bar_rows["EURUSD"] = eurusd
    gateway.bar_rows["GBPUSD"] = gbpusd

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "insufficient_data"
    assert result["aligned_rows"] == 0
    assert "Use timeframe D1" in result["error"]


def test_portfolio_risk_fails_closed_when_partial_history_leaves_no_series() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {
            "ticket": 1,
            "symbol": "EURUSD",
            "type": 0,
            "volume": 1.0,
            "price_current": 1.1,
        }
    ]
    gateway.bar_rows["EURUSD"] = _bars(50)

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            allow_partial=True,
        ),
        gateway,
    )

    assert result["success"] is False
    assert result["error_code"] == "insufficient_data"
    assert result["failures"][0]["symbol"] == "EURUSD"


def test_portfolio_risk_discloses_history_omissions_in_partial_mode() -> None:
    gateway = FakeGateway()
    gateway.positions = [
        {"ticket": 1, "symbol": "EURUSD", "type": 0, "volume": 1.0, "price_current": 1.1},
        {"ticket": 2, "symbol": "GBPUSD", "type": 1, "volume": 0.5, "price_current": 1.1},
    ]
    gateway.bar_rows["GBPUSD"] = _bars(50)

    result = decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=300,
            horizon_bars=[1],
            confidence=[0.95],
            simulations=500,
            allow_partial=True,
        ),
        gateway,
    )

    assert result["success"] is True
    assert result["summary"]["symbols"] == 1
    assert result["summary"]["symbols_requested"] == 2
    assert result["data_quality"]["symbols_modeled"] == ["EURUSD"]
    assert result["data_quality"]["symbols_omitted"] == ["GBPUSD"]
    assert result["data_quality"]["history_failures"][0]["symbol"] == "GBPUSD"
    assert any("allow_partial=true" in warning for warning in result["warnings"])


