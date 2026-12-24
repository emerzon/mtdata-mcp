"""Compact status distinguishes displayed quotes from blocked submission ticks."""

from datetime import datetime, timezone
from inspect import unwrap
from types import SimpleNamespace

import pytest

from mtdata.core import market_status
from mtdata.core._mcp_tools import shape_public_tool_output


@pytest.mark.parametrize("mode", [True, 1.5, 4.1, "not full", "no longer active", "shortage", []])
def test_ambiguous_trade_modes_cannot_grant_opening_permission(mode):
    gateway = SimpleNamespace(SYMBOL_TRADE_MODE_FULL=4, SYMBOL_TRADE_MODE_LONGONLY=1)
    result = market_status._symbol_trade_mode_status(gateway, mode)
    assert result["status"] == "unknown"
    assert result["can_open_new_positions"] is None


@pytest.mark.parametrize("mode", ["SYMBOL_TRADE_MODE_LONGONLY", "long only", "long_only", "1", 1])
def test_status_recognizes_complete_broker_trade_modes(mode):
    gateway = SimpleNamespace(SYMBOL_TRADE_MODE_LONGONLY=1)
    assert market_status._symbol_trade_mode_status(gateway, mode)["status"] == "long_only"


def test_schedule_confidence_counts_unique_minutes_within_the_query():
    now = datetime(2026, 7, 30, 12, tzinfo=timezone.utc)
    epoch = now.timestamp()
    rows = [{"time": epoch - 60}] * 20 + [
        {"time": epoch}, {"time": epoch + 2 * 86400}, {"time": epoch - 12 * 86400},
    ]
    result = market_status._infer_symbol_schedule_from_recent_candles(
        "EURUSD", SimpleNamespace(copy_rates_range=lambda *args: rows), now_utc=now,
    )
    assert result["candles_analyzed"] == 2
    assert result["confidence"] == "low"
    assert result["trades_on_weekends"] is False
    assert result["active_intervals_utc"] == {"thursday": ["11:59-12:01"]}


@pytest.mark.parametrize("query", ["EURUSDm", " EURUSDm,eurusdm, ", "EURUSDm,US500.cash"])
def test_status_preserves_terminal_spelling_without_symbol_discovery(monkeypatch, query):
    queries = []

    def info(symbol):
        if symbol not in queries:
            queries.append(symbol)
        return SimpleNamespace(name=symbol, trade_mode=4) if symbol in {"EURUSDm", "US500.cash"} else None

    gateway = SimpleNamespace(
        ensure_connection=lambda: None, symbol_info=info, symbol_info_tick=lambda _: None,
        copy_rates_range=lambda *args: [], SYMBOL_TRADE_MODE_FULL=4,
    )
    monkeypatch.setattr(market_status, "create_mt5_gateway", lambda **kw: gateway)
    result = unwrap(market_status.market_status)(symbol=query)
    assert result["success"] is True
    assert queries == (["EURUSDm", "US500.cash"] if "US500" in query else ["EURUSDm"])


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_market_status_counts_permissions_before_compaction(monkeypatch, detail):
    def status(symbol, **kwargs):
        if symbol == "missing":
            return {"error": "symbol unavailable"}
        return {"symbol": symbol, "can_open_new_positions": {"live": True, "closed": False}.get(symbol)}

    monkeypatch.setattr(market_status, "_check_symbol_market_status", status)
    result = market_status._check_symbol_market_status_batch(
        ["live", "closed", "unknown", "missing"], detail=detail, timezone_display="utc", gateway=object(),
    )
    assert (result["can_open_count"], result["cannot_open_count"], result["unknown_count"]) == (1, 1, 2)
    assert result["summary"].startswith("1/3")
    assert result["failed_count"] == 1


def test_status_retains_healthy_symbols_when_another_lookup_raises(monkeypatch):
    def status(symbol, **kwargs):
        if symbol == "bad":
            raise RuntimeError("terminal read failed")
        return {"symbol": symbol, "can_open_new_positions": True}

    monkeypatch.setattr(market_status, "_check_symbol_market_status", status)
    result = market_status._check_symbol_market_status_batch(
        ["bad", "ok"], detail="compact", timezone_display="utc", gateway=object(),
    )
    assert result["partial_failure"] and result["can_open_count"] == 1
    assert result["failed_items"][0]["symbol"] == "bad"


@pytest.mark.parametrize("partial, allow", [(True, True), (True, False), (False, True)])
def test_venue_outages_cannot_prove_global_closure(monkeypatch, partial, allow):
    def status(venue, now):
        if not partial or venue == "NYSE":
            raise RuntimeError("calendar unavailable")
        return {"venue": venue, "status": "closed", "reason": "weekend"}

    monkeypatch.setattr(market_status, "_check_market_status", status)
    monkeypatch.setattr(market_status, "_get_upcoming_holidays", lambda _: [])
    result = unwrap(market_status.market_status)(region="us", allow_partial=allow)
    assert result["success"] is (partial and allow)
    assert result["partial_failure"] is partial
    assert result["failed_count"] == (1 if partial else 2)
    assert "global_status" not in result


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("old_cached_quote", [False, True])
def test_symbol_status_preserves_submission_quote_blocker(monkeypatch, detail, old_cached_quote):
    now = datetime(2026, 7, 30, 12, tzinfo=timezone.utc)
    epoch = now.timestamp()

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.replace(tzinfo=None) if tz is None else now.astimezone(tz)

    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        TIMEFRAME_M1=1,
        SYMBOL_TRADE_MODE_FULL=4,
        SYMBOL_TRADE_MODE_DISABLED=0,
        SYMBOL_TRADE_MODE_CLOSEONLY=3,
        SYMBOL_TRADE_MODE_LONGONLY=1,
        SYMBOL_TRADE_MODE_SHORTONLY=2,
        ensure_connection=lambda: None,
        symbol_info=lambda symbol: SimpleNamespace(name=symbol, visible=True, trade_mode=4),
        symbol_info_tick=lambda _symbol: SimpleNamespace(
            time=epoch - 75 if old_cached_quote else epoch - 1,
            bid=100.1, ask=100.2,
        ),
        copy_ticks_range=lambda *_args: [{"time": epoch - 1, "bid": 100.1, "ask": 100.2}],
        copy_rates_range=lambda *_args: [],
    )
    monkeypatch.setattr(market_status, "datetime", FixedDateTime)
    monkeypatch.setattr(market_status, "broker_now", lambda: now)
    monkeypatch.setattr(market_status, "create_mt5_gateway", lambda **kwargs: gateway)
    result = unwrap(market_status.market_status)(symbol="BTCUSD", detail=detail)
    quote = result["tick"] if detail == "full" else result
    assert quote["tick_freshness"] == "live"
    assert quote["send_path_tick_fresh"] is (not old_cached_quote)
    assert quote["usable_for_live_trading"] is (not old_cached_quote)
    if old_cached_quote:
        assert result["reason"] == "submission_tick_not_fresh"
        assert "stale (75.0s old" in quote["send_path_freshness_error"]
        assert quote["send_path_freshness_error"] in quote["warning"]
        assert quote["quote_source"] == "mt5.copy_ticks_range"
        assert quote["symbol_info_tick_time_epoch"] == epoch - 75
        assert quote["usable_for_live_trading_basis"] == "submission_tick_freshness_required"
    else:
        assert "send_path_freshness_error" not in quote
    if detail == "compact" and old_cached_quote:
        public = shape_public_tool_output(result, tool_name="market_status", detail=detail)
        assert public["send_path_tick_fresh"] is False
        assert public["send_path_freshness_error"] == quote["send_path_freshness_error"]
        assert public["quote_source"] == "mt5.copy_ticks_range"
        assert public["symbol_info_tick_time_epoch"] == epoch - 75
        assert any("stale (75.0s old" in warning["message"] for warning in public["warnings"])
