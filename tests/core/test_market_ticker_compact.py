from inspect import unwrap
from time import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mtdata.core import market_depth
from mtdata.core.market_depth import _compact_market_ticker_payload


@pytest.mark.parametrize("digits", [None, True, 1.5, float("inf"), 99999])
def test_unknown_precision_keeps_observed_ticker_and_selected_prices(monkeypatch, digits):
    monkeypatch.setattr(market_depth, "ensure_mt5_connection_or_raise", lambda: None)
    with patch.object(market_depth, "mt5") as mt5:
        mt5.symbol_select.return_value = True
        mt5.symbol_info.return_value = SimpleNamespace(digits=digits, point=0.00001)
        mt5.symbol_info_tick.return_value = SimpleNamespace(time=time(), bid=1.15223, ask=1.15224)
        ticker = unwrap(market_depth.market_ticker)
        quote = ticker("EURUSD", detail="full")
        mid = ticker("EURUSD", price_field="mid", detail="full")
    assert quote["bid"] == 1.15223 and quote["ask"] == 1.15224
    assert quote["mid"] == mid["price"] == 1.152235
    assert quote.get("price_precision") is mid.get("price_precision") is None


@pytest.mark.parametrize("depth", [False, True])
def test_quote_stream_can_supply_analysis_prices_without_a_submission_tick(monkeypatch, depth):
    monkeypatch.setattr(market_depth, "ensure_mt5_connection_or_raise", lambda: None)
    with patch.object(market_depth, "mt5") as mt5:
        mt5.symbol_select.return_value = True
        mt5.symbol_info.return_value = SimpleNamespace(digits=2, point=0.01)
        mt5.symbol_info_tick.return_value = None
        mt5.market_book_add.return_value = False
        mt5.market_book_get.return_value = []
        mt5.copy_ticks_range.return_value = [{"time": time() - 1, "bid": 100, "ask": 101}]
        result = (market_depth._market_depth_fetch_impl("BTCUSD") if depth else
                  unwrap(market_depth.market_ticker)("BTCUSD", detail="full"))
    assert (result["data"] if depth else result)["bid"] == 100
    assert result["quote_source"] == "mt5.copy_ticks_range"
    assert result["send_path_tick_fresh"] is False
    assert result["usable_for_live_trading"] is False


@pytest.mark.parametrize("volume", [True, 1.5, -2, "invalid", float("inf")])
def test_invalid_quote_volume_neither_fabricates_a_count_nor_hides_the_quote(monkeypatch, volume):
    monkeypatch.setattr(market_depth, "ensure_mt5_connection_or_raise", lambda: None)
    with patch.object(market_depth, "mt5") as mt5:
        mt5.symbol_select.return_value = True
        mt5.symbol_info.return_value = SimpleNamespace(digits=2, point=0.01)
        mt5.symbol_info_tick.return_value = SimpleNamespace(time=time(), bid=99, ask=100, volume=volume)
        mt5.market_book_add.return_value = False
        mt5.market_book_get.return_value = []
        quote = unwrap(market_depth.market_ticker)("BTCUSD", detail="full")
        fallback = market_depth._market_depth_fetch_impl("BTCUSD")
    assert quote["bid"] == fallback["data"]["bid"] == 99
    assert quote.get("tick_volume") is fallback["data"].get("volume") is None


@pytest.mark.parametrize("invalid", [True, 0, -1, float("nan")])
def test_ticker_requires_a_price_even_when_the_tick_has_a_clock(monkeypatch, invalid):
    monkeypatch.setattr(market_depth, "ensure_mt5_connection_or_raise", lambda: None)
    with patch.object(market_depth, "mt5") as mt5:
        mt5.symbol_select.return_value = True
        mt5.symbol_info.return_value = SimpleNamespace(digits=2, point=0.01)
        tick = SimpleNamespace(bid=invalid, ask=0, last=invalid, time=1700000000)
        mt5.symbol_info_tick.return_value = tick
        ticker = unwrap(market_depth.market_ticker)
        assert ticker("BTCUSD")["error_code"] == "market_ticker_quote_unavailable"
        mt5.market_book_add.return_value = False
        mt5.market_book_get.return_value = []
        fallback = market_depth._market_depth_fetch_impl("BTCUSD")
        assert fallback["capabilities"]["quote_available"] is False
        assert fallback["usable_for_live_trading"] is False
        tick.ask = 101
        assert ticker("BTCUSD", price_field="bid")["error_code"] == "market_ticker_price_unavailable"


def test_compact_ticker_keeps_absolute_spread_for_non_forex_quotes() -> None:
    result = _compact_market_ticker_payload(
        {
            "success": True,
            "symbol": "XAUUSD",
            "point": 0.01,
            "bid": 4061.0,
            "ask": 4061.15,
            "spread": 0.15,
            "spread_points": 15.0,
            "spread_pct": 0.003694,
            "contract_size": 100.0,
            "lot_definition": "1 broker lot equals contract_size contract units.",
            "pricing_basis": "per_1_lot_estimate",
            "units": {"spread": "absolute_price", "lot": "broker_lot"},
        }
    )

    assert result["spread"] == 0.15
    assert result["spread_points"] == 15.0
    assert result["spread_pct"] == 0.003694
    assert result["point"] == 0.01
    assert "spread_pips" not in result
    assert "contract_size" not in result
    assert "lot_definition" not in result
    assert "pricing_basis" not in result
    assert result["units"] == {"spread": "absolute_price"}


def test_compact_ticker_keeps_mt5_source() -> None:
    result = _compact_market_ticker_payload(
        {
            "success": True,
            "symbol": "EURUSD",
            "bid": 1.16543,
            "ask": 1.16548,
            "source": {
                "provider": "mt5",
                "broker_company": "Raw Trading Ltd",
                "server": "ICMarketsSC-Demo",
            },
        }
    )

    assert result["source"]["provider"] == "mt5"
    assert result["source"]["server"] == "ICMarketsSC-Demo"


def test_compact_ticker_preserves_delayed_freshness_label() -> None:
    result = _compact_market_ticker_payload(
        {
            "success": True,
            "symbol": "EURUSD",
            "quote_as_of": "2026-08-18T17:45:25Z",
            "freshness": "delayed, tick 1m 3s ago",
            "freshness_state": "delayed",
            "data_age_seconds": 63.0,
            "data_stale": True,
            "usable_for_live_trading": False,
        }
    )

    assert result["freshness"] == "delayed, tick 1m 3s ago"
    assert result["quote_as_of"] == "2026-08-18T17:45:25Z"
    assert result["freshness_state"] == "delayed"
    assert result["data_stale"] is True


def test_compact_ticker_preserves_future_timestamp_cause() -> None:
    result = _compact_market_ticker_payload(
        {
            "success": True,
            "symbol": "GBPSGD",
            "freshness": "stale, tick 0s ago",
            "freshness_state": "stale",
            "freshness_reason": "future_timestamp",
            "data_age_seconds": 0.0,
            "usable_for_live_trading": False,
            "timestamp_in_future": True,
            "timestamp_skew_seconds": 6.913,
            "timestamp_warning": "Correct MT5 clock alignment before trading.",
            "warning": "Correct MT5 clock alignment before trading.",
        }
    )

    assert result["freshness_reason"] == "future_timestamp"
    assert result["timestamp_in_future"] is True
    assert result["timestamp_skew_seconds"] == 6.913
    assert result["timestamp_warning"] == "Correct MT5 clock alignment before trading."
    assert "warning" not in result


def test_symbol_selection_does_not_report_success_as_an_error_detail() -> None:
    from mtdata.core.market_depth import _describe_symbol_select_error

    assert _describe_symbol_select_error("NOTREAL", (1, "Success")) == (
        "Symbol 'NOTREAL' was not found or is not available in MT5."
    )


def test_compact_ticker_keeps_market_status_and_conflict_size() -> None:
    result = _compact_market_ticker_payload(
        {
            "success": True,
            "symbol": "EURUSD",
            "bid": 1.16753,
            "ask": 1.16763,
            "market_status": "closed",
            "market_status_reason": "weekend",
            "quote_source_state": "reconciled_equal_timestamp_conflict",
            "quote_source_conflict": {
                "reason": "equal_timestamp_bid_ask_disagreement",
                "max_disagreement_pips": 0.4,
                "symbol_info_tick": {"bid": 1.16749, "ask": 1.16767},
                "stream_tick": {"bid": 1.16753, "ask": 1.16763},
            },
            "source": {"provider": "mt5"},
            "spread": 0.0001,
        }
    )

    assert result["market_status"] == "closed"
    assert "market_state" not in result
    assert result["quote_conflict_pips"] == 0.4
    assert result["alternate_bid"] == 1.16749
    assert result["alternate_ask"] == 1.16767
    assert "quote_source_conflict" not in result
    keys = list(result)
    assert keys.index("spread") < keys.index("source")
    assert keys.index("quote_source_state") < keys.index("source")


def test_compact_ticker_omits_last_unavailable_flag() -> None:
    result = _compact_market_ticker_payload(
        {
            "success": True,
            "symbol": "EURUSD",
            "bid": 1.1,
            "ask": 1.2,
            "last": None,
            "last_unavailable": True,
            "quote_refresh_attempted": True,
            "time_epoch": 1_700_000_000,
            "live_max_age_seconds": 10,
        }
    )

    assert "last_unavailable" not in result
    assert "quote_refresh_attempted" not in result
    assert "time_epoch" not in result
    assert "live_max_age_seconds" not in result
    assert "last" not in result
