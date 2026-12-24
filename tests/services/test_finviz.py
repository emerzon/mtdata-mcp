"""
Tests for finviz service and tools.
"""

import datetime
import re
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from mtdata.services.finviz.symbols import looks_like_non_equity_symbol
from mtdata.shared.symbols import normalize_equity_provider_symbol


@pytest.mark.parametrize(
    ("broker_symbol", "expected"),
    (
        ("AAPL.OTC", "AAPL"),
        ("AAPL_US", "AAPL"),
        ("AAPL-NYQ", "AAPL"),
        ("AAPL.NAS-24", "AAPL"),
        ("msft.o", "MSFT"),
        ("BRK.B", "BRK-B"),
        ("BRK-B.NYSE", "BRK-B"),
        ("BRK/B.NYSE-24", "BRK-B"),
        ("EURUSD", "EURUSD"),
        ("BTC/USD", "BTC/USD"),
    ),
)
def test_normalize_equity_provider_symbol(broker_symbol: str, expected: str) -> None:
    assert normalize_equity_provider_symbol(broker_symbol) == expected


@pytest.mark.parametrize(
    "symbol",
    ("EURUSD", "USDMXN", "USDZAR", "USDCNH", "BTCUSD", "USD/MXN", "OANDA:EURUSD"),
)
def test_looks_like_non_equity_symbol_rejects_fx_and_crypto(symbol: str) -> None:
    assert looks_like_non_equity_symbol(symbol) is True


@pytest.mark.parametrize("symbol", ("AAPL", "BRK.B", "MSFT.O", ""))
def test_looks_like_non_equity_symbol_keeps_equities(symbol: str) -> None:
    assert looks_like_non_equity_symbol(symbol) is False


def test_finviz_numeric_percent_values_scale_above_one_hundred_percent() -> None:
    from mtdata.services.finviz.utils import finviz_percent_value

    assert finviz_percent_value(5.1702) == 517.02
    assert finviz_percent_value("517.02%") == 517.02


def test_finviz_intraday_news_time_is_localized_from_new_york() -> None:
    from mtdata.core.finviz.news import _normalize_finviz_published_at

    now = datetime.datetime(2026, 8, 1, 12, 0, tzinfo=datetime.timezone.utc)
    assert _normalize_finviz_published_at("05:30AM", now=now) == (
        "2026-08-01T09:30:00+00:00"
    )


class TestFinvizTools:
    """Tests for finviz MCP tools."""

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_forex_uses_items_with_snake_case_rows(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        mock_get_forex.return_value = {
            "success": True,
            "market": "forex",
            "count": 1,
            "pairs": [
                {
                    "Pair": "EUR/USD",
                    "Price": "1.10",
                    "Perf 5Min": "0.1%",
                    "Perf Day": "0.2%",
                    "Perf Week": "-0.3%",
                    "Perf Month": "0.4%",
                    "Perf Quarter": "0.5%",
                    "Perf Year": "1.6%",
                }
            ],
        }

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)
        result = raw()

        assert "pairs" not in result
        assert result["detail"] == "compact"
        assert result["data_limitations"] == {
            "performance_periods": [
                "5_minutes",
                "day",
                "week",
                "month",
                "quarter",
                "year",
            ],
            "price": "delayed_web_quote_not_executable",
        }
        assert result["price_currency_basis"] == "quote_currency"
        assert result["price_source"] == "finviz_delayed"
        assert result["freshness"] == "finviz_delayed"
        assert result["data_quality"] == "delayed"
        assert result["data_delayed"] is True
        assert result["nominal_provider_delay_minutes"] == {
            "minimum": 15,
            "maximum": 20,
        }
        assert "delay_minutes_min" not in result
        assert "delay_minutes_max" not in result
        assert result["selection_order"] == "provider_table_order"
        assert result["warnings"] == [
            "Finviz forex prices are delayed web quotes, not executable MT5 bid/ask; "
            "use market_ticker before order placement."
        ]
        assert result["items"] == [
            {
                "symbol": "EURUSD",
                "display_symbol": "EUR/USD",
                "name": "Euro / US Dollar",
                "price": 1.1,
                "price_currency": "USD",
                "perf_5min_pct": 0.1,
                "perf_day_pct": 0.2,
                "perf_week_pct": -0.3,
                "perf_month_pct": 0.4,
                "perf_quarter_pct": 0.5,
                "perf_year_pct": 1.6,
            }
        ]

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_forex_applies_limit(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        mock_get_forex.return_value = {
            "success": True,
            "market": "forex",
            "pairs": [
                {"Pair": "EUR/USD"},
                {"Pair": "GBP/USD"},
                {"Pair": "USD/JPY"},
            ],
        }

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)
        result = raw(limit=2)

        assert result["count"] == 2
        assert result["pagination"]["total"] == 3
        assert result["pagination"]["more_available"] == 1
        assert result["items"] == [
            {
                "symbol": "EURUSD",
                "display_symbol": "EUR/USD",
                "name": "Euro / US Dollar",
            },
            {
                "symbol": "GBPUSD",
                "display_symbol": "GBP/USD",
                "name": "British Pound / US Dollar",
            },
        ]

        next_result = raw(limit=2, offset=2)
        assert next_result["items"] == [
            {
                "symbol": "USDJPY",
                "display_symbol": "USD/JPY",
                "name": "US Dollar / Japanese Yen",
            }
        ]
        assert next_result["pagination"] == {
            "total": 3,
            "returned": 1,
            "offset": 2,
            "limit": 2,
            "has_more": False,
            "more_available": 0,
        }

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_forex_filters_symbol_aliases(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        mock_get_forex.return_value = {
            "success": True,
            "market": "forex",
            "pairs": [
                {"Pair": "EUR/USD", "Price": "1.10"},
                {"Pair": "GBP/USD", "Price": "1.25"},
                {"Pair": "USD/JPY", "Price": "156.20"},
            ],
        }

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)
        result = raw("GBPUSD", limit=20)

        assert result["success"] is True
        assert result["symbol"] == "GBPUSD"
        assert result["count"] == 1
        assert result["pagination"]["total"] == 1
        assert result["items"] == [
            {
                "symbol": "GBPUSD",
                "display_symbol": "GBP/USD",
                "name": "British Pound / US Dollar",
                "price": 1.25,
                "price_currency": "USD",
            }
        ]

        slash_result = raw("USD/JPY", limit=20)
        assert slash_result["symbol"] == "USDJPY"
        assert slash_result["items"][0]["symbol"] == "USDJPY"

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_forex_rejects_invalid_symbol_without_fetch(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)
        result = raw("BTCUSD")

        assert result["success"] is False
        assert result["error_code"] == "finviz_forex_invalid_symbol"
        mock_get_forex.assert_not_called()

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_forex_rejects_zero_limit(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)
        result = raw(limit=0)

        assert result["success"] is False
        assert result["error_code"] == "finviz_forex_invalid_limit"
        mock_get_forex.assert_not_called()

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_forex_filters_non_fiat_pairs(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        mock_get_forex.return_value = {
            "success": True,
            "market": "forex",
            "pairs": [
                {"Pair": "EUR/USD"},
                {"Pair": "BTC/USD", "Name": None},
                {"Pair": "USD/JPY"},
            ],
        }

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)
        result = raw(limit=10)

        assert result["count"] == 2
        assert result["pagination"]["total"] == 2
        assert result["items"] == [
            {
                "symbol": "EURUSD",
                "display_symbol": "EUR/USD",
                "name": "Euro / US Dollar",
            },
            {
                "symbol": "USDJPY",
                "display_symbol": "USD/JPY",
                "name": "US Dollar / Japanese Yen",
            },
        ]

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_finviz_market_tools_accept_shared_non_full_details(self, mock_get_forex):
        from mtdata.core.finviz import finviz_forex

        mock_get_forex.return_value = {
            "success": True,
            "market": "forex",
            "pairs": [{"Pair": "EUR/USD"}],
        }

        raw = getattr(finviz_forex, "__wrapped__", finviz_forex)

        assert raw(detail="standard")["detail"] == "compact"
        assert raw(detail="summary")["detail"] == "compact"

    @patch("mtdata.core.finviz.markets.get_crypto_performance")
    def test_finviz_crypto_uses_items_with_snake_case_rows(self, mock_get_crypto):
        from mtdata.core.finviz import finviz_crypto

        mock_get_crypto.return_value = {
            "success": True,
            "market": "crypto",
            "count": 1,
            "coins": [{"Ticker": "BTC", "Name": "Bitcoin", "Price": "90000", "Perf Day": "2.5%"}],
        }

        raw = getattr(finviz_crypto, "__wrapped__", finviz_crypto)
        result = raw()

        assert "coins" not in result
        assert result["detail"] == "compact"
        assert result["performance_format"] == "percent"
        assert result["data_limitations"] == {"performance_periods": ["day"]}
        assert result["price_currency"] == "USD"
        assert result["price_source"] == "finviz_delayed"
        assert result["freshness"] == "finviz_delayed"
        assert result["data_quality"] == "delayed"
        assert result["data_delayed"] is True
        assert result["nominal_provider_delay_minutes"] == {
            "minimum": 15,
            "maximum": 20,
        }
        assert "delay_minutes_min" not in result
        assert result["selection_order"] == "provider_table_order"
        assert result["items"] == [
            {
                "symbol": "BTC",
                "name": "Bitcoin",
                "price": 90000,
                "perf_day_pct": 2.5,
            }
        ]

    @patch("mtdata.core.finviz.markets.get_crypto_performance")
    def test_finviz_crypto_numeric_fraction_perf_pct_is_percent(
        self,
        mock_get_crypto,
    ):
        from mtdata.core.finviz import finviz_crypto

        mock_get_crypto.return_value = {
            "success": True,
            "market": "crypto",
            "count": 1,
            "coins": [
                {
                    "Ticker": "SOL",
                    "Name": "Solana",
                    "Price": "180",
                    "Perf Day": 0.0091,
                }
            ],
        }

        raw = getattr(finviz_crypto, "__wrapped__", finviz_crypto)
        result = raw()

        assert result["items"][0]["perf_day_pct"] == 0.91

    @patch("mtdata.core.finviz.markets.get_crypto_performance")
    def test_finviz_crypto_compact_preserves_unavailable_price_status(
        self, mock_get_crypto
    ):
        from mtdata.core.finviz import finviz_crypto

        mock_get_crypto.return_value = {
            "success": True,
            "market": "crypto",
            "coins": [
                {
                    "Ticker": "SHIBUSD",
                    "Price": None,
                    "Price Status": "unavailable_provider_rounded_zero",
                }
            ],
            "warnings": ["Finviz omitted a provider-rounded zero price."],
        }

        result = getattr(finviz_crypto, "__wrapped__", finviz_crypto)()

        assert result["items"] == [
            {
                "symbol": "SHIBUSD",
                "price_status": "unavailable_provider_rounded_zero",
            }
        ]
        assert result["warnings"] == [
            "Finviz omitted a provider-rounded zero price."
        ]

    @patch("mtdata.core.finviz.markets.get_crypto_performance")
    def test_finviz_crypto_filters_symbol_aliases(self, mock_get_crypto):
        from mtdata.core.finviz import finviz_crypto

        mock_get_crypto.return_value = {
            "success": True,
            "market": "crypto",
            "coins": [
                {"Ticker": "BTC", "Name": "Bitcoin", "Price": "90000", "Perf Day": "2.5%"},
                {"Ticker": "ETH", "Name": "Ethereum", "Price": "3000", "Perf Day": "1.1%"},
            ],
        }

        raw = getattr(finviz_crypto, "__wrapped__", finviz_crypto)
        result = raw(symbol="BTCUSD")

        assert result["requested_symbol"] == "BTCUSD"
        assert result["provider_symbol"] == "BTC"
        assert result["count"] == 1
        assert result["items"][0]["symbol"] == "BTC"
        assert result["items"][0]["name"] == "Bitcoin"

        missing = raw(symbol="DOGE")
        assert missing["items"] == []
        assert missing["requested_symbol"] == "DOGE"
        assert "provider_symbol" not in missing
        assert any("DOGE" in warning for warning in missing["warnings"])

        for alias in ("BTC", "BTC/USD", "BTC-USD"):
            aliased = raw(symbol=alias)
            assert aliased["count"] == 1
            assert aliased["items"][0]["symbol"] == "BTC"

    @patch("mtdata.core.finviz.markets.get_crypto_performance")
    def test_finviz_crypto_rejects_non_usd_quote_pairs(self, mock_get_crypto):
        from mtdata.core.finviz import finviz_crypto

        mock_get_crypto.return_value = {
            "success": True,
            "market": "crypto",
            "coins": [
                {"Ticker": "BTC", "Name": "Bitcoin", "Price": "90000", "Perf Day": "2.5%"},
            ],
        }
        raw = getattr(finviz_crypto, "__wrapped__", finviz_crypto)

        for symbol in ("BTC/EUR", "BTC-EUR", "BTCEUR"):
            result = raw(symbol=symbol)
            assert result["success"] is False
            assert result["error_code"] == "finviz_crypto_unsupported_quote"
            assert result["valid_values"]["symbol"] == ["BTC", "BTCUSD"]
            assert mock_get_crypto.call_count == 0

    @patch("mtdata.core.finviz.markets.get_crypto_performance")
    def test_finviz_crypto_symbol_filter_drops_unrelated_price_warning(
        self, mock_get_crypto
    ):
        from mtdata.core.finviz import finviz_crypto

        mock_get_crypto.return_value = {
            "success": True,
            "market": "crypto",
            "coins": [
                {"Ticker": "BTC", "Name": "Bitcoin", "Price": "90000", "Perf Day": "2.5%"},
                {
                    "Ticker": "SHIBUSD",
                    "Name": "Shiba Inu",
                    "Price": None,
                    "Price Status": "unavailable_provider_rounded_zero",
                    "Perf Day": "1.1%",
                },
            ],
            "warnings": [
                "Finviz returned zero for crypto prices that its feed cannot "
                "represent at sub-penny precision; omitted those prices for: "
                "SHIBUSD."
            ],
        }
        raw = getattr(finviz_crypto, "__wrapped__", finviz_crypto)
        result = raw(symbol="BTC")

        assert result["count"] == 1
        assert result["items"][0]["symbol"] == "BTC"
        assert all(
            "SHIB" not in str(warning)
            for warning in (result.get("warnings") or [])
        )

    @patch("mtdata.core.finviz.markets.get_futures_performance")
    def test_finviz_futures_uses_items_with_snake_case_rows(self, mock_get_futures):
        from mtdata.core.finviz import finviz_futures

        mock_get_futures.return_value = {
            "success": True,
            "market": "futures",
            "count": 1,
            "futures": [{"Ticker": "NQ", "Label": "Nasdaq 100", "Price": 20100.5, "Perf Day": 0.008}],
        }

        raw = getattr(finviz_futures, "__wrapped__", finviz_futures)
        result = raw()

        assert "futures" not in result
        assert result["detail"] == "compact"
        assert result["data_limitations"] == {
            "performance_periods": ["day"],
            "contract_identity": "expiry_exchange_and_roll_basis_unavailable",
        }
        assert result["price_source"] == "finviz_delayed"
        assert result["freshness"] == "finviz_delayed"
        assert result["data_quality"] == "delayed"
        assert result["data_delayed"] is True
        assert result["nominal_provider_delay_minutes"] == {
            "minimum": 15,
            "maximum": 20,
        }
        assert "delay_minutes_min" not in result
        assert result["selection_order"] == "provider_table_order"
        assert "generic provider series" in result["warnings"][0]
        assert "symbols_list" in result["warnings"][0]
        assert result["items"] == [
            {
                "symbol": "NQ",
                "name": "Nasdaq 100",
                "price": 20100.5,
                "perf_day_pct": 0.8,
                "contract_identity_status": "unavailable",
                "series_basis": "provider_generic_root_unknown",
            }
        ]

    @patch("mtdata.core.finviz.markets.get_futures_performance")
    def test_finviz_futures_filters_symbol_against_ticker_and_name(
        self,
        mock_get_futures,
    ):
        from mtdata.core.finviz import finviz_futures

        mock_get_futures.return_value = {
            "success": True,
            "market": "futures",
            "futures": [
                {"Ticker": "GC", "Label": "Gold", "Perf Day": 0.004},
                {"Ticker": "NQ", "Label": "Nasdaq 100", "Price": 20100.5, "Perf Day": 0.008},
            ],
        }

        raw = getattr(finviz_futures, "__wrapped__", finviz_futures)
        result = raw(symbol="gc")

        assert result["requested_symbol"] == "gc"
        assert result["provider_symbol"] == "GC"
        assert result["count"] == 1
        assert result["items"][0]["symbol"] == "GC"

        by_name = raw(symbol="Nasdaq 100")
        assert by_name["provider_symbol"] == "NQ"
        assert by_name["items"][0]["name"] == "Nasdaq 100"

        missing = raw(symbol="XAUUSD")
        assert missing["items"] == []
        assert any("XAUUSD" in warning for warning in missing["warnings"])

    @patch("mtdata.core.finviz.markets.get_futures_performance")
    def test_finviz_market_tools_accept_full_detail(self, mock_get_futures):
        from mtdata.core.finviz import finviz_futures

        mock_get_futures.return_value = {
            "success": True,
            "market": "futures",
            "count": 1,
            "futures": [{"Ticker": "NQ", "Label": "Nasdaq 100", "Perf Day": 0.008}],
        }

        raw = getattr(finviz_futures, "__wrapped__", finviz_futures)
        result = raw(detail="full")

        assert result["detail"] == "full"
        assert result["data_fetched_at"].endswith("Z")
        assert result["items"] == [
            {
                "symbol": "NQ",
                "name": "Nasdaq 100",
                "perf_day_pct": 0.8,
                "contract_identity_status": "unavailable",
                "series_basis": "provider_generic_root_unknown",
            }
        ]
        assert result["performance_format"] == "percent"
        assert result["units"] == {
            "perf_day_pct": "percent (1.0 = 1%)"
        }
        assert result["meta"]["tool"] == "finviz_futures"
        assert "request" not in result["meta"]

    @patch("mtdata.core.finviz.fundamentals.get_stock_fundamentals")
    def test_finviz_fundamentals_rejects_non_equity_symbols_upfront(self, mock_get_fundamentals):
        from mtdata.core.finviz import finviz_fundamentals

        raw = getattr(finviz_fundamentals, "__wrapped__", finviz_fundamentals)
        result = raw("BTCUSD")

        mock_get_fundamentals.assert_not_called()
        assert result["error"] == (
            "BTCUSD is not a Finviz-supported equity ticker. "
            "finviz_fundamentals only supports US equities."
        )
        assert result["success"] is False
        assert result["error_code"] == "finviz_unsupported_symbol"
        assert result["operation"] == "finviz_fundamentals"
        assert result["details"] == {
            "symbol": "BTCUSD",
            "tool": "finviz_fundamentals",
        }
        assert "US equity ticker" in result["remediation"]
        assert "news" in result["related_tools"]
        assert isinstance(result.get("request_id"), str)

    def test_finviz_equity_symbol_normalization_strips_mt5_suffixes(self):
        from mtdata.core.finviz.common import _normalize_equity_symbol

        for raw_symbol, finviz_symbol in (
            ("AAPL.NAS", "AAPL"),
            ("MSFT.O", "MSFT"),
            ("NVDA.TQ", "NVDA"),
            ("AAPL.L", "AAPL"),
        ):
            symbol, error = _normalize_equity_symbol(
                raw_symbol,
                tool_name="finviz_fundamentals",
            )
            assert error is None
            assert symbol == finviz_symbol

        symbol, error = _normalize_equity_symbol(
            "BRK.B",
            tool_name="finviz_fundamentals",
        )
        assert error is None
        assert symbol == "BRK-B"

    @patch("mtdata.core.finviz.fundamentals.get_stock_fundamentals")
    def test_finviz_fundamentals_strips_mt5_equity_suffix(self, mock_get_fundamentals):
        from mtdata.core.finviz import finviz_fundamentals

        mock_get_fundamentals.return_value = {
            "success": True,
            "symbol": "AAPL",
            "fundamentals": {"Company": "Apple Inc."},
        }

        raw = getattr(finviz_fundamentals, "__wrapped__", finviz_fundamentals)
        result = raw("AAPL.NAS")

        mock_get_fundamentals.assert_called_once_with("AAPL")
        assert result["symbol"] == "AAPL"
        assert result["requested_symbol"] == "AAPL.NAS"
        assert result["finviz_ticker"] == "AAPL"

    @patch("mtdata.core.finviz.fundamentals.get_stock_description")
    def test_finviz_description_normalizes_equity_symbols(self, mock_get_description):
        from mtdata.core.finviz import finviz_description

        mock_get_description.return_value = {"success": True, "symbol": "AAPL"}
        raw = getattr(finviz_description, "__wrapped__", finviz_description)
        result = raw("AAPL.NAS")

        mock_get_description.assert_called_once_with("AAPL")
        assert result["success"] is True
        assert result["requested_symbol"] == "AAPL.NAS"
        assert result["finviz_ticker"] == "AAPL"

    @patch("mtdata.core.finviz.news.get_stock_news")
    def test_finviz_news_rejects_non_equity_symbols_upfront(self, mock_get_news):
        from mtdata.core.finviz import finviz_news

        raw = getattr(finviz_news, "__wrapped__", finviz_news)
        result = raw("BTCUSD", limit=5, page=1)

        mock_get_news.assert_not_called()
        assert result["error"] == (
            "BTCUSD is not a Finviz-supported equity ticker. "
            "finviz_news only supports US equities."
        )
        assert result["success"] is False
        assert result["error_code"] == "finviz_unsupported_symbol"
        assert result["operation"] == "finviz_news"
        assert result["details"] == {"symbol": "BTCUSD", "tool": "finviz_news"}
        assert isinstance(result.get("request_id"), str)

    @patch("mtdata.core.finviz.news.get_stock_news")
    def test_finviz_news_rejects_zero_limit(self, mock_get_news):
        from mtdata.core.finviz import finviz_news

        raw = getattr(finviz_news, "__wrapped__", finviz_news)
        result = raw("AAPL", limit=0)

        assert result["success"] is False
        assert result["error_code"] == "finviz_news_invalid_limit"
        mock_get_news.assert_not_called()

    @patch("mtdata.core.finviz.news.get_stock_news")
    def test_finviz_news_compact_keeps_url_and_provenance(self, mock_get_news):
        from mtdata.core.finviz import finviz_news

        mock_get_news.return_value = {
            "success": True,
            "news": [
                {
                    "Title": "Market update",
                    "Source": "Example",
                    "Date": "2026-06-13 12:00",
                    "Link": "https://example.com/story",
                }
            ],
        }
        raw = getattr(finviz_news, "__wrapped__", finviz_news)

        result = raw("AAPL", limit=1, detail="compact")

        assert result["provider"] == "finviz"
        assert result["delivery"] == "aggregated_web_feed"
        assert result["is_realtime"] is False
        assert "does not guarantee real-time" in result["freshness_note"]
        assert result["items"][0]["url"] == "https://example.com/story"

    @patch("mtdata.core.finviz.fundamentals.get_stock_fundamentals")
    def test_finviz_fundamentals_requires_symbol(self, mock_get_fundamentals):
        from mtdata.core.finviz import finviz_fundamentals

        raw = getattr(finviz_fundamentals, "__wrapped__", finviz_fundamentals)
        result = raw("")

        mock_get_fundamentals.assert_not_called()
        assert result["success"] is False
        assert result["error"] == "finviz_fundamentals requires a symbol."
        assert result["error_code"] == "finviz_symbol_required"
        assert result["operation"] == "finviz_fundamentals"
        assert result["details"] == {"tool": "finviz_fundamentals"}
        assert isinstance(result.get("request_id"), str)

    @patch("mtdata.core.finviz.fundamentals.get_stock_fundamentals")
    @patch("mtdata.core.finviz.common._normalize_equity_symbol", return_value=(None, None))
    def test_finviz_fundamentals_handles_degenerate_symbol_normalization(
        self,
        mock_normalize,
        mock_get_fundamentals,
    ):
        from mtdata.core.finviz import finviz_fundamentals

        raw = getattr(finviz_fundamentals, "__wrapped__", finviz_fundamentals)
        result = raw("AAPL")

        mock_normalize.assert_called_once_with(
            "AAPL",
            tool_name="finviz_fundamentals",
        )
        mock_get_fundamentals.assert_not_called()
        assert result["success"] is False
        assert result["error_code"] == "finviz_symbol_invalid"
        assert result["operation"] == "finviz_fundamentals"

    @patch("mtdata.core.finviz.fundamentals.get_stock_fundamentals")
    def test_finviz_fundamentals_flags_stale_52w_high(self, mock_get_fundamentals):
        from mtdata.core.finviz import finviz_fundamentals

        mock_get_fundamentals.return_value = {
            "success": True,
            "symbol": "AAPL",
            "fundamentals": {
                "Company": "Apple Inc",
                "Market Cap": "3979.47B",
                "Price": "308.82",
                "52W High": "305.50 1.07%",
                "52W Low": "193.50 59.60%",
            },
        }

        raw = getattr(finviz_fundamentals, "__wrapped__", finviz_fundamentals)
        result = raw("AAPL")

        fundamentals = result["fundamentals"]
        assert result["trust"] == "degraded"
        assert fundamentals["new_52w_high"] is False
        assert fundamentals["new_52w_high_unconfirmed"] is True
        assert "high_52w_distance_pct_recomputed" not in fundamentals
        assert "upstream 52-week data may be delayed" in fundamentals["data_quality_warnings"][0]

    @patch("mtdata.core.finviz.insider.get_stock_insider_trades")
    def test_finviz_insider_defaults_to_compact_detail(self, mock_get_trades):
        from mtdata.core.finviz import finviz_insider

        mock_get_trades.return_value = {
            "success": True,
            "symbol": "AAPL",
            "total": 4,
            "insider_trades": [
                {
                    "Owner": f"Owner {i}",
                    "Transaction": "Buy" if i == 0 else "Sale",
                    "Cost": 411.34,
                    "Shares": 10,
                }
                for i in range(4)
            ],
        }

        raw = getattr(finviz_insider, "__wrapped__", finviz_insider)
        result = raw("AAPL")

        assert result["detail"] == "compact"
        assert result["count"] == 4
        assert result["items"][0]["price_per_share"] == 411.34
        assert "cost" not in result["items"][0]
        assert result["pagination"]["more_available"] == 0
        assert result["summary"]["buy_transactions"] == 1

    @patch("mtdata.core.finviz.insider.get_stock_insider_trades")
    def test_finviz_insider_none_detail_uses_compact(self, mock_get_trades):
        from mtdata.core.finviz import finviz_insider

        mock_get_trades.return_value = {
            "success": True,
            "symbol": "AAPL",
            "total": 4,
            "insider_trades": [
                {"Owner": f"Owner {i}", "Transaction": "Sale", "Shares": 10}
                for i in range(4)
            ],
        }

        raw = getattr(finviz_insider, "__wrapped__", finviz_insider)
        result = raw("AAPL", detail=None)

        assert result["detail"] == "compact"
        assert result["count"] == 4
        assert result["pagination"]["more_available"] == 0

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_finviz_ratings_structures_price_targets(self, mock_get_ratings):
        from mtdata.core.finviz import finviz_ratings

        mock_get_ratings.return_value = {
            "success": True,
            "symbol": "TSLA",
            "ratings": [
                {
                    "Date": "2026-04-30",
                    "Status": "Reiterated",
                    "Firm": "Wells Fargo",
                    "Rating": "Overweight",
                    "Price": "$615 \u2192 $625",
                }
            ],
        }

        raw = getattr(finviz_ratings, "__wrapped__", finviz_ratings)
        result = raw("TSLA")

        row = result["ratings"][0]
        assert row["price_target_previous"] == 615.0
        assert row["price_target_new"] == 625.0
        assert row["price_target_change_pct"] == 1.63
        assert result["currency"] == "USD"
        assert result["currency_basis"] == "US_equity_listing_currency"
        assert result["units"] == {
            "price_target_change_pct": "percent (1.0 = 1%)",
            "price_target_previous": "USD_per_share",
            "price_target_new": "USD_per_share",
        }
        assert "price" not in row
        assert "price_target_display" not in row

        full = raw("TSLA", detail="full")
        full_row = full["ratings"][0]
        assert full_row["price"] == "$615 -> $625"
        assert full_row["price_target_display"] == "$615 -> $625"

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_finviz_ratings_cleans_mojibake_price_target_arrow(self, mock_get_ratings):
        from mtdata.core.finviz import finviz_ratings

        mock_get_ratings.return_value = {
            "success": True,
            "symbol": "AAPL",
            "ratings": [
                {
                    "Date": "2026-05-26",
                    "Status": "Reiterated",
                    "Firm": "BofA Securities",
                    "Rating": "Buy",
                    "Price": "$330 \u00d4\u00e5\u00c6 $380",
                }
            ],
        }

        raw = getattr(finviz_ratings, "__wrapped__", finviz_ratings)
        result = raw("AAPL", detail="full")

        row = result["ratings"][0]
        assert row["price"] == "$330 -> $380"
        assert row["price_target_display"] == "$330 -> $380"
        assert row["price_target_previous"] == 330.0
        assert row["price_target_new"] == 380.0

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_finviz_ratings_none_detail_uses_compact(self, mock_get_ratings):
        from mtdata.core.finviz import finviz_ratings

        mock_get_ratings.return_value = {
            "success": True,
            "symbol": "AAPL",
            "ratings": [
                {"Date": "2026-04-30", "Firm": "Firm A", "Rating": "Buy"},
                {"Date": "2026-04-29", "Firm": "Firm B", "Rating": "Hold"},
            ],
        }

        raw = getattr(finviz_ratings, "__wrapped__", finviz_ratings)
        result = raw("AAPL", detail=None)

        assert result["detail"] == "compact"
        assert result["count"] == 2
        assert result["pagination"]["total"] == 2
        assert "meta" not in result

    @patch("mtdata.core.finviz.insider.get_stock_peers")
    def test_finviz_peers_empty_detail_uses_compact(self, mock_get_peers):
        from mtdata.core.finviz import finviz_peers

        mock_get_peers.return_value = {
            "success": True,
            "symbol": "AAPL",
            "peers": ["MSFT", "GOOGL", "META"],
        }

        raw = getattr(finviz_peers, "__wrapped__", finviz_peers)
        result = raw("AAPL", detail="")

        assert result["detail"] == "compact"
        assert result["count"] == 3
        assert result["pagination"]["total"] == 3
        assert "meta" not in result

    @patch("mtdata.core.finviz.insider.get_insider_activity")
    def test_finviz_insider_activity_rejects_invalid_detail(self, mock_get_activity):
        from mtdata.core.finviz import finviz_insider_activity

        raw = getattr(finviz_insider_activity, "__wrapped__", finviz_insider_activity)
        result = raw(detail="banana")

        assert result["success"] is False
        assert "compact, standard, summary, full" in result["error"]
        assert result["error_code"] == "finviz_insider_activity_invalid_detail"
        mock_get_activity.assert_not_called()

    @patch("mtdata.core.finviz.calendar.get_earnings_calendar")
    def test_finviz_earnings_rejects_invalid_detail(self, mock_get_earnings):
        from mtdata.core.finviz import finviz_earnings

        raw = getattr(finviz_earnings, "__wrapped__", finviz_earnings)
        result = raw(detail="banana")

        assert result["success"] is False
        assert "compact, standard, summary, full" in result["error"]
        assert result["error_code"] == "finviz_earnings_invalid_detail"
        mock_get_earnings.assert_not_called()

    def test_finviz_calendar_uses_start_end_dates(self):
        from mtdata.core.finviz import finviz_calendar

        def _run_direct(_logger, operation, func, **fields):
            return func()

        with (
            patch("mtdata.core.finviz.common.run_logged_operation", side_effect=_run_direct),
            patch("mtdata.core.finviz.calendar.get_economic_calendar", return_value={"success": True}) as mock_calendar,
        ):
            result = finviz_calendar(start="2026-01-05", end="2026-01-12")

            assert result["success"] is True
        mock_calendar.assert_called_once_with(
            impact=None,
            limit=None,
            page=1,
            date_from="2026-01-05",
            date_to="2026-01-12",
        )

    def test_finviz_calendar_accepts_relative_dates(self):
        from mtdata.core.finviz import finviz_calendar

        with patch(
            "mtdata.core.finviz.calendar.get_economic_calendar",
            return_value={"success": True, "items": []},
        ) as get_calendar:
            result = finviz_calendar(start="2 days ago", end="today")

        assert result["success"] is True
        call = get_calendar.call_args.kwargs
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", call["date_from"])
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", call["date_to"])

    def test_finviz_calendar_compact_replaces_opaque_symbol_with_country(self):
        from mtdata.core.finviz import finviz_calendar

        def _run_direct(_logger, operation, func, **fields):
            return func()

        service_result = {
            "success": True,
            "calendarTimezone": "America/New_York",
            "items": [
                {
                    "ticker": "UNITEDSTANONFAR",
                    "event": "Nonfarm Payrolls",
                    "category": "Employment",
                    "date": "2026-01-04T08:30:00",
                    "importance": 3,
                }
            ],
        }
        with (
            patch("mtdata.core.finviz.common.run_logged_operation", side_effect=_run_direct),
            patch(
                "mtdata.core.finviz.calendar.get_economic_calendar",
                return_value=service_result,
            ),
        ):
            result = finviz_calendar(upcoming=False)

        assert result["items"] == [
            {
                "country": "United States",
                "country_code": "US",
                "country_attribution": "inferred",
                "event": "Nonfarm Payrolls",
                "category": "Employment",
                "scheduled_at": "2026-01-04T13:30:00Z",
                "local_time": "2026-01-04T08:30:00-05:00",
                "local_timezone": "America/New_York",
                "event_time_precision": "exact",
                "impact": "high",
            }
        ]
        assert result["timezone"] == "UTC"
        assert result["calendar_timezone"] == "America/New_York"
        assert "symbol" not in result["items"][0]

    def test_finviz_dividend_calendar_labels_amounts_and_yield_units(self):
        from mtdata.core.finviz import finviz_calendar

        def _run_direct(_logger, operation, func, **fields):
            return func()

        service_result = {
            "success": True,
            "items": [
                {
                    "ticker": "ADP",
                    "ordinary": 1.7,
                    "special": 0.1,
                    "yield": 2.878,
                    "exdate": "2026-06-12",
                }
            ],
        }
        with (
            patch("mtdata.core.finviz.common.run_logged_operation", side_effect=_run_direct),
            patch(
                "mtdata.core.finviz.calendar.get_dividends_calendar_api",
                return_value=service_result,
            ),
        ):
            result = finviz_calendar(calendar="dividends")

        assert result["items"][0]["ordinary_amount"] == 1.7
        assert result["items"][0]["special_amount"] == 0.1
        assert result["items"][0]["yield_pct"] == 2.878
        assert "yield" not in result["items"][0]
        assert result["currency_status"] == "unavailable"
        assert "currency_basis" not in result
        assert result["units"]["yield_pct"] == "percent (1.0 = 1%)"

    def test_finviz_calendar_rejects_removed_date_aliases(self):
        from mtdata.core.finviz import finviz_calendar

        try:
            finviz_calendar(start="2026-01-05", date_from="2026-01-06")
        except TypeError as exc:
            assert "date_from" in str(exc)
        else:
            raise AssertionError("date_from should not be accepted")
