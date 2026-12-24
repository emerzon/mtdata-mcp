from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from mtdata.core.finviz import (
    finviz_earnings,
    finviz_filters_list,
    finviz_forex,
    finviz_insider,
    finviz_insider_activity,
    finviz_peers,
    finviz_ratings,
)
from mtdata.core.finviz.common import _normalize_finviz_market_payload


def _unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_filters_list_defaults_to_index_and_supports_exact_lookup():
    import sys
    from types import ModuleType

    finvizfinance = ModuleType("finvizfinance")
    screener = ModuleType("finvizfinance.screener")
    base = ModuleType("finvizfinance.screener.base")
    base.filter_dict = {
        "Industry": {
            "prefix": "ind",
            "option": {
                "Any": "",
                "Stocks only": "stocks",
                "Technology": "tech",
            },
        },
        "Exchange": {
            "prefix": "exch",
            "option": {"NASDAQ": "nasd", "NYSE": "nyse"},
        },
    }
    screener.base = base
    finvizfinance.screener = screener

    with patch.dict(
        sys.modules,
        {
            "finvizfinance": finvizfinance,
            "finvizfinance.screener": screener,
            "finvizfinance.screener.base": base,
        },
    ):
        index = _unwrap(finviz_filters_list)(limit=1)
        exact = _unwrap(finviz_filters_list)(filter_name="Exchange")
        searched = _unwrap(finviz_filters_list)(search="exchange")

    assert index["count"] == 1
    assert index["row_key"] == "items"
    assert index["pagination"] == {
        "total": 2,
        "returned": 1,
        "offset": 0,
        "limit": 1,
        "has_more": True,
        "more_available": 1,
    }
    assert not {"total", "limit", "offset", "has_more"} & index.keys()
    assert "values" not in index["items"][0]
    assert exact["items"] == [
        {
            "filter": "Exchange",
            "prefix": "exch",
            "value_count": 2,
            "values": [
                {"value": "NASDAQ", "token": "exch_nasd"},
                {"value": "NYSE", "token": "exch_nyse"},
            ],
            "value_pagination": {
                "total": 2,
                "returned": 2,
                "offset": 0,
                "limit": 20,
                "has_more": False,
                "more_available": 0,
            },
        }
    ]
    assert searched["items"][0]["filter"] == "Exchange"
    assert "values" not in searched["items"][0]
    assert searched["items"][0]["value_count"] == 2


def test_filters_list_rejects_unknown_exact_filter_with_suggestions():
    import sys
    from types import ModuleType

    finvizfinance = ModuleType("finvizfinance")
    screener = ModuleType("finvizfinance.screener")
    base = ModuleType("finvizfinance.screener.base")
    base.filter_dict = {
        "Exchange": {
            "prefix": "exch",
            "option": {"NASDAQ": "nasd", "NYSE": "nyse"},
        },
    }
    screener.base = base
    finvizfinance.screener = screener

    with patch.dict(
        sys.modules,
        {
            "finvizfinance": finvizfinance,
            "finvizfinance.screener": screener,
            "finvizfinance.screener.base": base,
        },
    ):
        result = _unwrap(finviz_filters_list)(filter_name="Exchnage")

    assert result["success"] is False
    assert result["error_code"] == "finviz_filters_list_filter_not_found"
    assert result["operation"] == "finviz_filters_list"
    assert result["details"]["suggestions"] == [
        {"filter": "Exchange", "prefix": "exch"}
    ]


def test_filters_list_search_ranks_name_matches_ahead_of_option_values():
    import sys
    from types import ModuleType

    finvizfinance = ModuleType("finvizfinance")
    screener = ModuleType("finvizfinance.screener")
    base = ModuleType("finvizfinance.screener.base")
    base.filter_dict = {
        "Industry": {
            "prefix": "ind",
            "option": {
                f"Industry {index}": f"i{index}"
                for index in range(151)
            } | {"RSI Widgets": "rsiwid"},
        },
        "RSI (14)": {
            "prefix": "ta_rsi",
            "option": {"Over 70": "os70", "Under 30": "os30"},
        },
    }
    screener.base = base
    finvizfinance.screener = screener

    with patch.dict(
        sys.modules,
        {
            "finvizfinance": finvizfinance,
            "finvizfinance.screener": screener,
            "finvizfinance.screener.base": base,
        },
    ):
        result = _unwrap(finviz_filters_list)(search="rsi")

    assert [row["filter"] for row in result["items"]] == ["RSI (14)", "Industry"]
    rsi_row, industry_row = result["items"]
    assert "values" not in rsi_row
    assert "values" not in industry_row
    assert rsi_row["value_count"] == 2
    assert industry_row["value_count"] == 152
    assert industry_row["matched_values"] == [
        {"value": "RSI Widgets", "token": "ind_rsiwid"}
    ]


def test_filters_list_pages_nested_values_for_exact_filter():
    import sys
    from types import ModuleType

    finvizfinance = ModuleType("finvizfinance")
    screener = ModuleType("finvizfinance.screener")
    base = ModuleType("finvizfinance.screener.base")
    base.filter_dict = {
        "Industry": {
            "prefix": "ind",
            "option": {f"Industry {index}": f"i{index}" for index in range(25)},
        }
    }
    screener.base = base
    finvizfinance.screener = screener

    with patch.dict(
        sys.modules,
        {
            "finvizfinance": finvizfinance,
            "finvizfinance.screener": screener,
            "finvizfinance.screener.base": base,
        },
    ):
        result = _unwrap(finviz_filters_list)(
            filter_name="Industry", value_limit=5, value_offset=10
        )

    row = result["items"][0]
    assert [value["value"] for value in row["values"]] == [
        f"Industry {index}" for index in range(10, 15)
    ]
    assert row["value_pagination"]["total"] == 25
    assert row["value_pagination"]["has_more"] is True


def test_market_rows_keep_canonical_price_and_performance_fields_in_full_detail():
    payload = {
        "success": True,
        "pairs": [
            {
                "Pair": "EUR/USD",
                "Price": "1.10",
                "Perf Day": "0.14%",
                "Perf Week": "0.73%",
                "Perf 5Min": "0.02%",
                "Perf Hour": "-0.04%",
                "Perf Half": "1.25%",
                "Perf YTD": "0.00%",
            }
        ],
    }

    compact = _normalize_finviz_market_payload(
        payload,
        rows_key="pairs",
        tool="finviz_forex",
        request={},
        detail="compact",
    )
    full = _normalize_finviz_market_payload(
        payload,
        rows_key="pairs",
        tool="finviz_forex",
        request={},
        detail="full",
    )

    assert compact["items"][0]["price"] == full["items"][0]["price"] == 1.1
    assert compact["items"][0]["perf_day_pct"] == full["items"][0]["perf_day_pct"] == 0.14
    assert compact["items"][0]["perf_week_pct"] == full["items"][0]["perf_week_pct"] == 0.73
    assert full["items"][0]["perf_5min_pct"] == 0.02
    assert full["items"][0]["perf_hour_pct"] == -0.04
    assert full["items"][0]["perf_half_year_pct"] == 1.25
    assert full["items"][0]["perf_ytd_pct"] == 0.0
    assert "delayed_price" not in compact["items"][0]
    assert "perf_day" not in full["items"][0]
    assert full["performance_format"] == "percent"
    assert full["units"]["perf_day_pct"] == "percent (1.0 = 1%)"
    assert full["units"]["perf_5min_pct"] == "percent (1.0 = 1%)"
    assert full["units"]["perf_hour_pct"] == "percent (1.0 = 1%)"
    assert full["units"]["perf_half_year_pct"] == "percent (1.0 = 1%)"
    assert full["units"]["perf_ytd_pct"] == "percent (1.0 = 1%)"
    assert full["data_limitations"]["performance_periods"] == [
        "5_minutes",
        "hour",
        "day",
        "week",
        "half_year",
        "year_to_date",
    ]


class TestFinvizInsiderActivityOutputContract:
    @patch("mtdata.core.finviz.insider.get_insider_activity")
    def test_compact_normalizes_items_and_summarizes_without_urls(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "option": "latest",
            "count": 6,
            "total": 6,
            "page": 1,
            "pages": 1,
            "insider_trades": [
                {
                    "Ticker": "AAPL",
                    "SEC Form 4": "Apr 27 06:30 PM",
                    "SEC Form 4 Link": "https://sec.example/a",
                    "Insider_id": "123",
                    "Date": "2026-04-20",
                    "#Shares Total": "200",
                    "Transaction": "Sale",
                    "#Shares": "10",
                    "Value ($)": "1000",
                },
                {
                    "Ticker": "AAPL",
                    "SEC Form 4 Link": "https://sec.example/b",
                    "Transaction": "Buy",
                    "#Shares": "5",
                    "Value ($)": "600",
                },
                {"Ticker": "MSFT", "Transaction": "Sale", "#Shares": "2", "Value ($)": "200"},
                {"Ticker": "NVDA", "Transaction": "Option Exercise"},
                {"Ticker": "TSLA", "Transaction": "Sale"},
                {"Ticker": "META", "Transaction": "Buy"},
            ],
        }

        result = _unwrap(finviz_insider_activity)(detail="compact")

        assert result["detail"] == "compact"
        assert "insider_trades" not in result
        assert len(result["items"]) == 6
        assert result["items"][0]["symbol"] == "AAPL"
        assert result["items"][0] == {
            "symbol": "AAPL",
            "transaction_date": "2026-04-20",
            "filed_at": "2026-04-27T18:30:00-04:00",
            "transaction": "Sale",
            "shares": "10",
            "value_usd": "1000",
            "transaction_class": "executed_sale",
        }
        assert "sec_form_4" not in result["items"][0]
        assert "sec_form_4_link" not in result["items"][0]
        assert "insider_id" not in result["items"][0]
        assert "shares_total" not in result["items"][0]
        assert result["summary"]["buy_transactions"] == 2
        assert result["summary"]["sell_transactions"] == 3
        assert result["summary"]["top_executed_sales"][0] == {
            "symbol": "AAPL",
            "transactions": 1,
            "shares": 10.0,
            "value_usd": 1000.0,
        }
        assert result["summary"]["top_purchases"][0] == {
            "symbol": "AAPL",
            "transactions": 1,
            "shares": 5.0,
            "value_usd": 600.0,
        }
        assert result["summary"]["top_proposed_sales"] == []
        assert "top_symbols" not in result["summary"]
        assert result["pagination"]["returned"] == 6
        assert result["pagination"]["more_available"] == 0
        assert result["ordering"] == "filed_at_descending"

    @patch("mtdata.core.finviz.insider.get_insider_activity")
    def test_compact_deduplicates_before_summary(self, mock_get):
        duplicate = {
            "Ticker": "ATTO",
            "Insider Trading": "Goldman Sachs Group Inc",
            "Date": "2026-08-06",
            "SEC Form 4": "Aug 13 09:52 PM",
            "SEC Form 4 Link": "https://sec.example/atto",
            "Transaction": "Buy",
            "Cost": "17.00",
            "#Shares": "500000",
            "Value ($)": "8500000",
        }
        mock_get.return_value = {
            "success": True,
            "option": "latest",
            "insider_trades": [duplicate, dict(duplicate)],
        }

        result = _unwrap(finviz_insider_activity)(detail="compact")

        assert result["count"] == 1
        assert result["duplicates_removed"] == 1
        assert result["summary"]["buy_transactions"] == 1
        assert result["summary"]["top_purchases"][0]["transactions"] == 1

    @pytest.mark.parametrize("option", ["latest sales", "top week sales"])
    @patch("mtdata.core.finviz.insider.get_insider_activity")
    def test_sales_summary_separates_proposals_from_executions(
        self,
        mock_get,
        option,
    ):
        mock_get.return_value = {
            "success": True,
            "option": option,
            "insider_trades": [
                {
                    "Ticker": "CVX",
                    "Transaction": "Sale",
                    "#Shares": "317100",
                    "Value ($)": "63566861",
                },
                {
                    "Ticker": "CVX",
                    "Transaction": "Proposed Sale",
                    "#Shares": "317100",
                    "Value ($)": "63566849",
                },
            ],
        }

        result = _unwrap(finviz_insider_activity)(option=option, detail="compact")

        assert result["summary"]["sell_transactions"] == 1
        assert result["summary"]["proposed_sale_transactions"] == 1
        assert result["summary"]["top_executed_sales"] == [
            {
                "symbol": "CVX",
                "transactions": 1,
                "shares": 317100.0,
                "value_usd": 63566861.0,
            }
        ]
        assert result["summary"]["top_proposed_sales"] == [
            {
                "symbol": "CVX",
                "transactions": 1,
                "shares": 317100.0,
                "value_usd": 63566849.0,
            }
        ]

    @patch("mtdata.core.finviz.insider.get_insider_activity")
    def test_full_keeps_all_normalized_rows_including_urls(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "insider_trades": [
                {"Ticker": "AAPL", "SEC Form 4 Link": "https://sec.example/a"}
            ],
        }

        result = _unwrap(finviz_insider_activity)(detail="full")

        assert result["detail"] == "full"
        assert result["items"] == [
            {"symbol": "AAPL", "sec_form_4_link": "https://sec.example/a"}
        ]
        assert "insider_trades" not in result


class TestFinvizInsiderOutputContract:
    @patch("mtdata.core.finviz.insider.get_stock_insider_trades")
    def test_compact_normalizes_items(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "symbol": "AAPL",
            "total": 4,
            "insider_trades": [
                {
                    "Insider Trading": "Parekh Kevan",
                    "Relationship": "CFO",
                    "Transaction": "Sale",
                    "#Shares": "1534",
                    "Value ($)": "421850",
                    "SEC Form 4 Link": "https://sec.example/a",
                    "Insider_id": "123",
                },
                {"Insider Trading": "Cook Tim", "Transaction": "Buy"},
                {"Insider Trading": "Maestri Luca", "Transaction": "Sale"},
                {"Insider Trading": "Williams Jeff", "Transaction": "Sale"},
            ],
        }

        result = _unwrap(finviz_insider)("AAPL", detail="compact")

        assert result["detail"] == "compact"
        assert "insider_trades" not in result
        assert result["items"][0] == {
            "owner": "Parekh Kevan",
            "transaction": "Sale",
            "shares": "1534",
            "value_usd": "421850",
            "transaction_class": "executed_sale",
        }
        assert result["summary"]["sell_transactions"] == 3
        assert result["pagination"]["returned"] == 4
        assert result["pagination"]["more_available"] == 0

    @pytest.mark.parametrize("as_of", [(2026, 12, 19), (2027, 1, 1)])
    @patch("mtdata.core.finviz.insider.get_stock_insider_trades")
    def test_full_normalizes_items(self, mock_get, as_of):
        mock_get.return_value = {
            "success": True,
            "symbol": "AAPL",
            "insider_trades": [
                {"Insider Trading": "Parekh Kevan", "Date": "2026-04-27", "SEC Form 4": "Apr 27 06:30 PM"}
            ],
        }

        with patch("mtdata.core.finviz.insider.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(*as_of, tzinfo=timezone.utc)
            result = _unwrap(finviz_insider)("AAPL", detail="full")

        assert result["detail"] == "full"
        assert result["items"] == [
            {
                "owner": "Parekh Kevan",
                "sec_form_4": "Apr 27 06:30 PM",
                "date": "2026-04-27",
                "transaction_date": "2026-04-27",
                "filed_at": "2026-04-27T18:30:00-04:00",
            }
        ]
        assert "insider_trades" not in result


class TestFinvizProgressiveDisclosure:
    @patch("mtdata.core.finviz.insider.get_stock_insider_trades")
    def test_insider_compact_keeps_page_and_adds_counts(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "symbol": "AAPL",
            "total": 4,
            "insider_trades": [
                {"Transaction": "Buy", "Owner": "A"},
                {"Transaction": "Sale", "Owner": "B"},
                {"Transaction": "Option Exercise", "Owner": "C"},
                {"Transaction": "Buy", "Owner": "D"},
            ],
        }

        result = _unwrap(finviz_insider)("AAPL", detail="compact")

        assert result["detail"] == "compact"
        assert len(result["items"]) == 4
        assert "insider_trades" not in result
        assert result["summary"]["buy_transactions"] == 2
        assert result["summary"]["sell_transactions"] == 1
        assert result["pagination"]["returned"] == 4
        assert result["pagination"]["more_available"] == 0

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_compact_returns_latest_rows_and_summary(self, mock_get):
        rows = [
            {"Date": f"2026-01-0{i}", "Outer": "UBS", "Rating": "Buy"}
            for i in range(1, 6)
        ]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "ratings": rows}

        result = _unwrap(finviz_ratings)("AAPL", detail="compact")

        expected_rows = [
            {"date": f"2026-01-0{i}", "firm": "UBS", "rating": "Buy"}
            for i in range(1, 4)
        ]
        assert result["detail"] == "compact"
        assert result["ratings"] == expected_rows
        assert result["count"] == 3
        assert result["pagination"] == {
            "total": 5,
            "returned": 3,
            "offset": 0,
            "limit": 3,
            "has_more": True,
            "more_available": 2,
        }
        assert result["summary"]["latest"] == expected_rows[0]
        assert result["show_all_hint"] == (
            "Use --offset 3 for the next ratings page."
        )

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_limit_controls_returned_rows(self, mock_get):
        rows = [{"Date": f"2026-01-0{i}", "Rating": "Buy"} for i in range(1, 6)]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "ratings": rows}

        result = _unwrap(finviz_ratings)("AAPL", limit=2)

        assert result["detail"] == "compact"
        assert len(result["ratings"]) == 2
        assert result["count"] == 2
        assert result["pagination"]["total"] == 5
        assert result["pagination"]["more_available"] == 3

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_offset_fetches_followup_rows(self, mock_get):
        rows = [{"Date": f"2026-01-0{i}", "Rating": "Buy"} for i in range(1, 6)]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "ratings": rows}

        result = _unwrap(finviz_ratings)("AAPL", limit=2, offset=2)

        assert [row["date"] for row in result["ratings"]] == [
            "2026-01-03",
            "2026-01-04",
        ]
        assert result["pagination"] == {
            "total": 5,
            "returned": 2,
            "offset": 2,
            "limit": 2,
            "has_more": True,
            "more_available": 1,
        }
        assert result["show_all_hint"] == (
            "Use --offset 4 for the next ratings page."
        )

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_compact_removes_duplicate_price_target_strings(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "symbol": "AAPL",
            "ratings": [
                {
                    "Date": "2026-05-26",
                    "Status": "Reiterated",
                    "Firm": "BofA Securities",
                    "Rating": "Buy",
                    "Price": "$330 -> $380",
                }
            ],
        }

        result = _unwrap(finviz_ratings)("AAPL", detail="compact")
        row = result["ratings"][0]

        assert row["price_target_previous"] == 330.0
        assert row["price_target_new"] == 380.0
        assert "price" not in row
        assert "price_target_display" not in row
        assert result["summary"]["latest"] == row

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_full_detail_returns_full_history(self, mock_get):
        rows = [{"Date": f"2026-01-0{i}", "Rating": "Buy"} for i in range(1, 6)]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "ratings": rows}

        result = _unwrap(finviz_ratings)("AAPL", detail="full", limit=5)

        assert result["detail"] == "full"
        assert result["count"] == 5
        assert result["pagination"]["returned"] == 5
        assert result["pagination"]["more_available"] == 0

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_full_detail_honors_limit(self, mock_get):
        rows = [{"Date": f"2026-01-0{i}", "Rating": "Buy"} for i in range(1, 6)]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "ratings": rows}

        result = _unwrap(finviz_ratings)("AAPL", detail="full", limit=1)

        assert result["count"] == 1
        assert result["pagination"]["returned"] == 1
        assert result["pagination"]["more_available"] == 4

    @patch("mtdata.core.finviz.insider.get_stock_insider_trades")
    def test_insider_proposed_sales_are_not_counted_as_executed(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "symbol": "AAPL",
            "insider_trades": [
                {"Transaction": "Proposed Sale", "Owner": "A"},
                {"Transaction": "Sale", "Owner": "B"},
            ],
        }

        result = _unwrap(finviz_insider)("AAPL", detail="compact")

        assert result["summary"]["sell_transactions"] == 1
        assert result["summary"]["proposed_sale_transactions"] == 1
        assert [item["transaction_class"] for item in result["items"]] == [
            "proposed_sale",
            "executed_sale",
        ]

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_ratings_normalizes_mixed_date_formats(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "symbol": "AAPL",
            "ratings": [
                {"Date": "2026-04-28", "Rating": "Neutral"},
                {"Date": "2026-04-17 00:00:00", "Rating": "Outperform"},
            ],
        }

        result = _unwrap(finviz_ratings)("AAPL", detail="compact", limit=2)

        assert [row["date"] for row in result["ratings"]] == [
            "2026-04-28",
            "2026-04-17",
        ]

    @patch("mtdata.core.finviz.insider.get_stock_peers")
    def test_peers_compact_returns_top_five_and_counts(self, mock_get):
        peers = ["MSFT", "GOOGL", "META", "AMZN", "NVDA", "ORCL"]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "peers": peers}

        result = _unwrap(finviz_peers)("AAPL", detail="compact")

        assert result["detail"] == "compact"
        assert result["peers"] == peers[:5]
        assert result["count"] == 5
        assert result["pagination"] == {
            "total": 6,
            "returned": 5,
            "offset": 0,
            "limit": 5,
            "has_more": True,
            "more_available": 1,
        }
        assert result["show_all_hint"] == (
            "1 more peers available; pass --offset 5."
        )

    @patch("mtdata.core.finviz.insider.get_stock_peers")
    def test_peers_limit_controls_returned_rows(self, mock_get):
        peers = ["MSFT", "GOOGL", "META"]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "peers": peers}

        result = _unwrap(finviz_peers)("AAPL", limit=2)

        assert result["peers"] == ["MSFT", "GOOGL"]
        assert result["count"] == 2
        assert result["pagination"]["total"] == 3
        assert result["pagination"]["more_available"] == 1

    @patch("mtdata.core.finviz.insider.get_stock_peers")
    def test_peers_offset_fetches_followup_page(self, mock_get):
        peers = ["MSFT", "GOOGL", "META", "AMZN", "NVDA", "ORCL"]
        mock_get.return_value = {"success": True, "symbol": "AAPL", "peers": peers}

        result = _unwrap(finviz_peers)("AAPL", limit=2, offset=4)

        assert result["peers"] == ["NVDA", "ORCL"]
        assert result["pagination"] == {
            "total": 6,
            "returned": 2,
            "offset": 4,
            "limit": 2,
            "has_more": False,
            "more_available": 0,
        }

    @patch("mtdata.core.finviz.insider.get_stock_ratings")
    def test_finviz_detail_accepts_standard_alias_as_compact(self, mock_get):
        mock_get.return_value = {"success": True, "symbol": "AAPL", "ratings": []}

        result = _unwrap(finviz_ratings)("AAPL", detail="standard")  # type: ignore[arg-type]

        assert result["success"] is True
        assert result["detail"] == "compact"

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_forex_includes_normalized_pagination(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "pairs": [
                {"Ticker": "EURUSD", "Price": "1.10"},
                {"Ticker": "GBPUSD", "Price": "1.25"},
            ],
        }

        result = _unwrap(finviz_forex)(limit=1)

        assert result["pagination"] == {
            "total": 2,
            "returned": 1,
            "offset": 0,
            "limit": 1,
            "has_more": True,
            "more_available": 1,
        }
        assert result["selection_order"] == "provider_table_order"

    @patch("mtdata.core.finviz.markets.get_forex_performance")
    def test_forex_rank_by_applies_before_pagination(self, mock_get):
        mock_get.return_value = {
            "success": True,
            "pairs": [
                {"Ticker": "EURUSD", "Price": "1.10", "Perf Day": "0.1%"},
                {"Ticker": "GBPUSD", "Price": "1.25", "Perf Day": "1.4%"},
                {"Ticker": "USDJPY", "Price": "156.20", "Perf Day": "0.8%"},
            ],
        }

        result = _unwrap(finviz_forex)(rank_by="day", limit=1)

        assert result["rank_by"] == "day"
        assert result["order"] == "desc"
        assert result["selection_order"] == "perf_day_pct_descending"
        assert result["items"][0]["symbol"] == "GBPUSD"
        assert result["pagination"] == {
            "total": 3,
            "returned": 1,
            "offset": 0,
            "limit": 1,
            "has_more": True,
            "more_available": 2,
        }


def test_finviz_description_compact_truncates_long_text():
    from mtdata.core.finviz.fundamentals import _apply_finviz_description_detail
    long_text = 'A. ' + 'word ' * 300
    compact = _apply_finviz_description_detail(
        {'success': True, 'symbol': 'AAPL', 'description': long_text}, detail='compact'
    )
    assert compact['description_truncated'] is True
    assert compact['description_full_length'] == len(long_text)
    assert len(compact['description']) <= 600
    full = _apply_finviz_description_detail(
        {'success': True, 'symbol': 'AAPL', 'description': long_text}, detail='full'
    )
    assert 'description_truncated' not in full
    assert full['description'] == long_text

