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


class TestFinvizProgressiveDisclosure:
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
