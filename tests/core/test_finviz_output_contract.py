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
