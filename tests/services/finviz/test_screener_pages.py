"""The screener on small pages of a stand-in site, read by finvizfinance itself."""

import pytest

from mtdata.core.screener import screener as screener_tool
from mtdata.services.finviz.client import FINVIZ_HTTP_TIMEOUT
from tests.services.finviz._site import BLOCK_PAGE, screener

screen = screener_tool.__wrapped__


def stocks(count, **cells):
    return [{"Ticker": f"T{number:03d}", "Price": f"{number}.50", **cells} for number in range(count)]


def symbols(result):
    return [row["symbol"] for row in result["items"]]


def test_a_screen_lists_stocks_with_the_filter_and_order_that_were_asked_for(site):
    site.pages["/screener.ashx"] = screener(stocks(2, **{"P/E": "39.86", "Change %": "-0.14%", "Market Cap": "5.07T", "Volume": "-"}))
    result = screen(filters="cap_mega,exch_nasd", order="price")
    assert symbols(result) == ["T000", "T001"]
    assert result["items"][1] == {
        "symbol": "T001",
        "price": 1.5,
        "change_pct": -0.14,
        "volume": None,
        "market_cap": 5_070_000_000_000,
        "market_cap_formatted": "5.07T",
        "pe_ratio": 39.86,
    }
    assert result["pagination"]["total"] == 2
    (request,) = site.requests
    assert set(request.params["f"].split(",")) == {"cap_mega", "exch_nasd"}
    assert request.params["o"] == "price"


def test_no_match_is_said_only_when_the_page_says_so(site):
    site.pages["/screener.ashx"] = screener([])
    empty = screen(filters="cap_mega")
    assert empty["success"] is True and empty["items"] == []
    assert empty["pagination"]["total"] == 0
    assert empty["message"] == "No stocks matched the filter criteria"

    for page in (BLOCK_PAGE, "<html><body><table><tr><td>A new layout</td></tr></table></body></html>"):
        site.pages["/screener.ashx"] = page
        unreadable = screen(filters="cap_large")
        assert unreadable["success"] is False
        assert unreadable["error_code"] == "finviz_parse_error"
        assert unreadable["retryable"] is False
        assert "items" not in unreadable and "stocks" not in unreadable


@pytest.mark.parametrize(
    ("limit", "page", "offsets", "first", "count"),
    [
        (20, 1, [1], "T000", 20),
        (20, 5, [81], "T080", 20),
        (10, 2, [1], "T010", 10),
        (30, 2, [21, 41], "T030", 30),
        (50, 3, [101], "T100", 5),
    ],
)
def test_only_the_pages_that_hold_the_rows_are_loaded(site, limit, page, offsets, first, count):
    site.pages["/screener.ashx"] = screener(stocks(105))
    result = screen(limit=limit, page=page)
    assert [int(request.params["r"]) for request in site.requests] == offsets
    assert symbols(result)[0] == first
    assert result["count"] == count
    assert result["pagination"]["total"] == 105
    assert result["pagination"]["offset"] == (page - 1) * limit
    assert result["pagination"]["has_more"] is (page * limit < 105)


def test_a_page_behind_the_end_is_empty_but_keeps_the_total(site):
    site.pages["/screener.ashx"] = screener(stocks(25))
    result = screen(page=9)
    assert result["success"] is True and result["items"] == []
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["has_more"] is False
    assert "message" not in result


def test_a_large_limit_is_capped_and_says_so(site, monkeypatch):
    monkeypatch.setattr("mtdata.services.finviz.pagination.FINVIZ_PAGE_LIMIT_MAX", 40)
    site.pages["/screener.ashx"] = screener(stocks(100))
    result = screen(limit=1_000, page=2)
    assert symbols(result)[0] == "T040" and result["count"] == 40
    assert result["pagination"]["limit"] == 40
    assert "limit was capped from 1000 to 40 by the Finviz provider adapter." in result["warnings"]


def test_the_configured_timeout_is_used_and_nothing_is_printed(site, capsys):
    site.pages["/screener.ashx"] = screener([])
    screen()
    assert [request.timeout for request in site.requests] == [FINVIZ_HTTP_TIMEOUT]
    # Standard output is the protocol channel of the MCP server.
    assert capsys.readouterr().out == ""


def test_our_page_size_is_that_of_the_library():
    from finvizfinance.screener.base import Base

    from mtdata.services.finviz.pages import SCREEN_PAGE_ROWS

    assert SCREEN_PAGE_ROWS == Base.size


# Cells of the recorded pages of 24 October and 24 December 2026.
AGILENT = {
    "Ticker": "A", "Market Cap": "48.79B", "P/E": "34.07", "Forward P/E": "25.77", "PEG": "2.61", "P/S": "6.62", "P/B": "6.63",
    "P/C": "27.76", "P/FCF": "38.51", "EPS This Y": "10.95%", "EPS Next Y": "8.28%", "EPS Past 5Y": "14.68%",
    "EPS Next 5Y": "9.87%", "Sales Past 5Y": "5.41%", "Beta": "1.25", "ATR": "5.02", "SMA20": "0.67%", "SMA50": "7.22%",
    "SMA200": "27.94%", "52W High": "-3.37%", "52W Low": "59.73%", "RSI": "57.25", "Change from Open %": "-0.05%",
    "Gap": "-0.42%", "Outstanding": "85.79M", "Float": "55.34M", "Insider Own": "35.49%", "Insider Trans": "0.00%",
    "Inst Own": "7.42%", "Inst Trans": "-", "Short Float": "1.01%", "Short Ratio": "0.68", "Perf Week": "2.40%",
    "Perf Month": "-17.59%", "Perf Quart": "-69.15%", "Perf Half": "-60.82%", "Perf YTD": "-66.48%", "Perf Year": "-67.96%",
    "Dividend Yield": "5.54%", "ROA": "10.50%", "ROE": "12.20%", "ROIC": "11.95%", "Curr R": "4.11", "Debt/Eq": "0.01",
    "Gross M": "28.60%", "Oper M": "13.27%", "Profit M": "9.57%", "Price": "173.07", "Change %": "-0.47%", "Volume": "1,760,839",
}  # fmt: skip


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        ("valuation", {
            "market_cap": 48_790_000_000, "market_cap_formatted": "48.79B", "pe_ratio": 34.07, "forward_pe": 25.77, "peg": 2.61,
            "price_to_sales": 6.62, "price_to_book": 6.63, "price": 173.07,
        }),
        ("technical", {
            "price": 173.07, "change_pct": -0.47, "volume": 1_760_839, "rsi_14": 57.25, "atr_14": 5.02, "beta": 1.25,
            "sma20_distance_pct": 0.67, "sma50_distance_pct": 7.22, "sma200_distance_pct": 27.94,
            "high_52w_distance_pct": -3.37, "low_52w_distance_pct": 59.73,
        }),
        ("ownership", {
            "insider_own": 35.49, "insider_trans": 0.0, "inst_own": 7.42, "inst_trans": None, "short_float": 1.01, "short_ratio": 0.68,
        }),
        ("performance", {
            "performance_week": 2.4, "performance_month": -17.59, "performance_quarter": -69.15, "performance_half_year": -60.82,
            "performance_year": -67.96, "performance_ytd": -66.48,
        }),
        ("financial", {
            "profit_margin": 9.57, "operating_margin": 13.27, "gross_margin": 28.6, "return_on_assets": 10.5,
            "return_on_equity": 12.2, "return_on_invested_capital": 11.95, "current_ratio": 4.11, "debt_to_equity": 0.01,
        }),
    ],
)  # fmt: skip
def test_each_view_shows_its_metrics_as_printed(site, view, expected):
    site.pages["/screener.ashx"] = screener([AGILENT])
    result = screen(view=view)
    assert result["items"] == [{"symbol": "A", **expected}]
    percents = {name for name, value in expected.items() if name.endswith("_pct") or name.startswith("performance_")}
    for name in percents:
        assert result["units"][name] == "percent (1.0 = 1%)"


def test_full_detail_names_all_columns_and_keeps_growth_in_percent(site):
    site.pages["/screener.ashx"] = screener([AGILENT])
    (row,) = screen(view="valuation", detail="full")["items"]
    assert row["eps_next_year_growth_pct"] == 8.28
    assert row["eps_past_5y_cagr_pct"] == 14.68
    assert row["sales_past_5y_cagr_pct"] == 5.41
    assert screen(view="technical", detail="full")["items"][0]["change_from_open_pct"] == -0.05
    owners = screen(view="ownership", detail="full")
    assert owners["items"][0]["shares_float"] == 55_340_000
    assert owners["units"]["price"] == "USD_per_share"
    assert owners["units"]["short_float"] == "percent (1.0 = 1%)"
    assert owners["units"]["short_ratio"] == "days_to_cover"


def test_a_cell_that_is_no_number_does_not_spoil_the_screen(site):
    site.pages["/screener.ashx"] = screener([{**AGILENT, "P/E": "N/A"}, {**AGILENT, "Ticker": "B", "Market Cap": "4.56T"}])
    first, second = screen(view="valuation")["items"]
    assert first["pe_ratio"] is None and first["forward_pe"] == 25.77
    assert second["market_cap"] == 4_560_000_000_000
