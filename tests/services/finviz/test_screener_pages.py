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
