"""Pages that were read are kept for a minute, so that no page is loaded twice for one question."""

import time

import pytest

from mtdata.core.asset_performance import asset_performance
from mtdata.core.calendar import calendar
from mtdata.core.equity_profile import equity_profile
from mtdata.core.screener import screener as screener_tool
from mtdata.services.finviz import client, get_crypto_performance
from tests.services.finviz._site import (
    BLOCK_PAGE,
    answer,
    calendar_feed,
    company_page,
    performance_page,
    screener,
)


def call(tool, **arguments):
    return tool.__wrapped__(**arguments)


def test_all_sections_of_a_profile_need_one_request(site):
    site.pages["/quote.ashx"] = company_page(ratings=[("2026-10-20", "Downgrade", "Loop Capital", "Buy → Hold", "$330")])
    result = call(equity_profile, symbol="AAPL", sections="all,description,ratings,peers,insider")
    assert len(site.requests) == 1
    assert result["fundamentals"]["price"] == 342.43
    assert result["peers"]["items"] == ["MSFT", "SONY"]
    assert result["ratings"]["items"] and result["description"]["text"]
    assert result["failed_sections"] == ["insider"]


@pytest.mark.parametrize("page", [answer("nf", 404), answer("no", 403), BLOCK_PAGE])
def test_a_page_that_does_not_come_is_asked_for_once_whatever_the_sections(site, page):
    site.pages["/quote.ashx"] = page
    result = call(equity_profile, symbol="AAPL", sections="summary,description,ratings,peers,insider")
    assert result["success"] is False
    assert result["operation"] == "equity_profile"
    assert len(site.requests) == 1


def test_the_same_question_within_a_minute_costs_nothing(site, new_york):
    site.pages["/screener.ashx"] = screener([{"Ticker": "A", "Price": "1.00"}])
    new_york("2026-12-22 10:00:00")
    first = call(screener_tool, filters="cap_mega")
    new_york("2026-12-22 10:00:50")
    again = call(screener_tool, filters="cap_mega")
    assert len(site.requests) == 1
    # The answer tells when the page was downloaded, not when the question came.
    assert first["data_fetched_at"] == again["data_fetched_at"] == "2026-12-22T15:00:00Z"
    call(screener_tool, filters="cap_large")
    assert len(site.requests) == 2

    client._pages.expire(time.monotonic() + 61)
    new_york("2026-12-22 10:01:01")
    assert call(screener_tool, filters="cap_mega")["data_fetched_at"] == "2026-12-22T15:01:01Z"
    assert len(site.requests) == 3


def test_an_unreadable_page_is_not_kept(site):
    site.pages["/screener.ashx"] = BLOCK_PAGE
    assert call(screener_tool)["error_code"] == "finviz_parse_error"
    site.pages["/screener.ashx"] = screener([{"Ticker": "A"}])
    assert call(screener_tool)["count"] == 1


def test_what_a_caller_does_with_an_answer_does_not_change_the_kept_page(site):
    coin = {"ticker": "BTCUSD", "label": "Bitcoin", "last": 73711.3, "perfDayPct": -1.27}
    site.pages["/crypto_performance.ashx"] = performance_page("crypto", [coin])
    get_crypto_performance()["coins"][0].clear()
    assert call(asset_performance, universe="crypto")["items"][0]["price"] == 73711.3
    assert len(site.requests) == 1


def test_calendars_say_when_they_were_read(site, new_york):
    new_york("2026-12-22 10:00")
    site.pages["/api/calendar/economic"] = [{"calendarId": 1, "event": "CPI", "date": "2026-12-23T08:30:00"}]
    site.pages["/api/calendar/earnings"] = calendar_feed([{"symbol": "A", "earningsdate": "2026-12-23"}], date_field="earningsdate")
    site.pages["/api/calendar/dividends"] = calendar_feed([{"symbol": "A", "exdate": "2026-12-23"}], date_field="exdate")
    for kind in ("economic", "earnings", "dividends"):
        result = call(calendar, kind=kind)
        assert result["count"] == 1
        assert (result["data_fetched_at"], result["is_realtime"]) == ("2026-12-22T15:00:00Z", False)
