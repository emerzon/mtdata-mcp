"""What the tools say when a Finviz page does not come or cannot be read."""

import pytest
import requests

from mtdata.core.asset_performance import asset_performance
from mtdata.core.calendar import calendar
from mtdata.core.equity_profile import equity_profile
from mtdata.core.news import news
from mtdata.core.screener import screener
from tests.services.finviz._site import (
    BLOCK_PAGE,
    answer,
    company_page,
    performance_page,
)


def call(tool, **arguments):
    return tool.__wrapped__(**arguments)


# (tool, arguments, address)
PAGES = {
    "screener": (screener, {}, "/screener.ashx"),
    "earnings_period": (calendar, {"kind": "earnings", "view": "period"}, "/screener.ashx"),
    "economic": (calendar, {}, "/api/calendar/economic"),
    "earnings": (calendar, {"kind": "earnings"}, "/api/calendar/earnings"),
    "dividends": (calendar, {"kind": "dividends"}, "/api/calendar/dividends"),
    "futures": (asset_performance, {"universe": "futures"}, "/futures_performance.ashx"),
    "insider": (asset_performance, {"universe": "insider"}, "/insidertrading"),
    "company": (equity_profile, {"symbol": "AAPL"}, "/quote.ashx"),
}


@pytest.fixture(autouse=True)
def waits(site, monkeypatch):
    """How long the library waited before each repetition."""
    pauses = []
    monkeypatch.setattr("finvizfinance.util.time.sleep", pauses.append)
    return pauses


@pytest.mark.parametrize("name", PAGES)
def test_a_missing_page_is_the_users_mistake_only_if_a_ticker_was_given(site, name):
    tool, arguments, path = PAGES[name]
    site.pages[path] = answer("Not found", 404)
    result = call(tool, **arguments)
    assert result["success"] is False
    assert result["retryable"] is False
    assert result["error_code"] == ("finviz_symbol_not_found" if name == "company" else "finviz_endpoint_moved")
    assert ("ticker" in result["remediation"]) is (name == "company")


@pytest.mark.parametrize("name", PAGES)
def test_a_page_that_is_not_the_expected_one_cannot_be_read(site, name):
    tool, arguments, path = PAGES[name]
    site.pages[path] = BLOCK_PAGE
    result = call(tool, **arguments)
    assert result["success"] is False
    assert result["error_code"] == "finviz_parse_error"
    assert result["error"] == "The Finviz page could not be read: access is blocked, or the page has changed."
    assert result["retryable"] is False


@pytest.mark.parametrize(
    ("name", "page"),
    [
        ("headlines", company_page(news=[("23.12.2026 08:01", "Apple rises", "Reuters")])),
        ("ratings", company_page(ratings=[("12/23/2026", "Upgrade", "DZ Bank", "Buy", "$300")])),
        ("earnings", {"items": [], "totalItemsCount": "many"}),
        ("economic", [{"calendarId": 1, "event": "CPI", "time": "2026-12-23T08:30:00"}]),
        ("economic", answer(b"\x81\x8d[1]")),
        ("futures", performance_page("futures", [{"ticker": "GC", "label": "Gold", "change": 0.4}])),
    ],
    ids=["headline date", "rating date", "number of reports", "release date", "broken text", "changes"],
)
def test_a_value_in_another_form_is_a_changed_page_and_no_wrong_parameter(site, name, page):
    more = {
        "headlines": (news, {"symbol": "AAPL", "view": "ticker"}, "/quote.ashx"),
        "ratings": (equity_profile, {"symbol": "AAPL", "sections": "ratings"}, "/quote.ashx"),
    }
    tool, arguments, path = (PAGES | more)[name]
    site.pages[path] = page
    result = call(tool, **arguments)
    assert (result["error_code"], result["retryable"]) == ("finviz_parse_error", False)


@pytest.mark.parametrize(
    ("page", "code", "retryable", "requests_made"),
    [
        (answer("Just a moment...", 403), "finviz_provider_blocked", True, 3),
        (answer("no", 403), "finviz_provider_blocked", True, 1),
        (answer("no", 401), "finviz_unauthorized", False, 1),
        (answer("no", 503), "finviz_upstream_error", True, 3),
        (requests.ReadTimeout("read timed out"), "finviz_timeout", True, 3),
        (requests.ConnectTimeout("Max retries exceeded with url: /screener.ashx?r=401"), "finviz_timeout", True, 3),
        (requests.ConnectionError("no route"), "finviz_connection_error", True, 1),
    ],
)
def test_failures_are_told_apart_by_what_happened(site, waits, page, code, retryable, requests_made):
    site.pages["/screener.ashx"] = page
    result = call(screener)
    assert (result["error_code"], result["retryable"]) == (code, retryable)
    assert len(site.requests) == requests_made
    assert sum(waits) <= 8


def test_an_outdated_library_is_named(site, monkeypatch):
    monkeypatch.delattr("finvizfinance.util.perf_frame")
    result = call(screener)
    assert result["error_code"] == "dependency_missing"
    assert "finvizfinance 1.7.1" in result["error"]
    assert "pip install" in result["remediation"]
    assert site.requests == []


@pytest.mark.parametrize("sections", ["summary", "all"])
def test_a_company_page_without_metrics_is_no_empty_success(site, sections):
    site.pages["/quote.ashx"] = company_page(metrics=None)
    result = call(equity_profile, symbol="AAPL", sections=sections, detail="full")
    assert result["success"] is False
    assert result["error_code"] == "finviz_parse_error"


def test_not_found_on_the_page_itself(site):
    site.pages["/quote.ashx"] = '<table><tr><td class="body-text">"ZZZZZ" not found.</td></tr></table>'
    result = call(equity_profile, symbol="ZZZZZ")
    assert result["error_code"] == "finviz_symbol_not_found"
    assert result["error"].startswith("Symbol not found: Finviz has no page for ZZZZZ")


@pytest.mark.parametrize("section", ["description", "ratings", "peers", "insider"])
def test_a_company_without_such_a_part_is_told_from_a_failure(site, section):
    site.pages["/quote.ashx"] = company_page(peers="", description="\n")
    result = call(equity_profile, symbol="AAPL", sections=section)
    assert result["success"] is False
    assert result["error_code"] == "finviz_no_data"
    assert result["error"].startswith("Finviz lists no ")
    assert result["retryable"] is False

    both = call(equity_profile, symbol="AAPL", sections=f"summary,{section}")
    assert both["success"] is True and both["fundamentals"]["price"] == 342.43
    assert both["section_errors"][section]["error_code"] == "finviz_no_data"


@pytest.mark.parametrize(
    ("headers", "seconds"), [({"Retry_After": "7"}, 7), ({}, 60), ({"Retry_After": "soon"}, 60), ({"Retry_After": "0"}, 60)]
)
def test_finviz_is_left_alone_for_as_long_as_it_wants(site, waits, monkeypatch, headers, seconds):
    clock = [1_000.0]
    monkeypatch.setattr("mtdata.services.finviz.client.time.monotonic", lambda: clock[0])
    site.pages["/screener.ashx"] = answer("Too many requests", 429, **headers)
    first = call(screener)
    assert (first["error_code"], first["retryable"], first["retry_after_seconds"]) == ("finviz_rate_limited", True, seconds)
    assert waits == [] and len(site.requests) == 1

    # No other tool asks before the pause is over, and all say how long it still takes.
    clock[0] += seconds - 2.5
    profile = call(equity_profile, symbol="AAPL", sections="summary,ratings,peers")
    assert (profile["error_code"], profile["retry_after_seconds"]) == ("finviz_rate_limited", 3)
    assert len(site.requests) == 1

    clock[0] += 3
    site.pages["/quote.ashx"] = company_page()
    assert call(equity_profile, symbol="AAPL")["success"] is True
