"""The published levels of detail change the answers of the tools that read Finviz."""

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.detail_levels import DETAIL_LEVELS
from tests.core._levels import levels_that_count
from tests.services.finviz._site import company_page, performance_page, screener
from tests.services.finviz.test_economic_calendar import WEEK, feed
from tests.services.finviz.test_market_pages import AUDUSD


@pytest.fixture
def pages(site, new_york):
    new_york("2026-12-20 12:00")
    site.pages.update({
        "/forex_performance.ashx": performance_page("forex", [AUDUSD]),
        "/api/calendar/economic": [{**row, "actual": "4.3%"} for row in feed(WEEK)],
        "/screener.ashx": screener([{"Ticker": "A", "Company": "Agilent", "Price": "10.00"}]),
        "/quote.ashx": company_page(description="Makes phones. " * 100),
    })


@pytest.mark.parametrize("tool, arguments", [
    ("asset_performance", {"universe": "forex"}), ("calendar", {"start": "2026-12-21", "end": "2026-12-25"}),
    ("equity_profile", {"symbol": "AAPL", "sections": "summary,description"}), ("screener", {}),
])
def test_every_published_level_changes_the_answer(pages, tool, arguments):
    bootstrap_tools()
    assert levels_that_count(tool, **arguments) == DETAIL_LEVELS[tool].keys()
