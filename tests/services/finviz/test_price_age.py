"""What the answers say about the age of a price: Finviz names a delay, but never the time of a price."""

import pytest

from mtdata.core.asset_performance import asset_performance
from mtdata.core.calendar import calendar
from mtdata.core.equity_profile import equity_profile
from mtdata.core.screener import screener as screener_tool
from tests.services.finviz._site import company_page, performance_page, screener

# (tool, arguments, whether it shows US shares)
ANSWERS = {
    "profile": (equity_profile, {"symbol": "AAPL"}, True),
    "screener": (screener_tool, {}, True),
    "earnings_period": (calendar, {"kind": "earnings", "view": "period"}, True),
    "forex": (asset_performance, {"universe": "forex"}, False),
    "crypto": (asset_performance, {"universe": "crypto"}, False),
    "futures": (asset_performance, {"universe": "futures"}, False),
}


@pytest.fixture
def ask(site):
    site.pages["/quote.ashx"] = company_page()
    site.pages["/screener.ashx"] = screener([{"Ticker": "A", "Price": "1.00", "Earnings": "Dec 24/a"}])
    row = {"ticker": "EURUSD", "label": "EUR/USD", "last": 1.1, "perfDayPct": 0.1, "perfWeekPct": 0.2}
    for market in ("forex", "crypto", "futures"):
        site.pages[f"/{market}_performance.ashx"] = performance_page(market, [row])

    def run(name, **more):
        tool, arguments, _us_shares = ANSWERS[name]
        result = tool.__wrapped__(**arguments, **more)
        assert result["success"] is True
        return result

    return run


@pytest.mark.parametrize("name", ANSWERS)
def test_the_delay_is_stated_once(ask, new_york, name):
    new_york("2026-12-22 11:00")
    result = ask(name)
    assert result["nominal_provider_delay_minutes"] == {"minimum": 15, "maximum": 20}
    assert not {"freshness", "data_delayed", "data_quality", "price_source"} & result.keys()
    assert not [key for key in result if key.startswith(("observation_", "session_"))]
    us_shares = ANSWERS[name][2]
    assert result.get("market_state") == ("open" if us_shares else None)
    assert "latest_completed_session" not in result
    assert not [text for text in result.get("warnings", []) if "trading hours" in text]
    for row in result.get("items", []):
        assert not {"data_delayed", "price_source", "contract_identity_status", "series_basis"} & row.keys()


@pytest.mark.parametrize(("view", "stated"), [("performance", True), ("financial", False), ("ownership", False)])
def test_a_screen_without_prices_says_nothing_about_their_age(site, new_york, view, stated):
    new_york("2026-12-22 18:00")
    site.pages["/screener.ashx"] = screener([{"Ticker": "A", "Price": "1.00", "Perf Week": "2%", "ROE": "9%", "Inst Own": "5%"}])
    result = screener_tool.__wrapped__(view=view)
    assert result["count"] == 1
    assert ("market_state" in result) is ("warnings" in result) is stated
    # All columns are there in full detail, so the price is as well.
    assert "market_state" in screener_tool.__wrapped__(view=view, detail="full")


@pytest.mark.parametrize("name", ANSWERS)
def test_full_detail_explains_that_no_time_is_known(ask, new_york, name):
    new_york("2026-12-22 11:00")
    result = ask(name, detail="full")
    assert result["observation_time_status"] == "provider_timestamp_unavailable"
    assert "does not say when a price was observed" in result["observation_time_note"]


@pytest.mark.parametrize(
    ("now", "state", "last_close"),
    [
        ("2026-12-22 08:00", "pre_market", "2026-12-21T21:00:00Z"),
        ("2026-12-22 18:00", "after_hours", "2026-12-22T21:00:00Z"),
        ("2026-12-22 21:00", "closed", "2026-12-22T21:00:00Z"),
        # The market closes at 13:00 on 24 December, and trading after hours ends at 17:00.
        ("2026-12-24 12:59", "open", None),
        ("2026-12-24 14:00", "after_hours", "2026-12-24T18:00:00Z"),
        ("2026-12-24 17:30", "closed", "2026-12-24T18:00:00Z"),
        ("2026-12-25 12:00", "closed", "2026-12-24T18:00:00Z"),
        ("2026-12-27 12:00", "closed", "2026-12-24T18:00:00Z"),
        ("2026-11-30 03:00", "closed", "2026-11-27T18:00:00Z"),
    ],
)
def test_outside_regular_hours_the_last_close_is_named(ask, new_york, now, state, last_close):
    new_york(now)
    result = ask("profile")
    assert (result["market_state"], result.get("latest_completed_session")) == (state, last_close)
    warnings = result.get("warnings", [])
    assert warnings == (
        ["Outside regular US trading hours, prices can be those of latest_completed_session."] if last_close else []
    )
