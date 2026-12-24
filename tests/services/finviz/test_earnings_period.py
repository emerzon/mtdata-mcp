"""The earnings of a week or month, read from the screener of a stand-in site."""

import pytest

from mtdata.core.calendar import calendar as calendar_tool
from tests.services.finviz._site import screener

# The recorded week of 21 December 2026, in the order of the site: by day, before the open first.
WEEK = [
    ("EBF", "Dec 21/b"), ("LGPS", "Dec 21/b"), ("RFIL", "Dec 21/a"), ("PAYX", "Dec 22/b"), ("KBH", "Dec 22/a"),
    ("SRXH", "Dec 22/a"), ("ANGH", "Dec 23/b"), ("CTOR", "Dec 23/a"), ("DJCO", "Dec 23/a"),
]  # fmt: skip


def earnings(**arguments):
    return calendar_tool.__wrapped__(kind="earnings", view="period", **arguments)


def reports(rows):
    return [{"Ticker": ticker, "Earnings": day, "Price": "10.00", "Market Cap": "1.00B"} for ticker, day in rows]


def symbols(result):
    return [row["symbol"] for row in result["items"]]


def test_companies_that_have_reported_are_left_out(site, new_york):
    site.pages["/screener.ashx"] = screener(reports(WEEK))
    new_york("2026-12-22 10:00")
    result = earnings(limit=3)
    assert symbols(result) == ["KBH", "SRXH", "ANGH"]
    assert result["pagination"]["total"] == 5
    assert (result["period_start"], result["period_end"]) == ("2026-12-21", "2026-12-27")
    assert result["items"][0]["earnings_date"] == "2026-12-22"
    assert result["items"][0]["earnings_timing"] == "after_market"
    assert symbols(earnings(limit=3, page=2)) == ["CTOR", "DJCO"]
    assert {request.params["f"] for request in site.requests} == {"earningsdate_thisweek"}
    assert {request.params["o"] for request in site.requests} == {"earningsdate"}


def test_the_whole_week_with_what_is_over(site, new_york):
    site.pages["/screener.ashx"] = screener(reports(WEEK))
    new_york("2026-12-23 12:00")
    result = earnings(include_elapsed=True)
    assert symbols(result) == [ticker for ticker, _day in WEEK]
    assert result["pagination"]["total"] == len(WEEK)


def test_rows_outside_the_period_are_rejected_with_a_warning(site, new_york):
    rows = [("OLD", "Feb 04/a"), ("GOOD", "Dec 24/a"), ("BAD", "soon")]
    site.pages["/screener.ashx"] = screener(reports(rows))
    new_york("2026-12-22 10:00")
    result = earnings()
    assert symbols(result) == ["GOOD"]
    assert result["period_rows_rejected"] == 2
    assert result["partial"] is True
    assert "2 provider row(s)" in result["warnings"][0]


@pytest.mark.parametrize("period, token", [("next-week", "nextweek"), ("this-month", "thismonth"), ("previous-week", "prevweek")])
def test_each_period_has_its_own_filter(site, new_york, period, token):
    site.pages["/screener.ashx"] = screener([])
    new_york("2026-12-22 10:00")
    assert earnings(period=period)["success"] is True
    assert site.requests[0].params["f"] == f"earningsdate_{token}"
