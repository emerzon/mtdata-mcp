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


@pytest.mark.parametrize(
    ("clock", "still_to_come"),
    [
        ("09:29", ["ANGH", "CTOR", "DJCO"]),
        ("09:30", ["CTOR", "DJCO"]),
        ("15:59", ["CTOR", "DJCO"]),
        ("16:01", ["CTOR", "DJCO"]),
        ("19:59", ["CTOR", "DJCO"]),
        ("20:00", []),
    ],
)
def test_reports_after_the_close_stay_until_the_evening_is_over(site, new_york, clock, still_to_come):
    site.pages["/screener.ashx"] = screener(reports(WEEK))
    new_york(f"2026-12-23 {clock}")
    result = earnings()
    assert symbols(result) == still_to_come
    # From the close on, nobody knows whether they have reported.
    status = "may already have reported" if "16:00" <= clock < "20:00" else None
    assert {row.get("report_status") for row in result["items"]} <= {status}
    if not still_to_come:
        assert result["message"] == "All 9 reports of this period are out."
        assert "--period next-week" in result["hint"]


@pytest.mark.parametrize(("clock", "first"), [("09:29", "X"), ("09:30", "CTOR")])
def test_a_report_without_a_session_counts_like_one_before_the_open(site, new_york, clock, first):
    # Its time is 0:00 for Finviz, so it stands at the beginning of its day.
    week = [*WEEK[:6], ("X", "Dec 23"), *WEEK[6:], ("Y", "Dec 24/b"), ("Z", "Dec 24/a")]
    site.pages["/screener.ashx"] = screener(reports(week))
    new_york(f"2026-12-23 {clock}")
    tickers = [ticker for ticker, _day in week]
    assert symbols(earnings()) == tickers[tickers.index(first) :]


BUSY_WEEK = [
    (f"D{day}{session}{number:03d}", f"Dec {21 + day}/{session}")
    for day, count in enumerate((300, 420, 460, 620, 100))
    for session in "ba"
    for number in range(count // 2)
]


@pytest.mark.parametrize(
    ("now", "first", "due", "most_requests"),
    [
        ("2026-12-21 08:00", "D0b000", 1_900, 1),
        ("2026-12-22 10:00", "D1a000", 1_390, 9),
        ("2026-12-23 12:00", "D2a000", 950, 9),
        ("2026-12-25 08:00", "D4b000", 100, 9),
        ("2026-12-25 17:00", "D4a000", 50, 9),
    ],
)
def test_the_first_report_still_due_is_found_in_a_few_requests(site, new_york, now, first, due, most_requests):
    site.pages["/screener.ashx"] = screener(reports(BUSY_WEEK), lambda token, _stock: token == "earningsdate_thisweek")
    new_york(now)
    result = earnings()
    wanted = [ticker for ticker, _day in BUSY_WEEK]
    begin = wanted.index(first)
    assert symbols(result) == wanted[begin : begin + 20]
    assert result["pagination"]["total"] == due
    assert result["reports_in_period"] == 1_900
    assert len(site.requests) <= most_requests
    # Every request asked for this week, not for the whole market.
    assert {request.params["f"] for request in site.requests} == {"earningsdate_thisweek"}

    known = len(site.requests)
    assert symbols(earnings(page=2)) == wanted[begin + 20 : begin + 40]
    assert len(site.requests) <= known + 2


def test_rows_outside_the_period_are_left_out_with_a_warning(site, new_york):
    rows = [("OLD", "Feb 04/a"), ("GOOD", "Dec 24/a"), ("BAD", "soon")]
    site.pages["/screener.ashx"] = screener(reports(rows))
    new_york("2026-12-22 10:00")
    result = earnings(include_elapsed=True)
    assert symbols(result) == ["GOOD"]
    assert result["period_rows_rejected"] == 2
    assert result["partial"] is True
    assert "Left out 2 rows" in result["warnings"][0]


def test_a_row_that_cannot_be_read_does_not_hide_the_reports_to_come(site, new_york):
    site.pages["/screener.ashx"] = screener(reports([*WEEK[:3], ("DUE", "Dec 24/a"), ("BAD", "soon")]))
    new_york("2026-12-24 10:00")
    result = earnings()
    assert symbols(result) == ["DUE"]
    assert "Left out 1 rows" in result["warnings"][0]


def test_an_answer_for_other_days_is_no_empty_week(site, new_york):
    site.pages["/screener.ashx"] = screener(reports([("OLD", "Feb 04/a"), ("OLDER", "Feb 05/a")]))
    new_york("2026-12-22 10:00")
    result = earnings()
    assert result["success"] is False
    assert result["error_code"] == "finviz_no_data"
    assert "from 2026-12-21 to 2026-12-27" in result["error"] and "Feb 04/a" in result["error"]


@pytest.mark.parametrize(
    ("period", "cell", "day", "monday"),
    [
        ("this-week", "Dec 29/a", "2026-12-29", "2026-12-28"),
        ("next-week", "Jan 05/a", "2027-01-05", "2027-01-04"),
        ("previous-week", "Dec 22/a", "2026-12-22", "2026-12-21"),
    ],
)
def test_on_a_weekend_the_week_is_the_one_that_finviz_means(site, new_york, period, cell, day, monday):
    # As if a new week began on Sunday, 27 December.
    site.pages["/screener.ashx"] = screener(reports([("A", cell)]))
    new_york("2026-12-27 12:00")
    result = earnings(period=period)
    assert (result["period_start"], result["items"][0]["earnings_date"]) == (monday, day)


@pytest.mark.parametrize("period, token", [("next-week", "nextweek"), ("this-month", "thismonth"), ("previous-week", "prevweek")])
def test_each_period_has_its_own_filter(site, new_york, period, token):
    site.pages["/screener.ashx"] = screener([])
    new_york("2026-12-22 10:00")
    result = earnings(period=period)
    assert result["message"] == "Finviz lists no reports for this period."
    assert result["include_elapsed"] is (period == "previous-week")
    assert site.requests[0].params["f"] == f"earningsdate_{token}"


def test_a_row_shows_day_session_and_the_delayed_price(site, new_york):
    cells = {
        "Ticker": "PAYX", "Earnings": "Dec 22/b", "Market Cap": "39.44B", "Price": "110.80", "Change %": "1.19%",
        "Volume": "2,298,437", "Profit M": "27.16%", "Dividend Yield": "4.37%", "Curr R": "1.27",
    }  # fmt: skip
    site.pages["/screener.ashx"] = screener([cells])
    new_york("2026-12-21 12:00")
    result = earnings()
    assert result["items"] == [
        {
            "symbol": "PAYX",
            "earnings_date": "2026-12-22",
            "earnings_timing": "before_market",
            "market_cap": "39.44B",
            "price": 110.8,
            "price_change_pct": 1.19,
            "volume": 2_298_437,
        }
    ]
    assert result["price_change_basis"] == "daily_market_move"
    assert result["units"] == {"price_change_pct": "percent (1.0 = 1%)"}
    assert "--start 2026-12-21 --end 2026-12-27" in result["hint"]
    full = earnings(detail="full")
    assert full["items"][0]["profit_margin"] == 27.16
    assert full["items"][0]["dividend_yield"] == 4.37
    assert full["items"][0]["current_ratio"] == 1.27
    assert full["units"]["profit_margin"] == "percent (1.0 = 1%)"


@pytest.mark.parametrize(
    ("now", "period", "cell", "day"),
    [("2026-12-21 12:00", "next-week", "Jan 02/a", "2027-01-02"), ("2027-01-04 12:00", "previous-week", "Dec 30/b", "2026-12-30")],
)
def test_the_year_of_a_date_follows_from_the_period(site, new_york, now, period, cell, day):
    site.pages["/screener.ashx"] = screener(reports([("X", cell)]))
    new_york(now)
    assert earnings(period=period)["items"][0]["earnings_date"] == day


def test_wrong_inputs_are_refused_before_a_request(site):
    period = earnings(period="Bad")
    assert period["error_code"] == "finviz_earnings_invalid_period"
    assert period["valid_values"]["period"] == ["this-week", "next-week", "previous-week", "this-month"]
    assert earnings(detail="banana")["error_code"] == "finviz_earnings_invalid_detail"
    assert site.requests == []
