"""The calendar of economic releases on a stand-in site, asked through the public tool."""

from datetime import date, timedelta

import pytest

from mtdata.core.calendar import calendar as calendar_tool
from mtdata.services.finviz import client
from mtdata.services.finviz.utils import economic_release_country


def releases(**arguments):
    return calendar_tool.__wrapped__(kind="economic", **arguments)


def names(result):
    return [row["event"] for row in result["items"]]


# (ticker, event, time in New York, importance): tickers as in the answer recorded on 24 December 2026, and some that
# Finviz has used before.
WEEK = [
    ("UNITEDSTACHIFEDNATAC", "Chicago Fed National Activity Index", "2026-12-21T08:30:00", 2),
    ("USD CALENDAR", "CB Consumer Confidence", "2026-12-22T10:00:00", 2),
    ("APICRUDEOIL", "API Crude Oil Stock Change", "2026-12-22T18:00:00", 2),
    ("GDP CQOQ", "GDP Growth Rate QoQ Final", "2026-12-23T08:30:00", 3),
    ("IJCUSA", "Initial Jobless Claims", "2026-12-23T08:30:00", 2),
    ("PPI YOY", "PPI YoY", "2026-12-23T08:31:00", 1),
    ("NHSLTOT", "New Home Sales", "2026-12-23T10:00:00", 2),
    ("CONSSENT", "Michigan Consumer Sentiment Final", "2026-12-23T10:01:00", 3),
    ("FDTR", "Fed Cook Speech", "2026-12-24T09:30:00", 2),
    ("HOLIDAYSUNITED STAT", "Christmas", "2026-12-25T00:00:00", 1),
]


def feed(rows):
    return [
        {"calendarId": number, "ticker": ticker, "event": event, "date": date, "importance": importance, "allDay": "T00:" in date}
        for number, (ticker, event, date, importance) in enumerate(rows)
    ]


@pytest.fixture
def week(site, new_york):
    new_york("2026-12-20 12:00")
    site.pages["/api/calendar/economic"] = feed(WEEK)
    return {"start": "2026-12-21", "end": "2026-12-25"}


@pytest.mark.parametrize(
    "filters",
    [
        {}, {"currency": "USD"}, {"country": "US"}, {"country": "United States"}, {"country": "USD"},
        {"country": "USA", "currency": "usd"},
    ],  # fmt: skip
)
def test_a_us_filter_keeps_every_us_release_in_order_of_time(week, filters):
    result = releases(**week, **filters)
    assert names(result) == [event for _ticker, event, _date, _importance in WEEK]
    assert {(row["country_code"], row["country_attribution"]) for row in result["items"]} == {("US", "provider_coverage")}
    assert not {"excluded_events", "unclassified_events_count", "high_impact_unattributed_count"} & result.keys()


def test_pages_follow_the_time_also_with_a_filter(week):
    first = releases(**week, currency="USD", limit=4)
    second = releases(**week, currency="USD", limit=4, page=2)
    assert names(first) + names(second) == [event for _ticker, event, _date, _importance in WEEK][:8]
    assert first["pagination"]["total"] == 10


@pytest.mark.parametrize("filters", [{"currency": "EUR"}, {"country": "DE"}, {"country": "Japan"}])
def test_another_region_gets_no_us_release_and_an_explanation(week, filters):
    result = releases(**week, **filters)
    assert result["success"] is True and result["items"] == []
    (warning,) = result["warnings"]
    assert "US releases only" in warning and "does not mean that none are due" in warning


def test_a_release_of_another_region_is_told_by_its_ticker(site, new_york):
    new_york("2026-12-20 12:00")
    site.pages["/api/calendar/economic"] = feed([("GERMANYCPI", "German CPI", "2026-12-22T08:00:00", 2), *WEEK])
    result = releases(start="2026-12-21", end="2026-12-25", currency="EUR")
    assert names(result) == ["German CPI"]
    assert (result["items"][0]["country_code"], result["items"][0]["country_attribution"]) == ("DE", "inferred")
    assert "German CPI" not in names(releases(start="2026-12-21", end="2026-12-25", country="US"))


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        ({"country": "Atlantis"}, "Unsupported country filter 'Atlantis'."),
        ({"currency": "XYZ"}, "Unsupported currency filter 'XYZ'."),
        ({"country": "US", "currency": "EUR"}, "country and currency filters refer to different regions."),
    ],
)
def test_unknown_or_contradicting_regions_are_refused(site, filters, message):
    result = releases(**filters)
    assert (result["error_code"], result["error"]) == ("invalid_parameter", message)
    assert site.requests == []


@pytest.mark.parametrize(
    ("ticker", "country"),
    [
        ("USURTOT", "US"), ("CPI YOY", "US"), ("NFP TCH", "US"), (None, "US"), ("UNITEDKINGDOMCPI", "GB"), ("UKRPCJYR", "GB"),
        ("EUR CALENDAR", "EU"),
    ],  # fmt: skip
)
def test_the_country_rule_that_news_uses_as_well(ticker, country):
    assert economic_release_country(ticker) == country


def by_week(rows):
    """The feed as it is: whatever dateTo says, it answers with the calendar week of dateFrom."""

    def page(params):
        first = date.fromisoformat(params["dateFrom"])
        monday = first - timedelta(days=first.weekday())
        return [row for row in rows if monday <= date.fromisoformat(row["date"][:10]) < monday + timedelta(days=7)]

    return page


def daily(first, days):
    """One release at 08:30 on every weekday."""
    start = date.fromisoformat(first)
    found = [start + timedelta(days=number) for number in range(days)]
    return feed([("USD", f"Release {day}", f"{day}T08:30:00", 2) for day in found if day.weekday() < 5])


def test_a_range_across_a_weekend_gets_both_weeks(site, new_york):
    new_york("2026-12-20 12:00")
    site.pages["/api/calendar/economic"] = by_week(daily("2026-12-14", 30))
    result = releases(start="2026-12-24", end="2026-12-29")
    assert names(result) == [f"Release 2026-12-{day}" for day in (24, 25, 28, 29)]
    assert [request.params["dateFrom"] for request in site.requests] == ["2026-12-21", "2026-12-28"]
    assert result["pagination"]["total"] == 4


def test_releases_of_a_weekend_are_looked_for_in_the_weeks_around_it(site, new_york):
    new_york("2026-12-19 12:00")
    speech = feed([("FDTR", "Fed Chair Speech", "2026-12-20T19:00:00", 3)])
    for monday in ("2026-12-14", "2026-12-21"):
        client._pages.clear()
        site.pages["/api/calendar/economic"] = lambda params, week=monday: speech if params["dateFrom"] == week else []
        assert names(releases(start="2026-12-19", end="2026-12-20")) == ["Fed Chair Speech"]


def test_the_search_stops_when_the_page_is_full(site, new_york):
    new_york("2026-12-21 07:00")
    site.pages["/api/calendar/economic"] = by_week(daily("2026-12-14", 200))
    first = releases(start="2026-12-21", end="2027-06-30", limit=4)
    assert names(first)[0] == "Release 2026-12-21" and first["count"] == 4
    assert len(site.requests) == 1
    assert first["pagination"]["total"] is None
    assert first["pagination"]["total_lower_bound"] == 5
    assert first["pagination"]["has_more"] is True

    second = releases(start="2026-12-21", end="2027-06-30", limit=4, page=2)
    assert names(second) == [f"Release {day}" for day in ("2026-12-25", "2026-12-28", "2026-12-29", "2026-12-30")]
    assert len(site.requests) == 2  # the first week was still known


def test_a_range_of_more_than_a_year_is_refused_before_a_request(site):
    result = releases(start="2026-01-01", end="2027-01-03")
    assert result["error_code"] == "invalid_date_range"
    assert "at most one year" in result["error"]
    assert site.requests == []
    site.pages["/api/calendar/economic"] = []
    assert releases(start="2026-01-01", end="2027-01-01")["success"] is True


def test_only_a_past_end_covers_the_week_before_it(site, new_york):
    new_york("2026-12-21 12:00")
    site.pages["/api/calendar/economic"] = by_week(daily("2026-11-01", 90))
    result = releases(end="2026-12-01")
    assert (result["start"], result["end"]) == ("2026-11-24", "2026-12-01")
    assert names(result)[0] == "Release 2026-11-24" and names(result)[-1] == "Release 2026-12-01"
    # A future end still starts today.
    assert releases(end="2026-12-23")["start"] == "2026-12-21"


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2026-12-23T13:30:00Z", "2026-12-23T13:31:00Z", ["GDP Growth Rate QoQ Final", "Initial Jobless Claims", "PPI YoY"]),
        # Christmas has no clock time. It counts for every moment of its New York day, and for no other.
        ("2026-12-25T12:00:00Z", "2026-12-25T13:00:00Z", ["Christmas"]),
        ("2026-12-26T04:59:00Z", "2026-12-26T09:00:00Z", ["Christmas"]),
        ("2026-12-26T05:00:00Z", "2026-12-26T09:00:00Z", []),
    ],
)
def test_moments_select_by_time_of_day(week, start, end, expected):
    result = releases(start=start, end=end)
    assert names(result) == expected
    assert (result["start"], result["start_precision"]) == (start, "timestamp")


@pytest.mark.parametrize("arguments", [{}, {"start": "2026-12-21", "end": "2026-12-25"}])
def test_the_time_zone_of_the_answer_is_that_of_its_times(week, arguments):
    result = releases(**arguments)
    assert result["timezone"] == "UTC"
    assert result["calendar_timezone"] == "America/New_York"
    first = result["items"][0]
    assert (first["scheduled_at"], first["local_time"]) == ("2026-12-21T13:30:00Z", "2026-12-21T08:30:00-05:00")


def test_upcoming_leaves_out_what_is_over_or_has_a_result(site, new_york):
    new_york("2026-12-22 12:00")
    rows = feed([
        ("USD", "Over", "2026-12-22T08:30:00", 2), ("USD", "Early result", "2026-12-23T08:30:00", 2),
        ("USD", "Later", "2026-12-24T08:30:00", 2), ("USD", "Next", "2026-12-22T14:00:00", 2),
        ("HOLIDAYSUNITED STAT", "Today all day", "2026-12-22T00:00:00", 1), ("USD", "No date", "", 1),
    ])  # fmt: skip
    rows[1]["actual"] = 0  # zero is a result
    rows[3]["actual"] = "-"  # and this is none
    site.pages["/api/calendar/economic"] = rows
    result = releases(limit=2)
    assert names(result) == ["Today all day", "Next"]
    assert result["upcoming_only"] is True
    assert names(releases(limit=2, page=2)) == ["Later"]
    assert "Page 9" in releases(page=9)["message"]

    site.pages["/api/calendar/economic"] = rows[1:2]
    client._pages.clear()
    empty = releases()
    assert empty["items"] == []
    assert empty["hint"] == "1 matching release(s) are out already. Pass --upcoming false to see them."


def test_impact_takes_only_the_three_exact_levels(site, new_york):
    new_york("2026-12-20 12:00")
    rows = [{**row, "importance": level} for row, level in zip(feed(WEEK), ["3", 3.0, 3.9, True, 2, 1, None])]
    site.pages["/api/calendar/economic"] = rows
    result = releases(start="2026-12-21", end="2026-12-25", impact="high")
    assert len(result["items"]) == 2 and {row["impact"] for row in result["items"]} == {"high"}
    everything = releases(start="2026-12-21", end="2026-12-25")
    assert [row.get("impact") for row in everything["items"]] == ["high", "high", None, None, "medium", "low", None]
    refused = releases(impact="extreme")
    assert refused["error_code"] == "finviz_invalid_parameter"
    assert "Use low, medium, high" in refused["error"]


def test_a_reversed_range_is_refused(site):
    result = releases(start="2026-08-26", end="2026-08-25")
    assert result["error_code"] == "invalid_date_range"
    assert result["details"] == {"start": "2026-08-26", "end": "2026-08-25"}
    assert result["operation"] == "calendar"
    assert site.requests == []


def test_relative_dates_mean_days_in_new_york(site, new_york):
    new_york("2026-12-22 23:30")
    site.pages["/api/calendar/economic"] = feed(WEEK)
    result = releases(start="yesterday", end="today")
    assert (result["start"], result["end"]) == ("2026-12-21", "2026-12-22")
    assert names(result) == ["Chicago Fed National Activity Index", "CB Consumer Confidence", "API Crude Oil Stock Change"]
    month = releases(start="this month", end="this month")
    assert (month["start"], month["end"]) == ("2026-12-01", "2026-12-31")
    friday = releases(start="last Friday", end="last Friday")
    assert (friday["start"], friday["end"]) == ("2026-12-18", "2026-12-18")
