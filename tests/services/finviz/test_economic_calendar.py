"""The calendar of economic releases on a stand-in site, asked through the public tool."""

import pytest

from mtdata.core.calendar import calendar as calendar_tool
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


@pytest.mark.parametrize("filters", [{}, {"currency": "USD"}, {"country": "US"}, {"country": "United States"}, {"country": "USA", "currency": "usd"}])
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
    [("USURTOT", "US"), ("CPI YOY", "US"), ("NFP TCH", "US"), ("UNITEDKINGDOMCPI", "GB"), ("EUR CALENDAR", "EU"), (None, "US")],
)
def test_the_country_rule_that_news_uses_as_well(ticker, country):
    assert economic_release_country(ticker) == country
