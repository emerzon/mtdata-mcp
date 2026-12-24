"""The calendars of earnings and dividends for a range of days, asked through the public tool."""

import json

import pytest

from mtdata.core.calendar import calendar as calendar_tool
from mtdata.services.finviz import client
from tests.services.finviz._site import calendar_feed


def calendar(kind, **arguments):
    return calendar_tool.__wrapped__(kind=kind, **arguments)


def reports(count, day="2026-01-05"):
    return [{"symbol": f"S{i:04d}", "earningsdate": f"{day}T08:30:00"} for i in range(count)]


def dividends(count, day="2026-01-05"):
    return [{"symbol": f"S{i:04d}", "exdate": day, "ordinary": 1.5} for i in range(count)]


FEEDS = {"earnings": (reports, "earningsdate"), "dividends": (dividends, "exdate")}
RANGE = {"start": "2026-01-05", "end": "2026-01-12"}


@pytest.fixture(params=FEEDS)
def feed(request, site):
    """Serves a number of rows of one kind; returns the kind."""

    def serve(count, **options):
        rows, field = FEEDS[request.param]
        site.pages[f"/api/calendar/{request.param}"] = calendar_feed(rows(count), date_field=field, **options)
        return request.param

    return serve


def test_following_the_pages_finds_every_row_also_above_the_largest_page(feed):
    kind = feed(1_200)
    found, page = [], 1
    while True:
        result = calendar(kind, **RANGE, limit=1_000, page=page)
        assert "limit was capped from 1000 to 500 by the Finviz provider adapter." in result["warnings"]
        assert (result["pagination"]["offset"], result["pagination"]["limit"]) == ((page - 1) * 500, 500)
        found += [row["symbol"] for row in result["items"]]
        if not result["pagination"]["has_more"]:
            break
        page += 1
    assert found == [f"S{i:04d}" for i in range(1_200)]


def test_a_feed_that_ends_too_early_is_reported(feed):
    kind = feed(1_200, stops_after=100)
    assert "partial" not in calendar(kind, **RANGE, limit=100)
    result = calendar(kind, **RANGE, limit=100, page=3)
    assert result["items"] == []
    assert result["partial"] is True
    assert result["pagination"]["total"] == 1_200
    assert result["warnings"] == ["Finviz reports 1200 rows but did not send 100 of those on this page."]
    assert "message" not in result


def test_an_empty_range_and_a_page_behind_the_end_are_told_apart(feed):
    kind = feed(0)
    assert calendar(kind, **RANGE)["message"] == f"Finviz lists no {kind} for these days."
    client._pages.clear()
    kind = feed(3)
    assert calendar(kind, **RANGE, page=2)["message"] == "Page 2 is beyond the 3 rows of this range."


def test_a_time_of_day_is_ignored_with_a_warning_because_finviz_gives_only_days(feed):
    kind = feed(12)
    result = calendar(kind, start="2026-01-05T00:00:00Z", end="2026-01-12T23:59:59Z")
    # Midnight UTC is still the day before in New York.
    assert (result["start"], result["end"], result["start_precision"]) == ("2026-01-04", "2026-01-12", "date")
    assert result["count"] == 12 and result["pagination"]["total"] == 12
    (warning,) = result["warnings"]
    assert "time of day in start and end was ignored" in warning and f"only the day of {kind}" in warning


def test_only_a_past_end_covers_the_week_before_it(feed, new_york):
    new_york("2026-01-20 12:00")
    kind = feed(3)
    result = calendar(kind, end="2026-01-08")
    assert (result["start"], result["end"], result["count"]) == ("2026-01-01", "2026-01-08", 3)


def test_the_default_range_is_the_next_thirty_days(feed, new_york):
    new_york("2026-01-03 23:00")
    result = calendar(feed(1))
    assert (result["start"], result["end"]) == ("2026-01-03", "2026-02-02")


def earnings_row(site, detail="compact", **fields):
    row = {"symbol": "ABBV", "earningsdate": "2026-04-29T08:30:00", **fields}
    site.pages["/api/calendar/earnings"] = calendar_feed([row], date_field="earningsdate")
    result = calendar("earnings", start="2026-04-28", end="2026-04-30", detail=detail)
    return result, result["items"][0]


def test_earnings_have_estimates_results_and_surprises_in_base_units(site):
    result, row = earnings_row(
        site, isearningdateestimate=False, marketcap=357812, epsestimate=2.59, epsactual=2.65, epssurprise=2.23,
        salesestimate=12900, salesactual=13100, salessurprise="-1.50%", oneDayPriceReaction=0,
    )  # fmt: skip
    assert row == {
        "earnings_date": "2026-04-29",
        "symbol": "ABBV",
        "scheduled_at": "2026-04-29",
        "local_timezone": "America/New_York",
        "earnings_timing": "before_market",
        "event_time_precision": "session_bucket",
        "is_earning_date_estimate": False,
        "eps_estimate": 2.59,
        "eps_actual": 2.65,
        "eps_surprise": 2.23,
        "eps_basis": "provider_unspecified",
        "sales_estimate": 12_900_000_000.0,
        "sales_actual": 13_100_000_000.0,
        "sales_surprise": -1.5,
        "one_day_price_reaction": 0.0,
    }
    assert result["currency_status"] == "unavailable"
    assert result["amount_source_scale"] == "provider_millions_normalized_to_base_units"
    assert result["units"]["sales_estimate"] == "unspecified_listing_currency_base_units"
    assert result["units"]["sales_surprise"] == "percent (1.0 = 1%)"


@pytest.mark.parametrize(
    ("cell", "day", "timing", "precision"),
    [
        ("2026-04-29T08:30:00", "2026-04-29", "before_market", "session_bucket"),
        ("2026-04-29T16:30:00", "2026-04-29", "after_market", "session_bucket"),
        ("2026-04-29T10:15:00", "2026-04-29T14:15:00Z", None, "exact"),
    ],
)
def test_the_two_session_marks_are_no_report_times(site, cell, day, timing, precision):
    _result, row = earnings_row(site, earningsdate=cell)
    assert (row["earnings_date"], row.get("earnings_timing"), row["event_time_precision"]) == (day, timing, precision)


def test_two_surprises_with_different_signs_are_pointed_out(site):
    result, row = earnings_row(site, epsestimate=1.0, epsactual=1.2, epssurprise=20.0, epsreportedsurprise=-5.0)
    assert row["eps_surprise_direction_conflict"] is True
    assert row["eps_reported_basis"] == "provider_unspecified"
    assert "conflicting EPS" in result["warnings"][0]
    client._pages.clear()
    result, row = earnings_row(site, epsestimate=-0.1218, epsactual=-0.0575, epssurprise=52.79, epsreportedsurprise=0.0)
    assert row["eps_surprise_direction_conflict"] is True and "eps_reported_surprise" not in row


def test_numbers_that_are_none_do_not_spoil_the_answer(site):
    result, row = earnings_row(
        site, detail="full", epssurprise=float("nan"), epsreportedsurprise=-1.0, epsactual=float("inf"), epsestimate=True,
        salesactual=1e308,
    )  # fmt: skip
    json.dumps(result, allow_nan=False)
    assert row["sales_actual"] is None
    assert "eps_surprise_direction_conflict" not in row


def test_amounts_and_directions_are_exact(site):
    _result, row = earnings_row(site, salesestimate=2.01, salesactual="1,234.5", epssurprise=1e-8, epsreportedsurprise=-1e-8)
    assert (row["sales_estimate"], row["sales_actual"]) == (2_010_000, 1_234_500_000)
    assert row["eps_surprise_direction_conflict"] is True


def test_dividends_have_their_day_amounts_and_yield(site):
    row = {"symbol": "ADP", "company": "Automatic Data", "ordinary": 1.7, "special": 0.1, "yield": 2.878, "exdate": "2026-06-12"}
    site.pages["/api/calendar/dividends"] = calendar_feed([row], date_field="exdate")
    result = calendar("dividends", start="2026-06-10", end="2026-06-20")
    assert result["items"] == [
        {"symbol": "ADP", "exdate": "2026-06-12", "ordinary_amount": 1.7, "special_amount": 0.1, "yield_pct": 2.878}
    ]
    assert result["currency_status"] == "unavailable"
    assert result["units"]["yield_pct"] == "percent (1.0 = 1%)"
    assert result["timezone"] == "America/New_York"


def test_a_past_start_that_finviz_ignores_makes_the_dividends_partial(site, new_york):
    new_york("2026-08-19 12:00")
    site.pages["/api/calendar/dividends"] = lambda params: calendar_feed(
        dividends(1, "2026-08-19") if params["dateFrom"] >= "2026-08-19" else [], date_field="exdate"
    )(params)
    result = calendar("dividends", start="2026-08-01", end="2026-08-31")
    assert result["count"] == 1
    assert (result["requested_start"], result["start"]) == ("2026-08-01", "2026-08-19")
    assert result["partial"] is True and result["range_complete"] is False
