"""The rows of the economic calendar: what is shown of a release, and how its numbers are read."""

import pytest

from mtdata.core.calendar import calendar as calendar_tool
from mtdata.services.finviz import client


@pytest.fixture
def show(site):
    """Shows releases, given as fields that differ from an ordinary one."""

    def run(*rows, **arguments):
        client._pages.clear()
        site.pages["/api/calendar/economic"] = [
            {"calendarId": i, "ticker": "USD", "event": "CPI YoY", "date": "2026-08-26T08:30:00", "importance": 3, **row}
            for i, row in enumerate(rows)
        ]
        return calendar_tool.__wrapped__(kind="economic", start="2026-08-24", end="2026-08-30", **arguments)

    return run


def test_compact_shows_what_a_trader_needs(show):
    result = show(
        {
            "event": "Fed Cook Speech", "ticker": "FDTR", "category": "Interest Rate", "date": "2026-08-28T05:45:00",
            "importance": 2, "isHigherPositive": 0, "hasNoDetail": False, "alert": None, "allDay": False,
        }
    )  # fmt: skip
    assert result["items"] == [
        {
            "calendar_id": 0,
            "country": "United States",
            "country_code": "US",
            "country_attribution": "provider_coverage",
            "event": "Fed Cook Speech",
            "category": "Interest Rate",
            "scheduled_at": "2026-08-28T09:45:00Z",
            "local_time": "2026-08-28T05:45:00-04:00",
            "local_timezone": "America/New_York",
            "event_time_precision": "exact",
            "impact": "medium",
        }
    ]
    full = show({"ticker": "FDTR", "nonEmptinessScore": 0}, detail="full")["items"][0]
    assert (full["symbol"], full["importance"], full["non_emptiness_score"]) == ("FDTR", 3, 0)


def test_numbers_are_read_and_the_texts_kept_in_standard_detail(show):
    result = show(
        {"actual": "3.790%", "previous": "3.780%", "forecast": "3.800%", "category": "CPI YoY"},
        {"event": "Crude Oil Inventories", "previous": "1.374M", "forecast": "1.443M"},
        {"event": "GDP", "actual": "$23.15T"},
        detail="standard",
    )
    cpi, inventories, gdp = result["items"]
    assert (cpi["actual"], cpi["actual_value"], cpi["previous_value"], cpi["forecast_value"]) == ("3.790%", 3.79, 3.78, 3.8)
    assert (cpi["unit"], cpi["scale"], cpi["value_parse_status"]) == ("percent", 1.0, "ok")
    assert (inventories["previous"], inventories["previous_value"], inventories["unit"]) == ("1.374M", 1_374_000, "count")
    assert "currency" not in inventories and "actual_value" not in inventories
    assert (gdp["actual_value"], gdp["unit"], gdp["currency"]) == (23.15e12, "currency", "USD")


def test_compact_leaves_out_what_says_nothing(show):
    (row,) = show({"actual": "3.790%", "category": "CPI YoY"})["items"]
    assert row["actual_value"] == 3.79
    assert not {"category", "actual", "scale", "value_parse_status"} & row.keys()


def test_a_number_that_cannot_be_read_stays_as_text(show):
    result = show({"event": "EIA Natural Gas Stocks Change", "actual": "-101Bcf", "previous": "-55Bcf"})
    (row,) = result["items"]
    assert (row["raw_actual"], row["raw_previous"]) == ("-101Bcf", "-55Bcf")
    assert row["parse_warning"]["code"] == "calendar_value_parse_lossy"
    assert "actual_value" not in row


def test_two_versions_of_a_release_show_both_values(show):
    rows = [{"event": "Oil Rig Count", "importance": 1, "previous": value} for value in ("455", "456")]
    rows = [{**row, "calendarId": 7} for row in rows]
    result = show(*rows, {"actual": "3%"})
    twice = next(row for row in result["items"] if row["event"] == "Oil Rig Count")
    assert twice["provider_conflicts"] == {"previous": ["455", "456"]}
    assert result["warnings"] == ["Finviz lists 1 of these releases twice with different values: see provider_conflicts."]
    # An answer without this release does not speak of it.
    assert "warnings" not in show(*rows, {"actual": "3%"}, impact="high")


@pytest.mark.parametrize(
    ("rows", "label"),
    [
        ([{"previous": "1.799M"}], "parsed_numeric (count)"),
        ([{"previous": "3.790%"}, {"previous": "1.799M"}], "parsed_numeric (per-row unit)"),
        ([{"previous": "55.6"}, {"previous": "7.359M"}], "parsed_numeric (per-row unit; some unknown)"),
    ],
)
def test_the_unit_of_a_column_claims_no_more_than_its_rows(show, rows, label):
    assert show(*rows)["units"]["previous_value"] == label


def test_the_week_that_a_figure_refers_to_is_a_date_and_not_a_moment(show):
    (row,) = show({"reference": "08/14", "referenceDate": "2026-08-13"}, detail="standard")["items"]
    assert (row["reference"], row["reference_date"]) == ("08/14", "2026-08-14")


@pytest.mark.parametrize(
    ("cell", "scheduled_at", "local_time"),
    [
        # An evening in New York is the next day in UTC, but still an exact time.
        ("2026-08-26 20:00", "2026-08-27T00:00:00Z", "2026-08-26T20:00:00-04:00"),
        ("2026-08-26T01:30:00Z", "2026-08-26T01:30:00Z", "2026-08-25T21:30:00-04:00"),
        ("2026-08-26T00:00:00", "2026-08-26", None),
    ],
)
def test_times_are_new_york_clock_times(show, cell, scheduled_at, local_time):
    (row,) = show({"date": cell})["items"]
    assert (row["scheduled_at"], row.get("local_time")) == (scheduled_at, local_time)
    assert row["event_time_precision"] == ("exact" if local_time else "date_only")
