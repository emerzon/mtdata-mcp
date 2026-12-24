"""The calendars of releases, earnings and dividends, read from the feeds of a stand-in site."""

import pytest

from mtdata.services.finviz import (
    get_dividends_calendar_api,
    get_earnings_calendar_api,
    get_economic_calendar,
)
from tests.services.finviz._site import calendar_feed


def release(number, date, event="Release", **fields):
    return {"calendarId": number, "ticker": "USD", "event": event, "date": date, "importance": 1, **fields}


def test_releases_are_cut_to_the_range_and_sorted_by_time(site):
    site.pages["/api/calendar/economic"] = [
        release(3, "2026-01-05T10:00:00", "ISM Services", importance=2),
        release(1, "2026-01-04T08:30:00", "Before the range"),
        release(2, "2026-01-05T08:30:00", "Nonfarm Payrolls", importance=3),
    ]
    dates = {"date_from": "2026-01-05", "date_to": "2026-01-05"}
    everything = get_economic_calendar(limit=None, **dates)
    assert [row["event"] for row in everything["items"]] == ["Nonfarm Payrolls", "ISM Services"]
    high = get_economic_calendar(limit=None, impact="high", **dates)
    assert [row["event"] for row in high["items"]] == ["Nonfarm Payrolls"]
    both = get_economic_calendar(limit=None, impact="high, medium", **dates)
    assert both["total"] == 2
    assert "error" in get_economic_calendar(impact="extreme")


def test_two_versions_of_one_release_become_one_with_their_differences(site):
    site.pages["/api/calendar/economic"] = [
        release(7, "2026-08-21T13:00:00", "Oil Rig Count", previous="455", isHigherPositive=1),
        release(7, "2026-08-21T13:00:00", "Oil Rig Count", previous="455", isHigherPositive=0),
        release(8, "2026-08-21T13:00:00", "Total Rig Count"),
    ]
    result = get_economic_calendar(limit=None, date_from="2026-08-21", date_to="2026-08-21")
    first, second = result["items"]
    assert (first["calendarId"], first["isHigherPositive"]) == (7, None)
    assert first["providerConflicts"] == {"isHigherPositive": [0, 1]}
    assert second["calendarId"] == 8
    assert result["duplicateVariantsMerged"] == 1
    assert "Merged 1 duplicate" in result["warnings"][0]


@pytest.mark.parametrize(("limit", "page", "loaded", "rows"), [(3, 2, [1], range(3, 6)), (20, 3, [1, 2], range(40, 60)), (50, 3, [3], range(100, 120))])
def test_only_the_feed_pages_that_hold_the_rows_are_loaded(site, limit, page, loaded, rows):
    reports = [{"ticker": f"SYM{i}", "earningsDate": "2026-01-05T08:30:00", "boxoverData": "x"} for i in range(120)]
    site.pages["/api/calendar/earnings"] = calendar_feed(reports)
    result = get_earnings_calendar_api(limit=limit, page=page, date_from="2026-01-05", date_to="2026-01-12")
    assert [row["ticker"] for row in result["items"]] == [f"SYM{i}" for i in rows]
    assert (result["total"], result["dateFrom"], result["dateTo"]) == (120, "2026-01-05", "2026-01-12")
    assert [int(request.params["page"]) for request in site.requests] == loaded
    assert "boxoverData" not in result["items"][0]


def test_a_feed_with_another_page_size_is_not_read_wrongly(site):
    site.pages["/api/calendar/earnings"] = {"items": [], "pageSize": 20, "totalItemsCount": 0}
    result = get_earnings_calendar_api(date_from="2026-01-05", date_to="2026-01-12")
    assert result["error_code"] == "finviz_parse_error"


def test_dividends_from_today_on_when_finviz_ignores_a_past_start(site, new_york):
    new_york("2026-08-19 12:00")
    adm = {"ticker": "ADM", "exdate": "2026-08-19"}
    site.pages["/api/calendar/dividends"] = lambda params: calendar_feed(
        [adm] if params["dateFrom"] >= "2026-08-19" else [], date_field="exdate"
    )(params)
    result = get_dividends_calendar_api(date_from="2026-08-01", date_to="2026-08-31")
    assert [row["ticker"] for row in result["items"]] == ["ADM"]
    assert (result["dateFrom"], result["requested_start"]) == ("2026-08-19", "2026-08-01")
    assert result["partial"] is True and result["range_complete"] is False
