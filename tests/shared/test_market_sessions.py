"""Trading hours, holidays and half days of the stock exchanges, on real dates."""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from mtdata.shared.market_sessions import (
    MARKET_SESSIONS,
    exchange_state,
    holiday_name,
    last_session,
    next_session,
    session_on,
)
from mtdata.utils.sessions import EQUITY_SESSION_DEFINITION


def _closes(calendar: str, day: str):
    session = session_on(calendar, date.fromisoformat(day))
    return session and (f"{session.closes:%H:%M}", session.closes_early)


@pytest.mark.parametrize(("calendar", "day", "closes"), [
    # No half days, although a holiday with "Independence Day" in its name follows.
    ("XNYS", "2026-06-18", ("16:00", False)),
    ("XNYS", "2026-07-02", ("16:00", False)),
    ("XNYS", "2027-12-23", ("16:00", False)),
    ("XNYS", "2025-07-03", ("13:00", True)),
    ("XNYS", "2026-11-27", ("13:00", True)),
    ("XNYS", "2026-12-24", ("13:00", True)),
    ("XLON", "2026-12-24", ("12:30", True)),
    ("XLON", "2028-12-22", ("12:30", True)),
    ("XPAR", "2026-12-24", ("14:05", True)),
    ("XPAR", "2026-07-14", ("17:30", False)),
    ("XETR", "2026-12-24", None),
    ("XETR", "2026-12-30", ("14:00", True)),
    ("XHKG", "2026-12-24", ("12:00", True)),
    ("XASX", "2026-12-24", ("14:10", True)),
    ("XASX", "2026-12-31", ("14:10", True)),
    ("XTKS", "2024-11-01", ("15:00", False)),
    ("XTKS", "2026-12-24", ("15:30", False)),
])
def test_closing_times(calendar, day, closes):
    assert _closes(calendar, day) == closes


@pytest.mark.parametrize(("calendar", "day", "name"), [
    ("XNYS", "2026-07-03", "Independence Day (observed)"),
    ("XNYS", "2025-01-09", "Day of Mourning"),
    ("XNYS", "2026-10-12", None),  # Columbus Day is no holiday of the exchange
    ("XLON", "2026-08-31", "Summer Bank Holiday"),
    ("XTKS", "2020-10-01", "Exchange holiday"),  # The computers had failed, so there is no name.
    ("XPAR", "2025-12-25", "Christmas"),
    ("XASX", "2026-06-08", "Birthday"),
    ("XASX", "2026-12-28", "Boxing Day"),
    ("XTKS", "2026-09-22", "National Holiday"),
    ("XHKG", "2026-02-19", "Chinese New Year"),
    ("XNYS", "2026-12-26", None),  # a Saturday
])
def test_holidays_have_english_names(calendar, day, name):
    found = holiday_name(calendar, date.fromisoformat(day))
    assert found is None if name is None else name in found


@pytest.mark.parametrize(("calendar", "year"), [("XTKS", 1995), ("XSHG", 1995), ("XSHG", 2035)])
def test_years_that_the_package_does_not_know_have_the_usual_hours(calendar, year):
    days = [date(year, 6, day) for day in range(1, 8)]
    assert [session_on(calendar, day) is not None for day in days] == [day.weekday() < 5 for day in days]


def test_shanghai_is_estimated_after_the_last_announced_year():
    """The calendar package knows its holidays until 2026 only."""
    monday = session_on("XSHG", date(2027, 1, 4))
    assert (f"{monday.opens:%H:%M}", f"{monday.closes:%H:%M}") == ("09:30", "15:00")
    assert [f"{at:%H:%M}" for at in monday.lunch] == ["11:30", "13:00"]
    assert session_on("XSHG", date(2027, 1, 1)) is None
    assert "Chinese New Year" in holiday_name("XSHG", date(2027, 2, 8))


def test_the_next_session_skips_weekends_and_holidays():
    sydney = datetime(2026, 12, 24, 15, 0, tzinfo=ZoneInfo("Australia/Sydney"))
    assert next_session("XASX", sydney).opens.isoformat() == "2026-12-29T10:00:00+11:00"

    london = datetime(2026, 8, 30, 10, 0, tzinfo=ZoneInfo("Europe/London"))
    assert next_session("XLON", london).opens.isoformat() == "2026-09-01T08:00:00+01:00"
    assert last_session("XLON", london).closes.isoformat() == "2026-08-28T16:30:00+01:00"

    before_open = datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc)
    assert next_session("XNYS", before_open).opens.isoformat() == "2026-12-23T09:30:00-05:00"


@pytest.mark.parametrize(("venue", "local", "state"), [
    ("NYSE", "2026-12-24 03:59", ("closed", "overnight")),
    ("NYSE", "2026-12-24 04:00", ("pre_market", None)),
    ("NYSE", "2026-12-24 12:59", ("open", None)),
    ("NYSE", "2026-12-24 13:00", ("after_hours", None)),
    ("NYSE", "2026-12-24 17:00", ("closed", "overnight")),
    ("NYSE", "2026-12-25 12:00", ("closed", "holiday")),
    ("NYSE", "2026-12-26 12:00", ("closed", "weekend")),
    ("ASX", "2026-12-23 06:59", ("closed", "overnight")),
    ("ASX", "2026-12-23 07:00", ("pre_market", None)),
    ("ASX", "2026-12-23 16:00", ("closed", "post_close")),
    ("HKEX", "2026-12-23 12:30", ("lunch_break", None)),
    ("HKEX", "2026-12-24 12:15", ("closed", "post_close")),
    ("XETRA", "2026-12-23 08:59", ("closed", "before_open")),
    ("TSE", "2026-08-31 01:00", ("closed", "before_open")),  # a Monday, but still Sunday in London
])
def test_the_state_of_an_exchange(venue, local, state):
    moment = datetime.fromisoformat(local).replace(tzinfo=ZoneInfo(MARKET_SESSIONS[venue]["timezone"]))
    assert exchange_state(venue, moment) == state


def test_the_sessions_of_the_analytics_have_the_hours_of_the_exchanges():
    hours = EQUITY_SESSION_DEFINITION["market_local_hours"]
    for city, calendar in (("tokyo", "XTKS"), ("london", "XLON"), ("new_york", "XNYS")):
        session = session_on(calendar, date(2026, 12, 22))
        assert hours[f"{city}_open"] == f"{session.opens:%H:%M}"
        assert hours.get(f"{city}_close", f"{session.closes:%H:%M}") == f"{session.closes:%H:%M}"
