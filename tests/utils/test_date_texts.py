"""Which days or which moment does a text such as Dec 4, last week or 2 days ago stand for?"""

from datetime import datetime, timedelta, timezone

import pytest

from mtdata.utils.utils import (
    _calendar_period_bounds,
    _parse_end_datetime,
    _parse_start_datetime,
    names_a_period,
    validate_historical_range,
)

NOW = datetime(2026, 12, 22, 15, 30, 20, 123456, tzinfo=timezone.utc)  # a Tuesday


@pytest.mark.parametrize(("text", "first", "last"), [
    ("2026-12-04", "2026-12-04", "2026-12-04"),
    ("Dec 4", "2026-12-04", "2026-12-04"),
    ("4 december 2026", "2026-12-04", "2026-12-04"),
    ("12/04/2026", "2026-12-04", "2026-12-04"),
    ("2026/12/04", "2026-12-04", "2026-12-04"),
    ("2026.12.04", "2026-12-04", "2026-12-04"),  # as MetaTrader writes it
    ("04.12.2026", "2026-12-04", "2026-12-04"),  # as most of Europe writes it
    ("4.12.26", "2026-12-04", "2026-12-04"),
    ("friday", "2026-12-18", "2026-12-18"),
    ("last friday", "2026-12-18", "2026-12-18"),
    ("Last  Tuesday", "2026-12-15", "2026-12-15"),
    ("next tuesday", "2026-12-29", "2026-12-29"),
    ("yesterday", "2026-12-21", "2026-12-21"),
    ("Today", "2026-12-22", "2026-12-22"),
    ("tomorrow", "2026-12-23", "2026-12-23"),
    ("last week", "2026-12-14", "2026-12-20"),
    ("this week", "2026-12-21", "2026-12-27"),
    ("next week", "2026-12-28", "2027-01-03"),
    ("November 2026", "2026-11-01", "2026-11-30"),
    ("dezembro 2025", "2025-12-01", "2025-12-31"),
    ("2024-02", "2024-02-01", "2024-02-29"),
    ("last month", "2026-11-01", "2026-11-30"),
    ("next month", "2027-01-01", "2027-01-31"),
    ("Q3 2026", "2026-07-01", "2026-09-30"),
    ("2025-Q4", "2025-10-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-12-31"),
    ("last year", "2025-01-01", "2025-12-31"),
    ("9999-12-31", "9999-12-31", "9999-12-31"),
])
def test_a_text_that_names_days_stands_for_all_of_them(text, first, last):
    """Dec 4 as the end used to mean its first moment, so the day that the user named was missing."""
    begin, end, _kind = _calendar_period_bounds(text, now=NOW)
    assert (begin, end) == (datetime.fromisoformat(first), datetime.fromisoformat(f"{last}T23:59:59.999999"))
    assert (_parse_start_datetime(text, now=NOW), _parse_end_datetime(text, now=NOW)) == (begin, end)


@pytest.mark.parametrize(("text", "moment"), [
    ("now", "2026-12-22T15:30:20.123456"),
    ("2 hours ago", "2026-12-22T13:30:20.123456"),
    ("2 days ago", "2026-12-20T15:30:20.123456"),
    ("1 week ago", "2026-12-15T15:30:20.123456"),
    ("3 months ago", "2026-09-22T15:30:20.123456"),
    ("3 months ago 10:00", "2026-09-22T10:00"),
    ("1 year ago", "2025-12-22T15:30:20.123456"),
    ("10:00", "2026-12-22T10:00"),
    ("midnight", "2026-12-22T00:00"),
    ("yesterday 14:00", "2026-12-21T14:00"),
    ("Dec 4 00:00", "2026-12-04T00:00"),
    ("2026-12-04 00:00", "2026-12-04T00:00"),
    ("2026.12.04 10:00", "2026-12-04T10:00"),
    ("2026-12-04T10:00+02:00", "2026-12-04T08:00"),
    ("2026-08-03 09:30 America/New_York", "2026-08-03T13:30"),
    ("04.12.2026 09:30 America/New_York", "2026-12-04T14:30"),  # Without the zone, it was the same day.
    ("yesterday 09:30 America/New_York", "2026-12-21T14:30"),
    ("2 hours ago America/New_York", "2026-12-22T13:30:20.123456"),
])
def test_a_time_of_day_or_a_distance_is_one_moment(text, moment):
    assert _parse_start_datetime(text, now=NOW) == _parse_end_datetime(text, now=NOW) == datetime.fromisoformat(moment)
    assert not names_a_period(text)


@pytest.mark.parametrize("text", [
    None, "", "  ", "2026-13-01", "2026-02-30", "2026-13-01 09:30 America/New_York", "definitely-not-a-date",
])
def test_other_texts_are_no_date(text):
    assert _parse_end_datetime(text) is None


def test_the_days_are_those_of_the_calendar():
    """At 22:30 UTC, the broker's Wednesday has begun."""
    late = datetime(2026, 12, 22, 22, 30, tzinfo=timezone.utc)
    broker = timezone(timedelta(hours=2))
    for text, utc_day, broker_day in (("today", 22, 23), ("wednesday", 16, 23), ("yesterday", 21, 22), ("Dec 4", 4, 4)):
        assert _calendar_period_bounds(text, now=late)[0].day == utc_day
        assert _calendar_period_bounds(text, now=late, calendar_timezone=broker)[0].day == broker_day


@pytest.mark.parametrize("end", ["this month", "2026-12-31", "2026-12-22T16:00Z", "9999-12-31"])
def test_only_readers_that_stop_at_now_accept_a_period_that_is_not_over(end):
    assert validate_historical_range("2026-12-01", end, now=NOW)["error_code"] == "future_date_range"
    assert validate_historical_range("2026-12-01", end, now=NOW, until_now=True) is None
    assert validate_historical_range("2027-01-01", "2027-02-01", now=NOW, until_now=True)["error_code"] == "future_date_range"
