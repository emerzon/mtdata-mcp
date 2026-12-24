"""Dates of Finviz: ranges, New York's day, and the filter of calendar rows."""

import datetime
from unittest.mock import patch

import pytest

from mtdata.services.finviz import api as svc
from mtdata.services.finviz import dates as finviz_dates


class TestResolveDateRange:
    def test_defaults_use_new_york_calendar_date(self):
        with patch(
            "mtdata.services.finviz.dates._finviz_market_date",
            return_value=datetime.date(2026, 1, 1),
        ):
            d_from, d_to = finviz_dates.resolve_date_range(
                date_from=None,
                date_to=None,
                default_days=7,
            )
        assert d_from == "2026-01-01"
        assert d_to == "2026-01-08"

    def test_explicit_range(self):
        d_from, d_to = finviz_dates.resolve_date_range(date_from="2024-06-01", date_to="2024-06-15", default_days=7)
        assert d_from == "2024-06-01"
        assert d_to == "2024-06-15"

    def test_end_only_defaults_start_to_new_york_today(self):
        with patch(
            "mtdata.services.finviz.dates._finviz_market_date",
            return_value=datetime.date(2024, 6, 1),
        ):
            result = finviz_dates.resolve_date_range(
                date_from=None,
                date_to="2024-06-15",
                default_days=7,
            )

        assert result == ("2024-06-01", "2024-06-15")

    def test_bad_from_raises(self):
        with pytest.raises(ValueError, match="Invalid start"):
            finviz_dates.resolve_date_range(date_from="not-a-date", date_to=None, default_days=7)

    def test_bad_to_raises(self):
        with pytest.raises(ValueError, match="Invalid end"):
            finviz_dates.resolve_date_range(date_from="2024-06-01", date_to="bad", default_days=7)

    def test_malformed_iso_suffix_raises(self):
        with pytest.raises(ValueError, match="Invalid start"):
            finviz_dates.resolve_date_range(
                date_from="2024-06-01T12:34:56junk",
                date_to=None,
                default_days=7,
            )

    def test_to_before_from_raises(self):
        with pytest.raises(ValueError, match="end must be on or after start"):
            finviz_dates.resolve_date_range(date_from="2024-06-15", date_to="2024-06-01", default_days=7)


class TestDatesModuleIsoParsing:
    def test_market_date_uses_new_york_before_utc_midnight(self):
        now_utc = datetime.datetime(
            2026,
            1,
            2,
            2,
            0,
            tzinfo=datetime.timezone.utc,
        )

        assert finviz_dates._finviz_market_date(now_utc) == datetime.date(2026, 1, 1)

    def test_normalize_finviz_date_string_accepts_iso_datetime(self):
        assert finviz_dates.normalize_finviz_date_string("2024-06-09T12:34:56Z") == "2024-06-09"


class TestTimesOfFinviz:
    @pytest.mark.parametrize(
        ("text", "utc"),
        [
            ("2026-08-11 20:07:00", "2026-08-12T00:07"),
            ("2026-01-11 20:07:00", "2026-01-12T01:07"),
            # Midnight in UTC is an ordinary evening in New York.
            ("2026-01-15 19:00", "2026-01-16T00:00"),
            ("2026-07-15 20:00", "2026-07-16T00:00"),
            ("2026-01-15T19:00:00-05:00", "2026-01-16T00:00"),
        ],
    )
    def test_times_without_a_zone_are_those_of_new_york(self, text, utc):
        assert finviz_dates.parse_finviz_datetime(text).isoformat(timespec="minutes") == f"{utc}+00:00"
        assert finviz_dates.parse_finviz_date_only_token(text) is None

    @pytest.mark.parametrize("time", ["", "T00:00:00", "T00:00:00Z", "T00:00:00+00:00"])
    def test_midnight_means_a_day_without_a_time(self, time):
        assert finviz_dates.parse_finviz_date_only_token(f"2026-01-15{time}") == datetime.date(2026, 1, 15)

    @pytest.mark.parametrize("year", [2026, 2028])
    def test_a_leap_day_without_a_year_is_the_last_one(self, year):
        now = datetime.datetime(year, 1, 31, tzinfo=datetime.timezone.utc)
        assert finviz_dates.parse_finviz_publication_date("Feb-29", now=now) == datetime.date(2024, 2, 29)


@pytest.mark.parametrize(
    ("reference", "released", "date"),
    [
        ("12/19", (2026, 12, 24), "2026-12-19"),
        ("12/26", (2027, 1, 5), "2026-12-26"),
        ("01/02", (2026, 12, 30), "2027-01-02"),
        ("02/29", (2028, 3, 4), "2028-02-29"),
        ("13/40", (2026, 12, 24), None),
        ("Nov", (2026, 12, 24), None),
        (None, (2026, 12, 24), None),
    ],
)
def test_the_period_of_a_release_gets_the_nearest_year(reference, released, date):
    assert finviz_dates.release_reference_date(reference, datetime.date(*released)) == date


class TestFilterCalendarEventsByDate:
    def test_filters_by_date_range(self):
        events = [
            {"date": "2024-06-01T10:00:00Z", "event": "A"},
            {"date": "2024-06-10T08:00:00", "event": "B"},
            {"date": "2024-07-01T09:00:00", "event": "C"},
        ]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-15")
        assert len(filtered) == 2

    def test_handles_date_only(self):
        events = [{"date": "2024-06-05", "event": "X"}]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-10")
        assert len(filtered) == 1

    def test_handles_datetime_object(self):
        events = [{"date": datetime.datetime(2024, 6, 5, 12, 0)}]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-10")
        assert len(filtered) == 1

    def test_handles_date_object(self):
        events = [{"date": datetime.date(2024, 6, 5)}]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-10")
        assert len(filtered) == 1

    def test_skips_non_string_non_date(self):
        events = [{"date": 12345}]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-10")
        assert len(filtered) == 0

    def test_skips_missing_datetime(self):
        events = [{"event": "no-date"}]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-10")
        assert len(filtered) == 0

    def test_skips_bad_string(self):
        events = [{"date": "not-a-date"}]
        filtered = svc._filter_calendar_events_by_date(events, date_from="2024-06-01", date_to="2024-06-10")
        assert len(filtered) == 0
