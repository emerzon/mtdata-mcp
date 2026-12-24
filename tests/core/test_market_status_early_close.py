"""market_status on half days and holidays of the exchanges, on real dates."""
from __future__ import annotations

from datetime import datetime, timezone
from inspect import unwrap
from zoneinfo import ZoneInfo

import pytest

import mtdata.core.market_status as ms_mod
from mtdata.shared.market_sessions import MARKET_SESSIONS
from tests._terminal import Terminal


def _status(venue: str, local: str):
    moment = datetime.fromisoformat(local).replace(tzinfo=ZoneInfo(MARKET_SESSIONS[venue]["timezone"]))
    return ms_mod._check_market_status(venue, moment)


@pytest.mark.parametrize("venue", ["NYSE", "NASDAQ"])
def test_half_day_in_new_york(venue):
    open_ = _status(venue, "2026-12-24 12:00")
    assert (open_["status"], open_["minutes_until_close"]) == ("open", 60)
    assert (open_["early_close"], open_["early_close_time"]) == (True, "13:00")

    late = _status(venue, "2026-12-24 14:00")
    assert late["status"] == "after_hours"
    assert late["next_after_hours_close"] == "2026-12-24T17:00:00-05:00"
    assert late["minutes_until_after_hours_close"] == 180

    closed = _status(venue, "2026-12-24 18:00")
    assert (closed["status"], closed["next_open"]) == ("closed", "2026-12-28T09:30:00-05:00")


def test_an_ordinary_day_before_a_holiday_is_no_half_day():
    result = _status("NYSE", "2026-06-18 14:30")
    assert (result["status"], result["minutes_until_close"]) == ("open", 90)
    assert "early_close" not in result


def test_holidays_name_the_reason_and_the_next_opening():
    result = _status("NYSE", "2026-07-03 12:00")
    assert (result["status"], result["reason"]) == ("closed", "holiday")
    assert result["holiday"] == "Independence Day (observed)"
    assert result["next_open"] == "2026-07-06T09:30:00-04:00"
    assert "early_close" not in result


@pytest.mark.parametrize(("local", "next_open"), [
    ("2026-12-24 13:00", "2026-12-29"), ("2028-12-22 13:00", "2028-12-27"), ("2026-12-31 13:00", "2027-01-04"),
])
def test_half_day_in_london(local, next_open):
    result = _status("LSE", local)
    assert (result["status"], result["reason"]) == ("closed", "post_close")
    assert result["early_close_time"] == "12:30"
    assert result["next_open"].startswith(next_open)


def test_a_half_day_in_hong_kong_has_no_lunch_break():
    assert _status("HKEX", "2026-12-23 12:15")["status"] == "lunch_break"
    assert _status("HKEX", "2026-12-24 12:15")["reason"] == "post_close"


def test_the_list_of_holidays_has_one_row_per_date():
    rows = ms_mod._get_upcoming_holidays(
        list(MARKET_SESSIONS), now_utc=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
    )

    assert [row["date"] for row in rows] == [
        "2026-12-24", "2026-12-25", "2026-12-28", "2026-12-30", "2026-12-31", "2027-01-01",
    ]
    assert rows[0] == {
        "date": "2026-12-24",
        "closed": {"XETRA": "Christmas Eve"},
        "early_close": {
            "ASX": "14:10", "EURONEXT": "14:05", "HKEX": "12:00", "LSE": "12:30", "NASDAQ": "13:00", "NYSE": "13:00",
        },
    }
    assert set(rows[2]["closed"]) == {"ASX", "LSE"}
    assert all(name.isascii() for row in rows for name in row.get("closed", {}).values())


def test_upcoming_holidays_use_each_venue_local_date():
    """In Tokyo it is already 1 January."""
    now = datetime(2025, 12, 31, 15, 30, tzinfo=timezone.utc)
    assert [ms_mod._get_upcoming_holidays([venue], days_ahead=0, now_utc=now) for venue in ("TSE", "NYSE")] == [
        [{"date": "2026-01-01", "closed": {"TSE": "Bank Holiday; New Year's Day"}}], [],
    ]


def test_a_stock_is_tradable_on_an_afternoon_that_was_taken_for_a_half_day(monkeypatch):
    terminal = Terminal("2026-06-18 18:30").add("TSLA.NAS", path="Stocks\\US", last_quote="2026-06-18 18:29:40")
    terminal.add("EURUSD").install(monkeypatch, server_tz="America/New_York+7")

    result = unwrap(ms_mod.market_status)(symbol="TSLA.NAS", detail="full")

    assert result["can_open_new_positions"] is True
    assert result["status"] == "probably_open"
