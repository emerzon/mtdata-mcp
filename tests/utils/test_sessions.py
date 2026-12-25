"""Which session a moment belongs to. The hours of Tokyo, London and New York follow their own clocks."""

from datetime import datetime, timezone

import pytest

from mtdata.utils.sessions import market_session_label


def _label(moment: str, calendar: str = "equity") -> str:
    return market_session_label(
        datetime.fromisoformat(moment).replace(tzinfo=timezone.utc), session_calendar=calendar,
    )


@pytest.mark.parametrize(("moment", "session"), [
    ("2026-01-15 07:30", "asia"), ("2026-07-15 07:30", "london"),
    ("2026-01-15 15:30", "london_ny_overlap"), ("2026-07-15 15:30", "ny"),
])
def test_sessions_follow_daylight_saving_time(moment, session):
    assert _label(moment) == session


def test_new_york_opens_at_eight_for_forex_and_at_half_past_nine_for_stocks():
    moment = "2024-01-15 13:30"
    assert [_label(moment, name) for name in ("fx", "continuous_24_7")] == ["london_ny_overlap"] * 2
    assert _label(moment, "equity") == "london"


def test_a_market_that_never_closes_has_quiet_hours_instead_of_a_closed_session():
    assert _label("2024-01-15 22:30", "fx") == "off_session"
    assert _label("2024-01-15 22:30", "continuous_24_7") == "off_hours"
