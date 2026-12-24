from datetime import datetime, timezone

import pytest

from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.data.use_cases import run_wait_event
from mtdata.core.mt5_gateway import create_mt5_gateway
from mtdata.core.trading import time
from mtdata.core.trading.time import (
    _next_candle_close_utc,
    _next_candle_wait_payload,
    _sleep_until_next_candle,
)
from tests._terminal import Terminal


@pytest.fixture()
def utc_server_clock(monkeypatch):
    monkeypatch.setattr(time.mt5_config, "get_server_tz", lambda: None)
    monkeypatch.setattr(time.mt5_config, "get_time_offset_seconds", lambda: 0)
    monkeypatch.setattr(time.mt5_config, "server_tz_name", None)
    monkeypatch.setattr(time.mt5_config, "time_offset_minutes", 0)


def test_next_candle_close_skips_weekend_closure(utc_server_clock) -> None:
    friday_night = datetime(2026, 8, 21, 21, 38, tzinfo=timezone.utc)

    result = _next_candle_wait_payload(
        "H1",
        now_utc=friday_night,
        symbol="EURUSD",
    )

    assert result["next_candle_close_utc"] == "2026-08-23T22:00:00Z"


@pytest.mark.parametrize(("now", "last_quote", "closes", "reason"), [
    ("2026-12-19 12:05", None, "2026-12-19T13:00:00Z", None),  # Saturday, and quotes arrive
    ("2026-12-19 12:05", "2026-12-19 12:04:30", "2026-12-19T13:00:00Z", None),
    ("2026-12-19 12:05", "2026-12-18 21:59:59", "2026-12-20T23:00:00Z", "weekend"),
    ("2026-12-18 22:00:05", "2026-12-18 21:59:59", "2026-12-20T23:00:00Z", "weekend"),  # the last quote before the close
])
def test_a_quote_from_inside_a_closure_shows_that_the_market_is_open(monkeypatch, now, last_quote, closes, reason):
    Terminal(now).add("TONUSD", path="Other", last_quote=last_quote).install(monkeypatch, server_tz="America/New_York+7")

    payload = _next_candle_wait_payload("H1", symbol="TONUSD")

    assert payload["next_candle_close_utc"] == closes
    assert payload.get("market_status_reason") == reason


@pytest.mark.parametrize("quoted", [True, False])
def test_a_wait_that_ends_without_an_event_blames_a_closed_market_only_if_nothing_is_quoted(monkeypatch, quoted):
    terminal = Terminal("2026-12-19 12:05").add("TONUSD", path="Other", last_quote=None if quoted else "2026-12-18 21:59")
    terminal.install(monkeypatch, server_tz="America/New_York+7")

    result = run_wait_event(
        WaitEventRequest(symbol="TONUSD", watch_for=[{"type": "order_filled"}], max_wait_seconds=30),
        gateway=create_mt5_gateway(),
        sleep_impl=terminal.wait,
        monotonic_impl=lambda: terminal.now,
    )

    assert result["status"] == "timeout"
    assert result.get("market_status") == (None if quoted else "closed")


def test_next_candle_close_utc_rounds_intraday_frame(utc_server_clock) -> None:
    now_utc = datetime(2026, 3, 13, 10, 2, 10, tzinfo=timezone.utc)

    result = _next_candle_close_utc("M5", now_utc=now_utc)

    assert result == datetime(2026, 3, 13, 10, 5, 0, tzinfo=timezone.utc)


def test_next_h4_close_uses_moscow_broker_grid(monkeypatch) -> None:
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(
        time.mt5_config,
        "get_server_tz",
        lambda: ZoneInfo("Europe/Moscow"),
    )
    monkeypatch.setattr(time.mt5_config, "get_time_offset_seconds", lambda: 10_800)
    monkeypatch.setattr(time.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(time.mt5_config, "server_tz_name", "Europe/Moscow")

    payload = _next_candle_wait_payload(
        "H4",
        buffer_seconds=0,
        now_utc=datetime(2026, 1, 5, 22, 30, tzinfo=timezone.utc),
        symbol="BTCUSD",
    )

    assert payload["next_candle_close_utc"] == "2026-01-06T01:00:00Z"
    assert payload["next_candle_close_server"] == "2026-01-06T04:00:00+03:00"
    assert payload["sleep_seconds"] == 2.5 * 60 * 60


def test_weeks_end_on_saturday_at_midnight(utc_server_clock) -> None:
    friday, sunday = (datetime(2026, 3, day, 10, 2, 10, tzinfo=timezone.utc) for day in (13, 15))

    assert _next_candle_close_utc("W1", now_utc=friday) == datetime(2026, 3, 15, tzinfo=timezone.utc)
    assert _next_candle_close_utc("W1", now_utc=sunday) == datetime(2026, 3, 22, tzinfo=timezone.utc)


def test_next_candle_close_utc_uses_shared_unsupported_timeframe_error(
    utc_server_clock,
    monkeypatch,
) -> None:
    monkeypatch.setitem(time.TIMEFRAME_SECONDS, "M5", 0)
    monkeypatch.setattr(
        time,
        "unsupported_timeframe_seconds_error",
        lambda timeframe: f"custom unsupported {timeframe}",
    )

    with pytest.raises(ValueError, match="custom unsupported M5"):
        _next_candle_close_utc("M5", now_utc=datetime(2026, 3, 13, 10, 2, 10, tzinfo=timezone.utc))


def test_sleep_until_next_candle_returns_expected_wait(utc_server_clock) -> None:
    slept = []

    payload = _sleep_until_next_candle(
        "M5",
        buffer_seconds=1.0,
        sleep_impl=lambda seconds: slept.append(seconds),
        now_utc=datetime(2026, 3, 13, 10, 2, 10, tzinfo=timezone.utc),
    )

    assert slept == [171.0]
    assert payload["sleep_seconds"] == 171.0
    assert payload["slept"] is True
    assert payload["status"] == "completed"
    assert payload["next_candle_close_utc"] == "2026-03-13T10:05:00Z"


@pytest.mark.parametrize(
    ("now_utc", "expected_utc", "expected_server"),
    [
        (
            datetime(2026, 3, 29, 0, 54, tzinfo=timezone.utc),
            "2026-03-29T01:00:00Z",
            "2026-03-29T04:00:00+03:00",
        ),
        (
            datetime(2026, 10, 25, 0, 54, tzinfo=timezone.utc),
            "2026-10-25T01:00:00Z",
            "2026-10-25T03:00:00+02:00",
        ),
    ],
)
def test_next_candle_wait_payload_handles_dst_transitions(
    monkeypatch,
    now_utc,
    expected_utc,
    expected_server,
) -> None:
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(time.mt5_config, "get_server_tz", lambda: ZoneInfo("Europe/Nicosia"))
    monkeypatch.setattr(time.mt5_config, "get_time_offset_seconds", lambda: 7200)
    monkeypatch.setattr(time.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(time.mt5_config, "server_tz_name", "Europe/Nicosia")

    payload = _next_candle_wait_payload(
        "M15",
        buffer_seconds=1.0,
        now_utc=now_utc,
        symbol="BTCUSD",
    )

    assert payload["next_candle_close_server"] == expected_server
    assert datetime.fromisoformat(payload["next_candle_close_server"]).astimezone(
        timezone.utc
    ) == datetime.fromisoformat(payload["next_candle_close_utc"])
    assert payload["next_candle_close_utc"] == expected_utc
    assert payload["sleep_seconds"] == 361.0


@pytest.mark.parametrize(
    ("now_utc", "expected_utc", "expected_server"),
    [
        (
            datetime(2026, 3, 29, 0, 30, tzinfo=timezone.utc),
            "2026-03-29T01:00:00Z",
            "2026-03-29T04:00:00+03:00",
        ),
        (
            datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc),
            "2026-10-25T02:00:00Z",
            "2026-10-25T04:00:00+02:00",
        ),
    ],
)
def test_next_h4_close_stays_on_broker_grid_across_dst(
    monkeypatch,
    now_utc,
    expected_utc,
    expected_server,
) -> None:
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(
        time.mt5_config,
        "get_server_tz",
        lambda: ZoneInfo("Europe/Nicosia"),
    )
    monkeypatch.setattr(time.mt5_config, "get_time_offset_seconds", lambda: 7200)
    monkeypatch.setattr(time.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(time.mt5_config, "server_tz_name", "Europe/Nicosia")

    payload = _next_candle_wait_payload(
        "H4",
        buffer_seconds=0,
        now_utc=now_utc,
        symbol="BTCUSD",
    )

    assert payload["next_candle_close_utc"] == expected_utc
    assert payload["next_candle_close_server"] == expected_server


def test_a_fixed_offset_counts_more_than_the_named_zone(monkeypatch) -> None:
    monkeypatch.setattr(time.mt5_config, "server_tz_name", "Europe/Nicosia")
    monkeypatch.setattr(time.mt5_config, "time_offset_minutes", 180)

    payload = _next_candle_wait_payload("H1", now_utc=datetime(2026, 1, 6, 12, 30, tzinfo=timezone.utc))

    assert payload["next_candle_close_server"] == "2026-01-06T16:00:00+03:00"
    assert (payload["server_timezone"], payload["server_utc_offset"]) == ("UTC+3", "+03:00")


def test_next_candle_wait_payload_without_symbol_has_no_market_session(
    utc_server_clock,
) -> None:
    payload = _next_candle_wait_payload(
        "M1",
        buffer_seconds=1.0,
        now_utc=datetime(2026, 8, 29, 2, 30, tzinfo=timezone.utc),
    )

    assert "market_status" not in payload
    assert payload["sleep_seconds"] == 61.0


