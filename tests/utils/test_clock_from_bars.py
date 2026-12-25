"""A new installation has no broker clock. The stored bars show it: forex weeks open on Sunday at 17:00 in New York."""

from datetime import datetime, timedelta
from functools import lru_cache
from inspect import unwrap
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.core.data import data_fetch_candles
from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.utils import mt5
from tests._terminal import DAY, HOUR, NEW_YORK, Terminal, new_york_plus_7, utc

H1 = 16385


@lru_cache
def _forex_hours(year: str = "2026") -> list[float]:
    """Every hour of a year in which forex trades."""
    days = (
        (hour, datetime.fromtimestamp(hour, NEW_YORK) + timedelta(hours=7))
        for hour in np.arange(utc(f"{year}-01-01"), utc(f"{year}-12-31"), HOUR)
    )
    return [hour for hour, day in days if day.weekday() < 5 and (day.month, day.day) not in {(1, 1), (12, 25)}]


def _in(zone: str):
    return lambda epoch: datetime.fromtimestamp(epoch, ZoneInfo(zone)).utcoffset().total_seconds()


def _terminal(now: str, *pairs: str, offset=new_york_plus_7, pc_error: float = 0.0, **quotes) -> Terminal:
    terminal = Terminal(now, offset=offset, pc_error=pc_error)
    for name in pairs:
        terminal.add(name, **quotes).add_bars(name, H1, _forex_hours(now[:4]))
    return terminal


@pytest.mark.parametrize(("now", "last_quote", "pc_error"), [
    ("2026-12-22 13:20", None, 0),
    ("2026-12-22 13:20", "2026-12-22 13:18:20", 0),
    ("2026-12-22 13:20", "2026-12-22 13:10:00", 0),
    ("2026-12-22 13:20", None, 95),
    ("2026-12-22 13:20", None, -95),
    ("2026-12-19 12:00", "2026-12-18 21:59:59", 0),
])
def test_the_bars_show_the_clock_at_any_moment(monkeypatch, caplog, now, last_quote, pc_error):
    """Two pairs over a year prove it, so it is no warning. Each answer began with one."""
    caplog.set_level("INFO", "mtdata.utils.mt5")
    terminal = _terminal(now, "EURUSD", "GBPUSD", last_quote=last_quote, pc_error=pc_error)
    terminal.add("TSLA.NAS", path="Stocks\\US", last_quote="2026-12-18 20:59:59").install(monkeypatch)
    newest = [hour for hour in _forex_hours() if hour <= terminal.now - HOUR][-1]

    answer = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="EURUSD", timeframe="H1", limit=3))

    assert utc(answer["data"][-1]["time"].rstrip("Z")) == newest
    assert mt5.MT5Adapter().symbol_info_tick("TSLA.NAS").time == utc("2026-12-18 20:59:59")
    assert "MT5_SERVER_TZ" not in str(answer) and "clock_basis" not in answer
    note, = [message for message in caplog.messages if "MT5_SERVER_TZ" in message]
    assert "stored bars show" in note and "MT5_SERVER_TZ=America/New_York+7" in note


def test_the_full_answer_says_what_showed_the_clock(monkeypatch):
    _terminal("2026-12-22 13:20", "EURUSD", "GBPUSD").install(monkeypatch)
    answer = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="EURUSD", timeframe="H1", limit=3, detail="full"))
    assert (answer["clock_basis"], answer["broker_server_tz"]) == ("bars", "America/New_York+7")


@pytest.mark.parametrize("now", ["2026-07-15 12:20", "2026-12-22 13:20"])
@pytest.mark.parametrize(("offset", "zone", "mode"), [
    (new_york_plus_7, "America/New_York+7", "server_clock"),
    (_in("Europe/Athens"), "Europe/Athens", "server_clock"),
    (_in("Europe/London"), "Europe/London", "server_clock"),
    (lambda _epoch: 0.0, None, "native_utc"),
])
def test_brokers_with_other_clocks(monkeypatch, now, offset, zone, mode):
    """In December London has the same time as UTC, and Athens the same as New York + 7. Their bars of the year differ."""
    terminal = _terminal(now, "EURUSD", "GBPUSD", offset=offset).install(monkeypatch)

    times = mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 9000)["time"]

    assert list(times) == [hour for hour in _forex_hours() if hour <= terminal.now]
    assert (mt5.get_mt5_timestamp_mode(), mt5_config.server_tz_name) == (mode, zone)
    assert mt5.terminal_warnings() == []


@pytest.mark.parametrize(("now", "days"), [("2026-07-07 13:20", 91), ("2026-10-20 13:20", 91), ("2026-10-20 13:20", 182)])
def test_a_history_of_some_months_shows_the_clock_as_well(monkeypatch, now, days):
    """For the weeks before it, the terminal returned its oldest bar. That looked like an opening that fits no clock."""
    terminal = Terminal(now)
    for name in ("EURUSD", "GBPUSD"):
        hours = [hour for hour in _forex_hours() if hour >= terminal.now - days * DAY]
        terminal.add(name).add_bars(name, H1, hours)
    terminal.install(monkeypatch)

    assert mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 1, 1)["time"][0] == utc(now[:11] + "12:00")
    assert mt5_config.server_tz_name == "America/New_York+7"


def test_the_clock_is_found_in_the_week_after_a_holiday_on_monday(monkeypatch):
    """Christmas 2028 is a Monday, so that week opened a day late."""
    _terminal("2028-12-27 12:20", "EURUSD", "GBPUSD").install(monkeypatch)

    assert mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 1, 1)["time"][0] == utc("2028-12-27 11:00")
    assert mt5_config.server_tz_name == "America/New_York+7"


@pytest.mark.parametrize(("now", "pairs", "offset"), [
    ("2026-12-22 13:20", ["EURUSD"], new_york_plus_7),
    ("2026-07-15 12:20", ["EURUSD", "GBPUSD"], lambda _epoch: 3 * HOUR),
    ("2026-12-22 13:20", ["EURUSD", "GBPUSD"], lambda _epoch: 2 * HOUR),
], ids=["two pairs have to agree", "New York + 7 in summer only", "New York + 7 in winter only"])
def test_without_a_clear_answer_bars_are_refused_while_quotes_arrive(monkeypatch, now, pairs, offset):
    _terminal(now, *pairs, offset=offset).install(monkeypatch)
    with pytest.raises(mt5.MT5TimestampConfigurationError, match=r"minutes ahead of the PC clock.*MT5_SERVER_TZ=America"):
        mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 1)
    assert mt5_config.server_tz_name is None


def test_a_last_quote_from_after_the_close_cannot_be_in_utc(monkeypatch):
    terminal = Terminal("2026-12-19 12:00").add("EURUSD", last_quote="2026-12-18 21:59:59").install(monkeypatch)
    terminal.add_bars("EURUSD", H1, _forex_hours())
    with pytest.raises(mt5.MT5TimestampConfigurationError, match="120 minutes after the close.*MT5_SERVER_TZ"):
        mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 1)


def test_a_setting_always_wins_but_the_error_names_the_clock_that_fits(monkeypatch):
    terminal = _terminal("2026-12-22 13:20", "EURUSD", "GBPUSD").install(monkeypatch, server_tz="Europe/London")
    with pytest.raises(mt5.MT5TimestampConfigurationError, match=r"MT5_SERVER_TZ=America/New_York\+7, which fits the stored"):
        mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 1)
    assert mt5_config.server_tz_name == "Europe/London"
    assert terminal.sent == []


def test_a_fixed_offset_has_to_go_before_another_clock_counts(monkeypatch):
    _terminal("2026-07-15 12:20", "EURUSD", "GBPUSD").install(monkeypatch, offset_minutes=120)
    with pytest.raises(mt5.MT5TimestampConfigurationError, match="New_York.7, which fits.*remove MT5_TIME_OFFSET_MINUTES"):
        mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 1)


@pytest.mark.parametrize(("pc_error", "seen"), [
    (HOUR, "60 minutes ahead of"), (-HOUR, "180 minutes ahead of"), (2 * HOUR, "0 minutes behind"),
])
@pytest.mark.parametrize("server_tz", ["America/New_York+7", None])
def test_the_bars_acquit_the_setting_if_the_pc_clock_is_wrong_by_hours(monkeypatch, pc_error, seen, server_tz):
    """With a PC clock that is two hours fast, broker time looks like UTC."""
    _terminal("2026-12-22 13:20", "EURUSD", "GBPUSD", pc_error=pc_error).install(monkeypatch, server_tz=server_tz)

    with pytest.raises(mt5.MT5TimestampConfigurationError) as refusal:
        mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 1)

    assert f"{seen} the PC clock, but it should be 120 minutes ahead" in str(refusal.value)
    assert "the PC clock is wrong" in str(refusal.value)
    assert "MT5_SERVER_TZ=" not in str(refusal.value)


def test_another_terminal_has_to_show_its_clock_again(monkeypatch):
    terminal = _terminal("2026-12-22 13:20", "EURUSD", "GBPUSD").install(monkeypatch)
    mt5.ensure_mt5_connection_or_raise()
    mt5.MT5Adapter().symbol_info_tick("EURUSD")
    assert mt5_config.server_tz_name == "America/New_York+7"

    terminal.offset, terminal.account.server = (lambda _epoch: 0.0), "Another"
    for name in ("EURUSD", "GBPUSD"):
        terminal.add_bars(name, H1, _forex_hours())
    mt5.ensure_mt5_connection_or_raise()

    assert mt5.MT5Adapter().symbol_info_tick("EURUSD").time == pytest.approx(terminal.now, abs=1)
    assert mt5_config.server_tz_name is None


def test_an_order_placed_on_a_weekend_expires_at_the_right_time(monkeypatch):
    terminal = _terminal("2026-12-19 12:00", "EURUSD", "GBPUSD", last_quote="2026-12-18 21:59:59")
    terminal.install(monkeypatch)
    mt5.MT5Adapter().order_send({"symbol": "EURUSD", "expiration": int(utc("2026-12-22 10:00"))})
    assert terminal.sent[0]["expiration"] == utc("2026-12-22 12:00")


def test_a_terminal_without_evidence_says_that_its_times_may_be_late(monkeypatch):
    terminal = Terminal("2026-12-08 22:45").add("TSLA.NAS", path="Stocks\\US", last_quote="2026-12-08 20:59:59")
    terminal.install(monkeypatch)
    mt5.MT5Adapter().symbol_info_tick("TSLA.NAS")
    assert "2 or 3 hours late" in mt5.terminal_clock_warning()
