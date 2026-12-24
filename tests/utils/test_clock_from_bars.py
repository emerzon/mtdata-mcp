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
from tests._terminal import HOUR, NEW_YORK, Terminal, new_york_plus_7, utc

H1 = 16385


@lru_cache
def _forex_hours() -> list[float]:
    """Every hour from October to December 2026 in which forex trades."""
    return [
        hour for hour in np.arange(utc("2026-10-01"), utc("2026-12-31"), HOUR)
        if (datetime.fromtimestamp(hour, NEW_YORK) + timedelta(hours=7)).weekday() < 5
    ]


def _athens(epoch: float) -> float:
    return datetime.fromtimestamp(epoch, ZoneInfo("Europe/Athens")).utcoffset().total_seconds()


def _terminal(now: str, *pairs: str, offset=new_york_plus_7, pc_error: float = 0.0, **quotes) -> Terminal:
    terminal = Terminal(now, offset=offset, pc_error=pc_error)
    for name in pairs:
        terminal.add(name, **quotes).add_bars(name, H1, _forex_hours())
    return terminal


@pytest.mark.parametrize(("now", "last_quote", "pc_error"), [
    ("2026-12-22 13:20", None, 0),
    ("2026-12-22 13:20", "2026-12-22 13:18:20", 0),
    ("2026-12-22 13:20", "2026-12-22 13:10:00", 0),
    ("2026-12-22 13:20", None, 95),
    ("2026-12-22 13:20", None, -95),
    ("2026-12-19 12:00", "2026-12-18 21:59:59", 0),
])
def test_the_bars_show_the_clock_at_any_moment(monkeypatch, now, last_quote, pc_error):
    terminal = _terminal(now, "EURUSD", "GBPUSD", last_quote=last_quote, pc_error=pc_error)
    terminal.add("TSLA.NAS", path="Stocks\\US", last_quote="2026-12-18 20:59:59").install(monkeypatch)
    newest = [hour for hour in _forex_hours() if hour <= terminal.now - HOUR][-1]

    answer = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="EURUSD", timeframe="H1", limit=3))

    assert utc(answer["data"][-1]["time"].rstrip("Z")) == newest
    assert mt5.MT5Adapter().symbol_info_tick("TSLA.NAS").time == utc("2026-12-18 20:59:59")
    warning, = [text for text in answer["warnings"] if "MT5_SERVER_TZ" in text]
    assert "stored bars show" in warning and "MT5_SERVER_TZ=America/New_York+7" in warning


@pytest.mark.parametrize(("offset", "zone", "mode"), [
    (new_york_plus_7, "America/New_York+7", "server_clock"),
    (_athens, "Europe/Athens", "server_clock"),
    (lambda _epoch: 0.0, None, "native_utc"),
])
def test_brokers_with_other_clocks(monkeypatch, offset, zone, mode):
    """The clocks of New York and Athens differed only from 25 October to 1 November."""
    _terminal("2026-12-22 13:20", "EURUSD", "GBPUSD", offset=offset).install(monkeypatch)

    assert mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 1, 1)["time"][0] == utc("2026-12-22 12:00")
    assert (mt5.get_mt5_timestamp_mode(), mt5_config.server_tz_name) == (mode, zone)
    assert (mt5.terminal_clock_warning() is None) is (zone is None)


@pytest.mark.parametrize("terminal", [
    _terminal("2026-12-22 13:20", "EURUSD"),  # two pairs have to agree
    _terminal("2026-12-22 13:20", "EURUSD", "GBPUSD", offset=lambda _epoch: 3 * HOUR),
], ids=["one pair", "unknown clock"])
def test_without_a_clear_answer_bars_are_refused_while_quotes_arrive(monkeypatch, terminal):
    terminal.install(monkeypatch)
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
