"""Which clock the terminal keeps: broker time or UTC, on every day of the year."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mtdata.core.trading import trade_close
from mtdata.core.trading.requests import TradeCloseRequest
from mtdata.utils import mt5
from tests._terminal import DAY, HOUR, Terminal, new_york_plus_7, utc

H1 = 16385
FOREX_CLOSE = "2026-12-18 21:59:59"


def _hourly(until: str, days: int = 5) -> list[float]:
    return list(np.arange(utc(until) - days * DAY, utc(until), HOUR))


def _last_bar(name: str = "EURUSD") -> float:
    return float(mt5.MT5Adapter().copy_rates_from_pos(name, H1, 0, 1)["time"][-1])


@pytest.mark.parametrize("now", ["2026-12-18 23:30", "2026-12-19 00:05", "2026-12-20 12:00"])
def test_a_weekend_with_forex_only_does_not_shift_any_time(monkeypatch, now):
    terminal = Terminal(now).add("EURUSD", last_quote=FOREX_CLOSE).install(monkeypatch, offset_minutes=120)
    terminal.add_bars("EURUSD", H1, _hourly("2026-12-18 22:00"))
    opened = utc("2026-12-18 14:00")
    terminal.positions = [terminal.row("Position", ticket=1, symbol="EURUSD", time=opened)]
    terminal.deals = [terminal.row("Deal", ticket=2, symbol="EURUSD", time=opened)]
    adapter = mt5.MT5Adapter()

    assert _last_bar() == utc("2026-12-18 21:00")
    assert adapter.positions_get()[0].time == opened
    assert adapter.history_deals_get(opened - 60, opened + 60)[0].time == opened
    adapter.order_send({"symbol": "EURUSD", "expiration": int(utc("2026-12-21 10:00"))})
    assert terminal.sent[0]["expiration"] == utc("2026-12-21 12:00")
    assert mt5.describe_mt5_time_normalization()["clock_basis"] in {"quotes", "last_forex_quote"}


@pytest.mark.parametrize(("now", "last_quote"), [
    ("2026-12-25 12:00", "2026-12-24 21:59:59"),
    ("2026-12-26 12:00", "2026-12-24 21:59:59"),
    ("2027-01-01 12:00", "2026-12-31 21:59:59"),
])
def test_the_last_quote_before_a_forex_holiday_tells_the_clock_as_well(monkeypatch, now, last_quote):
    terminal = Terminal(now).add("EURUSD", last_quote=last_quote).install(monkeypatch, offset_minutes=120)
    terminal.add_bars("EURUSD", H1, _hourly(last_quote[:10] + " 22:00"))

    assert _last_bar() == utc(last_quote[:10] + " 21:00")
    assert mt5.describe_mt5_time_normalization()["clock_basis"] == "last_forex_quote"


def _london(epoch: float) -> float:
    return datetime.fromtimestamp(epoch, ZoneInfo("Europe/London")).utcoffset().total_seconds()


@pytest.mark.parametrize(("now", "offset", "server_tz", "last_quote"), [
    ("2026-03-08 12:00", new_york_plus_7, "America/New_York+7", "2026-03-06 21:59:59"),
    ("2026-11-01 12:00", new_york_plus_7, "America/New_York+7", "2026-10-30 20:59:59"),
    ("2026-03-29 12:00", _london, "Europe/London", "2026-03-27 20:59:59"),
])
def test_it_does_so_on_the_sunday_of_a_clock_change(monkeypatch, now, offset, server_tz, last_quote):
    """The quote is from Friday, and so is its offset."""
    terminal = Terminal(now, offset=offset).add("EURUSD", last_quote=last_quote).install(monkeypatch, server_tz=server_tz)
    summer = _hourly("2025-07-09 12:00", days=2)
    terminal.add_bars("EURUSD", H1, summer)

    assert list(mt5.MT5Adapter().copy_rates_from_pos("EURUSD", H1, 0, 100)["time"]) == summer
    assert mt5.describe_mt5_time_normalization()["clock_basis"] == "last_forex_quote"
    assert mt5.terminal_clock_warning() is None


def test_a_terminal_in_utc_is_recognised_although_a_broker_zone_is_set(monkeypatch):
    for now, last_quote in [("2026-12-19 12:00", FOREX_CLOSE), ("2026-12-16 12:00", None)]:
        terminal = Terminal(now, offset=lambda _: 0).add("EURUSD", last_quote=last_quote)
        terminal.install(monkeypatch, server_tz="Europe/Athens")
        terminal.add_bars("EURUSD", H1, _hourly(now if last_quote is None else "2026-12-18 22:00"))

        assert _last_bar() == terminal.bars["EURUSD", H1]["time"][-1]
        assert mt5.get_mt5_timestamp_mode() == "native_utc"


@pytest.mark.parametrize("now", ["2026-12-08 21:59:30", "2026-12-08 22:45", "2026-12-08 23:00"])
def test_a_quote_that_is_as_old_as_the_offset_proves_nothing(monkeypatch, now):
    """At 22:45 the last stock quote looks like a live quote in UTC, at 21:59 like one from UTC+1."""
    terminal = Terminal(now).add("EURUSD").add("TSLA.NAS", path="Stocks\\US", last_quote="2026-12-08 20:59:59")
    terminal.install(monkeypatch, offset_minutes=120)
    terminal.add_bars("TSLA.NAS", H1, _hourly("2026-12-08 21:00"))
    terminal.positions = [terminal.row("Position", ticket=1, symbol="TSLA.NAS", time=utc("2026-12-08 15:00"))]
    terminal.deals = [
        terminal.row("Deal", ticket=1, symbol="EURUSD", time=utc("2026-12-08 20:30")),
        terminal.row("Deal", ticket=2, symbol="EURUSD", time=utc("2026-12-08 21:50")),
    ]
    adapter = mt5.MT5Adapter()

    assert adapter.symbol_info_tick("TSLA.NAS").time == utc("2026-12-08 20:59:59")
    assert _last_bar("TSLA.NAS") == utc("2026-12-08 20:00")
    assert adapter.positions_get()[0].time == utc("2026-12-08 15:00")
    assert [deal.ticket for deal in adapter.history_deals_get(terminal.now - 3 * HOUR, terminal.now)] == [1, 2]


@pytest.mark.parametrize(("now", "ahead"), [("2026-01-14 12:00", 2 * HOUR), ("2026-07-15 12:00", 3 * HOUR)])
def test_ticks_deals_and_expirations_use_the_clock_of_the_season(monkeypatch, now, ahead):
    """New York and Athens change their clocks on different days, but both are in summer or winter time here."""
    terminal = Terminal(now).add("EURUSD", every=0.25).install(monkeypatch, server_tz="Europe/Athens")
    done = terminal.now - 30
    terminal.deals = [terminal.row("Deal", ticket=1, symbol="EURUSD", time=done, time_msc=int(done * 1000) + 123)]
    adapter = mt5.MT5Adapter()

    deal, = adapter.history_deals_get(terminal.now - 60, terminal.now)
    assert (deal.time, deal.time_msc) == (done, int(done * 1000) + 123)

    start, end = (datetime.fromtimestamp(terminal.now + shift, timezone.utc) for shift in (-1, 0))
    ticks = adapter.copy_ticks_range("EURUSD", start, end, terminal.COPY_TICKS_ALL)
    assert list(ticks["time_msc"] - terminal.now * 1000) == [-1000, -750, -500, -250, 0]
    assert adapter.symbol_info("EURUSD").time == terminal.now

    request = {"symbol": "EURUSD", "expiration": int(terminal.now + DAY)}
    adapter.order_send(request)
    assert request["expiration"] == terminal.now + DAY
    assert terminal.sent[0]["expiration"] == terminal.now + DAY + ahead


def test_live_crypto_shows_the_clock_on_a_weekend(monkeypatch):
    terminal = Terminal("2026-08-22 01:28", offset=lambda _: 3 * HOUR).add("EURUSD", last_quote="2026-08-21 20:56:59")
    terminal.add("BTCUSD", path="Crypto").install(monkeypatch, server_tz="Europe/Athens")

    assert mt5.MT5Adapter().symbol_info_tick("EURUSD").time == utc("2026-08-21 20:56:59")
    assert mt5.describe_mt5_time_normalization()["clock_basis"] == "quotes"


def test_an_old_quote_without_a_setting_is_no_reason_to_refuse(monkeypatch):
    terminal = Terminal("2026-09-01 15:44", offset=lambda _: 0).add("TSLA.NAS", last_quote="2026-09-01 11:43")
    terminal.install(monkeypatch)

    assert mt5.MT5Adapter().symbol_info_tick("TSLA.NAS").time == utc("2026-09-01 11:43")
    assert mt5.get_mt5_timestamp_mode() == "native_utc"


def test_the_quotes_are_looked_at_once_a_minute_at_most(monkeypatch):
    terminal = Terminal("2026-12-19 12:00").install(monkeypatch, offset_minutes=120)
    for number in range(80):
        terminal.add(f"EURUSD.{number}", last_quote=FOREX_CLOSE)

    for number in range(60):
        mt5.MT5Adapter().symbol_info_tick(f"EURUSD.{number}")
        terminal.wait(2)

    assert terminal.calls.count("symbols_get") == 2


@pytest.mark.parametrize("server_tz", [None, "UTC", "America/New_York+7"])
def test_a_running_server_waits_only_once_for_a_quote_that_settles_the_clock(monkeypatch, server_tz):
    terminal = Terminal("2026-12-08 14:00", offset=lambda _: 0).add("EURUSD").add("GBPUSD")
    terminal.install(monkeypatch, server_tz=server_tz)
    started = terminal.now

    for _ in range(10):
        mt5.MT5Adapter().symbol_info_tick("EURUSD")
        terminal.wait(61)

    assert terminal.now - started - 610 < 2


def test_a_broker_in_london_is_right_in_winter_and_across_the_change(monkeypatch):
    """London has the same time as UTC in winter, but its bars from the summer are an hour ahead."""
    terminal = Terminal("2026-10-23 14:00", offset=_london).add("EURUSD").add("GBPUSD")
    terminal.install(monkeypatch, server_tz="Europe/London")
    summer = _hourly("2026-07-08 12:00", days=2)
    terminal.add_bars("EURUSD", H1, summer)
    adapter = mt5.MT5Adapter()

    for _ in range(2):
        assert adapter.symbol_info_tick("EURUSD").time == pytest.approx(terminal.now, abs=1)
        assert list(adapter.copy_rates_from_pos("EURUSD", H1, 0, 100)["time"]) == summer
        terminal.wait(4 * DAY)  # The clock of a running server goes back on 25 October.

    mt5.clear_mt5_timestamp_mode_cache()  # A server that starts in winter.
    assert list(adapter.copy_rates_from_pos("EURUSD", H1, 0, 100)["time"]) == summer


def test_without_any_evidence_the_setting_is_used_and_called_assumed(monkeypatch):
    terminal = Terminal("2026-12-19 12:00").add("DAX", path="Indices", last_quote="2026-12-18 20:59:59")
    terminal.install(monkeypatch, server_tz="Europe/Athens")
    terminal.add_bars("DAX", H1, _hourly("2026-12-18 21:00"))

    assert _last_bar("DAX") == utc("2026-12-18 20:00")
    described = mt5.describe_mt5_time_normalization()
    assert described["clock_basis"] == "assumed"
    assert "Europe/Athens" in described["timezone_note"]
    assert "assume" in described["timezone_note"]


WRONG_MINUTES = pytest.mark.parametrize("minutes", [0, 60, 120, 240])


@WRONG_MINUTES
def test_a_wrong_setting_is_refused_for_the_past(monkeypatch, minutes):
    terminal = Terminal("2026-07-08 12:00").add("EURUSD").add("TSLA.NAS", last_quote="2026-07-08 11:00")
    terminal.install(monkeypatch, offset_minutes=minutes)

    for name in ("EURUSD", "TSLA.NAS"):
        with pytest.raises(mt5.MT5TimestampConfigurationError, match="MT5_SERVER_TZ.*PC clock"):
            mt5.MT5Adapter().copy_rates_from_pos(name, H1, 0, 1)
    looks = terminal.calls.count("symbols_get")
    with pytest.raises(mt5.MT5TimestampConfigurationError):
        mt5.MT5Adapter().history_deals_get(terminal.now - HOUR, terminal.now)
    assert terminal.calls.count("symbols_get") == looks


@WRONG_MINUTES
def test_quotes_and_orders_are_right_even_with_a_wrong_setting(monkeypatch, minutes):
    """A quote that has just arrived shows the present. Only the past needs the right setting."""
    terminal = Terminal("2026-07-08 12:00").add("EURUSD").add("TSLA.NAS", last_quote="2026-07-08 11:00")
    terminal.install(monkeypatch, offset_minutes=minutes)
    adapter = mt5.MT5Adapter()

    assert adapter.symbol_info_tick("EURUSD").time == pytest.approx(terminal.now, abs=1)
    assert adapter.symbol_info("TSLA.NAS").time == pytest.approx(utc("2026-07-08 11:00"), abs=1)
    adapter.order_send({"symbol": "EURUSD", "expiration": int(terminal.now + HOUR)})
    assert terminal.sent[0]["expiration"] == pytest.approx(terminal.raw(terminal.now + HOUR), abs=2)


def test_a_position_can_be_closed_even_with_a_wrong_setting(monkeypatch):
    """A fixed offset is wrong from one day to the next when summer time begins."""
    terminal = Terminal("2026-07-08 12:00").add("EURUSD").install(monkeypatch, offset_minutes=120)
    opened = utc("2026-07-08 10:00")
    terminal.positions = [terminal.row(
        "Position", ticket=1, identifier=1, symbol="EURUSD", time=opened, type=0, volume=0.1, magic=0,
        price_open=1.1, price_current=1.1, sl=0.0, tp=0.0, profit=0.0, comment="",
    )]
    terminal.orders = [terminal.row("Order", ticket=2, symbol="EURUSD", time=0, time_setup=opened)]

    trade_close(request=TradeCloseRequest(ticket=1, dry_run=False), __cli_raw=True)

    assert [(request["position"], request["price"]) for request in terminal.sent] == [(1, 1.1)]
    assert mt5.MT5Adapter().positions_get()[0].time == pytest.approx(opened, abs=1)
    assert mt5.MT5Adapter().orders_get()[0].time_setup == pytest.approx(opened, abs=1)
    assert "MT5_SERVER_TZ" in mt5.terminal_clock_warning()


def test_without_a_new_quote_a_wrong_setting_blocks_quotes_as_well(monkeypatch):
    """The last quote looks like one from the future. Nothing shows how old it is."""
    terminal = Terminal("2026-07-08 12:00").add("EURUSD", last_quote="2026-07-08 11:59").install(monkeypatch)

    with pytest.raises(mt5.MT5TimestampConfigurationError, match="179 minutes ahead"):
        mt5.MT5Adapter().symbol_info_tick("EURUSD")
    assert terminal.sent == []


def test_another_server_starts_with_a_new_look_at_the_clock(monkeypatch):
    terminal = Terminal("2026-12-16 12:00").add("EURUSD").install(monkeypatch, offset_minutes=120)
    mt5.ensure_mt5_connection_or_raise()
    assert mt5.MT5Adapter().symbol_info_tick("EURUSD").time == terminal.now
    assert mt5.get_mt5_timestamp_mode() == "server_clock"

    terminal.offset, terminal.account.server = (lambda _: 0), "Another"
    mt5.ensure_mt5_connection_or_raise()

    assert mt5.MT5Adapter().symbol_info_tick("EURUSD").time == pytest.approx(terminal.now, abs=1)
    assert mt5.get_mt5_timestamp_mode() == "native_utc"
