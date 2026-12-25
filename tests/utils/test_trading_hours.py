"""Which trading hours a symbol has: what the broker says about it counts, not the letters of its name."""

from datetime import datetime, timezone
from inspect import unwrap
from types import SimpleNamespace

import pytest

from mtdata.core import market_status
from mtdata.core.trading.time import market_closure
from mtdata.utils.freshness import (
    closed_session_context,
    completed_bar_freshness_fields,
    freshness_hole_explained_by_session,
)
from mtdata.utils.market_metadata import build_tick_freshness_context
from tests._terminal import DAY, HOUR, Terminal, utc

TUESDAY = "2026-12-08"
SATURDAY = "2026-12-12"


def _closed(symbol: str, moment: str, **info):
    details = SimpleNamespace(name=symbol, **{"path": "", "description": "", "exchange": "", **info})
    found = closed_session_context(symbol, now_epoch=utc(moment), symbol_info=details)
    return found and (found["market_status_reason"], found.get("market_venue"))


@pytest.mark.parametrize("symbol", ["GOLD", "USOIL", "UKOIL", "WTI", "NGAS", "CORN", "VIX", "TONUSD", "PEPEUSD"])
def test_a_short_name_does_not_make_a_new_york_stock(symbol):
    assert _closed(symbol, f"{TUESDAY} 08:05", path="CFD") is None


def test_the_broker_says_what_is_crypto():
    assert _closed("TONUSD", f"{SATURDAY} 12:00", path="Crypto\\Altcoins") is None
    assert _closed("TONUSD", f"{SATURDAY} 12:00", path="CFD") == ("weekend", None)
    assert _closed("BITQ.NAS", f"{SATURDAY} 12:00", path="Stocks", description="Crypto Industry Fund") == ("weekend", "NASDAQ")


@pytest.mark.parametrize(("symbol", "description"), [
    ("USTECH", "NASDAQ 100"), ("NAS100.cash", "NASDAQ 100 Cash"), ("UK100", "London Stock Exchange 100"),
])
def test_the_exchange_of_an_index_does_not_make_it_a_stock(symbol, description):
    assert _closed(symbol, f"{TUESDAY} 08:05", path="CFD", description=description) is None
    assert _closed(symbol, f"{SATURDAY} 12:00", path="CFD", description=description) == ("weekend", None)


@pytest.mark.parametrize(("symbol", "info", "venue"), [
    ("APAM", {"path": "Stocks\\US", "description": "Artisan Partners Asset Management Inc"}, "NYSE"),
    ("ESS", {"path": "Shares\\USA", "description": "Essex Property Trust"}, "NYSE"),
    ("PLSE", {"path": "Stocks\\NASDAQ", "description": "Pulse Biosciences"}, "NASDAQ"),
    ("TSLA.NAS", {}, "NASDAQ"),
    ("SPY", {"path": "ETF\\US", "description": "SPDR S&P 500 Index Fund"}, "NYSE"),
    ("FCX", {"path": "Stocks\\US\\Metals & Mining", "description": "Freeport-McMoRan Inc"}, "NYSE"),
    ("SAP.DE", {"path": "Stocks"}, "XETRA"),
    ("AIR.PA", {"path": "Stocks"}, "EURONEXT"),
    ("7203.T", {"path": "Stocks"}, "TSE"),
    ("0700.HK", {"path": "Stocks"}, "HKEX"),
    ("BHP.AX", {"path": "Stocks"}, "ASX"),
    ("VOD", {"path": "Stocks\\UK", "exchange": "London Stock Exchange"}, "LSE"),
])
def test_a_stock_gets_the_hours_of_its_own_exchange(symbol, info, venue):
    # At 23:30 UTC on a Tuesday only Sydney trades.
    expected = None if venue == "ASX" else ("outside_regular_session", venue)
    assert _closed(symbol, f"{TUESDAY} 23:30", **info) == expected
    assert _closed(symbol, f"{SATURDAY} 12:00", **info) == ("weekend", venue)


@pytest.mark.parametrize("info", [
    {"path": "Stocks\\Switzerland"}, {"path": "Stocks"}, {"path": "", "trade_calc_mode": 32},
])
def test_a_stock_of_an_unknown_exchange_has_no_calendar_but_the_weekend(info):
    assert _closed("NESN", f"{TUESDAY} 23:30", **info) is None
    assert _closed("NESN", f"{SATURDAY} 12:00", **info) == ("weekend", None)


@pytest.mark.parametrize(("moment", "expected"), [
    ("2026-12-08 21:59", None),
    ("2026-12-08 22:00", ("daily_break", None)),
    ("2026-12-08 22:59", ("daily_break", None)),
    ("2026-12-08 23:00", None),
    ("2026-12-11 22:30", ("weekend", None)),
    ("2026-12-13 22:30", ("weekend", None)),
    ("2026-12-13 23:00", None),
    ("2026-12-25 12:00", ("holiday", None)),
    ("2026-07-07 21:30", ("daily_break", None)),
])
def test_index_cfds_pause_from_17_00_to_18_00_in_new_york(moment, expected):
    assert _closed("US500", moment) == expected
    assert _closed("US500", moment, path="Equity Indices") == expected
    assert _closed("WALLST", moment, path="CFD", description="Wall Street index") == expected


def test_a_daily_pause_explains_missing_bars_of_an_index_only():
    hole = dict(last_completed_epoch=utc("2026-12-08 22:00"), cutoff_epoch=utc("2026-12-08 23:00"), bar_seconds=900)
    assert freshness_hole_explained_by_session("US500", **hole)
    assert not freshness_hole_explained_by_session("EURUSD", **hole)


@pytest.mark.parametrize(("symbol", "now", "last_quote", "reason"), [
    ("SHIBUSD", f"{SATURDAY} 12:00:00", f"{SATURDAY} 11:59:15", None),  # a coin that mtdata does not know
    ("SHIBUSD", f"{SATURDAY} 12:00:00", f"{SATURDAY} 11:58:55", "weekend"),
    ("EURUSD", "2026-12-25 12:00:00", "2026-12-25 11:59:30", None),
    ("EURUSD", "2026-12-11 22:00:04", "2026-12-11 21:59:59", "weekend"),  # the last quote before the close
])
def test_a_quote_of_the_last_minute_counts_more_than_the_calendar(monkeypatch, symbol, now, last_quote, reason):
    """Previews, market_status and waits judge this in the same way."""
    terminal = Terminal(now).add(symbol, path="CFD", last_quote=last_quote).add("BTCUSD", path="Crypto")
    terminal.install(monkeypatch, server_tz="America/New_York+7")

    rated = build_tick_freshness_context(symbol, tick_epoch=utc(last_quote), now_epoch=terminal.now)
    status = unwrap(market_status.market_status)(symbol=symbol)
    closure = market_closure(symbol, datetime.fromtimestamp(terminal.now, timezone.utc))

    assert (rated.get("market_status_reason"), rated["usable_for_live_trading"]) == (reason, reason is None)
    assert (status.get("reason"), status["can_open_new_positions"]) == (reason, reason is None)
    assert closure.get("market_status_reason") == reason


@pytest.mark.parametrize(("symbol", "info"), [
    ("TSLA.NAS", {"path": "Stocks\\US"}), ("SAP.DE", {"path": "Stocks"}), ("GOLD", {"path": "CFD"}),
])
def test_market_status_believes_a_live_quote_more_than_the_hours(monkeypatch, symbol, info):
    """At 03:00 UTC neither New York nor Frankfurt trades, but this broker quotes."""
    for last_quote, status in [(None, "probably_open"), (f"{TUESDAY} 02:50", None)]:
        terminal = Terminal(f"{TUESDAY} 03:00").add(symbol, last_quote=last_quote, **info).add("EURUSD")
        terminal.install(monkeypatch, server_tz="America/New_York+7")

        answer = unwrap(market_status.market_status)(symbol=symbol, detail="full")

        assert answer["can_open_new_positions"] is (last_quote is None)
        assert answer["status"] == (status or ("quote_not_live_ready" if symbol == "GOLD" else "session_closed"))


def test_details_are_looked_up_if_the_caller_has_none(monkeypatch):
    terminal = Terminal(f"{SATURDAY} 12:00").add("TONUSD", path="Crypto").add("SHIBUSD", path="CFD")
    terminal.install(monkeypatch, server_tz="America/New_York+7")

    assert closed_session_context("TONUSD", now_epoch=terminal.now) is None
    assert closed_session_context("SHIBUSD", now_epoch=terminal.now)["market_status_reason"] == "weekend"


@pytest.mark.parametrize(("symbol", "moment"), [("AAPL.NAS", f"{TUESDAY} 08:05"), ("SHIBUSD", f"{SATURDAY} 12:05")])
def test_a_bar_that_has_just_closed_beats_the_calendar(symbol, moment):
    """Bars come from quotes, so a market with a new bar is open."""
    now = utc(moment)
    fresh = completed_bar_freshness_fields(symbol, "H1", now - 300 - HOUR, now_epoch=now)
    old = completed_bar_freshness_fields(symbol, "H1", now - 300 - DAY, now_epoch=now)

    assert "market_status" not in fresh
    assert fresh["history_policy_ok"] is True
    assert old["market_status"] == "closed"


@pytest.mark.parametrize(("last_open", "now", "explained"), [
    ("2026-12-11 21:00", "2026-12-12 12:00", True),
    ("2026-12-24 21:00", "2026-12-25 12:00", True),
    ("2026-12-11 12:00", "2026-12-12 12:00", False),  # nine hours before the weekend
    ("2026-12-08 07:00", "2026-12-08 13:00", False),
])
def test_old_bars_are_called_stale_only_if_no_closure_explains_their_age(last_open, now, explained):
    fields = completed_bar_freshness_fields("EURUSD", "H1", utc(last_open), now_epoch=utc(now))

    assert fields["data_stale"] is True and fields["history_policy_ok"] is False
    assert ("stale_warning" in fields) is not explained
    assert fields["freshness"].startswith("closed ") is explained


@pytest.mark.parametrize(("symbol", "timeframe", "last_open", "now", "later"), [
    ("TSLA.NAS", "H4", "2026-12-21 18:00", "2026-12-22 17:59", "2026-12-22 18:01"),
    ("TSLA.NAS", "D1", "2026-09-03 21:00", "2026-09-08 19:00", "2026-09-09 14:00"),  # Monday was Labor Day
    ("EURUSD", "H1", "2026-12-18 21:00", "2026-12-20 22:59", "2026-12-20 23:01"),
    ("US500", "M15", "2026-12-21 21:45", "2026-12-21 23:14", "2026-12-21 23:16"),
])
def test_the_last_bar_before_a_pause_is_old_only_once_a_newer_one_has_closed(
    monkeypatch, symbol, timeframe, last_open, now, later,
):
    """In more than half of its trading hours, H4 bars of a stock were called too old, although no newer one existed."""
    Terminal(now).install(monkeypatch, server_tz="America/New_York+7")
    first, second = (
        completed_bar_freshness_fields(symbol, timeframe, utc(last_open), now_epoch=utc(moment)) for moment in (now, later)
    )

    assert (first["data_stale"], first["history_policy_ok"], "stale_warning" in first) == (False, True, False)
    assert (second["data_stale"], second["history_policy_ok"], "stale_warning" in second) == (True, False, True)


@pytest.mark.parametrize(("symbol", "timeframe", "last_open", "one_before", "now"), [
    ("BTCUSD", "D1", "2026-12-14 22:00", "2026-12-13 22:00", "2026-12-16 21:59"),
    ("EURUSD", "D1", "2026-12-17 22:00", "2026-12-16 22:00", "2026-12-21 21:59"),  # Friday's bar on Monday
    ("EURUSD", "W1", "2026-12-05 22:00", "2026-11-28 22:00", "2026-12-18 21:59"),
    ("EURUSD", "MN1", "2026-09-30 21:00", "2026-08-31 21:00", "2026-11-30 21:59"),
])
def test_one_missing_day_week_or_month_is_too_much(monkeypatch, symbol, timeframe, last_open, one_before, now):
    """Up to three missing bars once were called fresh, on every timeframe."""
    Terminal(now).install(monkeypatch, server_tz="America/New_York+7")
    fresh, old = (
        completed_bar_freshness_fields(symbol, timeframe, utc(opened), now_epoch=utc(now))
        for opened in (last_open, one_before)
    )
    assert (fresh["data_stale"], fresh["history_policy_ok"], "stale_warning" in fresh) == (False, True, False)
    assert (old["data_stale"], old["history_policy_ok"], "stale_warning" in old) == (True, False, True)


def test_the_last_bar_before_the_close_does_not_open_the_market():
    """The H4 bar that ends with the week is the newest one for hours, but the weekend has begun."""
    now = utc("2026-12-11 23:00")
    fields = completed_bar_freshness_fields("EURUSD", "H4", utc("2026-12-11 18:00"), now_epoch=now)
    assert fields["market_status_reason"] == "weekend"
    assert datetime.fromtimestamp(now, timezone.utc).weekday() == 4
