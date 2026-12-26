"""When are the newest bars good enough? Only quotes that are newer than the bars prove that bars are missing."""

from inspect import unwrap

import numpy as np
import pytest

from mtdata.core.data import data_fetch_candles
from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.services.data_service import candles
from tests._terminal import Terminal, utc

TIMEFRAMES = {"M5": 5, "H1": 16385, "D1": 16408, "W1": 32769}
ALL_DAY = [("2026-12-06 22:00", "2026-12-08 22:00")]


@pytest.fixture
def ask(monkeypatch):
    """Ask for the newest bars of a symbol that was quoted once a minute in the given periods."""

    def ask(symbol, path, timeframe, now, quoted, *, missing=0, connected=True, **request):
        terminal = Terminal(now).add(symbol, path=path, last_quote=quoted[-1][1]).add("BTCUSD", path="Crypto")
        minutes = [np.arange(utc(first), min(utc(last), terminal.now), 60) for first, last in quoted]
        terminal.add_bars(symbol, TIMEFRAMES[timeframe], list(np.concatenate(minutes)))
        bars = terminal.bars[symbol, TIMEFRAMES[timeframe]]
        terminal.bars[symbol, TIMEFRAMES[timeframe]] = bars[:len(bars) - missing]
        terminal.install(monkeypatch, server_tz="America/New_York+7")
        terminal.connected = connected
        answer = unwrap(data_fetch_candles)(
            DataFetchCandlesRequest(symbol=symbol, timeframe=timeframe, limit=3, **request)
        )
        return answer, terminal

    return ask


INDEX_PAUSE = [("2026-12-07 23:00", "2026-12-08 21:59"), ("2026-12-08 23:00", "2026-12-09 12:00")]


@pytest.mark.parametrize(("symbol", "path", "timeframe", "now", "quoted", "newest"), [
    # The bars before the daily pause of an index are the newest ones for up to an hour after it.
    ("US500", "Indices", "M5", "2026-12-08 23:03", INDEX_PAUSE, "2026-12-08T21:55Z"),
    ("US500", "Indices", "H1", "2026-12-08 23:59", INDEX_PAUSE, "2026-12-08T21:00Z"),
    # Daily bars on the first day after a weekend, after Christmas and after New Year.
    ("EURUSD", "Forex", "D1", "2026-12-14 12:00", [
        ("2026-12-06 22:00", "2026-12-11 21:59"), ("2026-12-13 22:00", "2026-12-14 12:00"),
    ], "2026-12-10T22:00Z"),
    ("EURUSD", "Forex", "D1", "2026-12-28 12:00", [
        ("2026-12-20 22:00", "2026-12-24 21:59"), ("2026-12-27 22:00", "2026-12-28 12:00"),
    ], "2026-12-23T22:00Z"),
    ("EURUSD", "Forex", "D1", "2025-12-26 12:00", [
        ("2025-12-21 22:00", "2025-12-24 21:59"), ("2025-12-25 22:00", "2025-12-26 12:00"),
    ], "2025-12-23T22:00Z"),
    ("US500", "Indices", "D1", "2027-01-04 12:00", [
        ("2026-12-27 23:00", "2026-12-31 21:59"), ("2027-01-03 23:00", "2027-01-04 12:00"),
    ], "2026-12-30T22:00Z"),
])
def test_a_known_pause_makes_no_bar_stale(ask, symbol, path, timeframe, now, quoted, newest):
    answer, terminal = ask(symbol, path, timeframe, now, quoted)

    assert answer["data"][-1]["time"] == newest
    assert (answer["data_stale"], answer["history_policy_ok"]) == (False, True)
    assert "stale_warning" not in answer
    assert terminal.now == utc(now)


@pytest.mark.parametrize(("now", "newest"), [
    ("2026-12-12 12:00", "2026-11-28T22:00Z"),  # Saturday. The week ends at 22:00 UTC, broker midnight.
    ("2026-12-13 12:00", "2026-12-05T22:00Z"),
    ("2026-12-14 12:00", "2026-12-05T22:00Z"),
    ("2026-12-18 12:00", "2026-12-05T22:00Z"),
])
def test_weekly_bars_are_complete_on_every_day_of_the_week(ask, now, newest):
    for symbol, path, weeks in (
        ("BTCUSD", "Crypto", [("2026-10-31 22:00", "2027-01-01 00:00")]),
        ("EURUSD", "Forex", [
            (f"2026-{sunday} 22:00", f"2026-{friday} 21:59") for sunday, friday in (
                ("11-15", "11-20"), ("11-22", "11-27"), ("11-29", "12-04"), ("12-06", "12-11"), ("12-13", "12-18"),
            )
        ]),
    ):
        answer, _ = ask(symbol, path, "W1", now, [week for week in weeks if utc(week[0]) < utc(now)])
        assert answer["data"][-1]["time"] == newest
        assert answer["history_policy_ok"] is True or answer["market_status"] == "closed"


def test_an_unknown_pause_is_named_but_does_not_stop_the_answer(ask):
    """Many brokers stop gold for an hour, too, and some start stocks a few minutes after the exchange."""
    during, _ = ask("XAUUSD", "Metals", "M5", "2026-12-08 22:30", INDEX_PAUSE[:1])
    after, _ = ask("XAUUSD", "Metals", "H1", "2026-12-08 23:30", INDEX_PAUSE)

    assert during["data"][-1]["time"] == "2026-12-08T21:55Z"
    assert after["data"][-1]["time"] == "2026-12-08T21:00Z"
    assert during["data_stale"] is after["data_stale"] is True
    assert "The last quote is 31m" in during["stale_warning"]
    assert "Nothing newer than the last bar has arrived" in during["stale_warning"]
    assert "no bar between 2026-12-08T22:00:00Z and 2026-12-08T23:00:00Z" in after["stale_warning"]


def test_the_age_of_an_old_candle_is_not_mistaken_for_that_of_the_quote(ask):
    """The warning named the age of the quote, next to a number that is the age of the last candle."""
    weeks = [(f"2026-{sunday} 22:00", f"2026-{friday} 21:59") for sunday, friday in (("11-29", "12-04"), ("12-06", "12-11"))]
    weekly, _ = ask("EURUSD", "Forex", "W1", "2026-12-10 05:00", [weeks[0], ("2026-12-06 22:00", "2026-12-08 22:59")])
    hourly, _ = ask("EURUSD", "Forex", "H1", "2026-12-12 12:00", weeks)
    assert "The last quote is 1d 6h old, so the last candle, which closed " in weekly["stale_warning"]
    assert "old, so the last candle is not the present price." in hourly["stale_warning"]


def test_a_holiday_that_is_not_in_the_table_does_not_stop_the_answer(ask):
    good_friday, _ = ask("US500", "Indices", "H1", "2026-04-03 18:05", [("2026-03-29 22:00", "2026-04-02 20:59")])
    assert good_friday["data"][-1]["time"] == "2026-04-02T20:00Z"
    assert good_friday["data_stale"] is True


@pytest.mark.parametrize(("timeframe", "missing"), [("H1", 5), ("M5", 12)])
def test_bars_are_refused_if_quotes_show_that_many_are_missing(ask, timeframe, missing):
    answer, terminal = ask("EURUSD", "Forex", timeframe, "2026-12-08 13:20", ALL_DAY, missing=missing)

    assert answer["error_code"] == "data_fetch_candles_stale_data"
    assert "MT5 has quotes for EURUSD up to 2026-12-08T13:20" in answer["error"]
    assert "allow_stale=true" in answer["error"]
    # One second for the terminal to load them, not one for each of three attempts.
    assert terminal.now - utc("2026-12-08 13:20") == pytest.approx(candles.HISTORY_SYNC_TIMEOUT, abs=0.1)

    answer, _ = ask("EURUSD", "Forex", timeframe, "2026-12-08 13:20", ALL_DAY, missing=missing, allow_stale=True)
    assert len(answer["data"]) == 3 and answer["data_stale"] is True


def test_a_few_missing_bars_are_reported_only(ask):
    """A quote that changes only the ask makes no bar."""
    answer, _ = ask("EURUSD", "Forex", "M5", "2026-12-08 13:21", ALL_DAY, missing=3)
    assert answer["data"][-1]["time"] == "2026-12-08T13:05Z"
    assert "Recent bars may still be loading" in answer["stale_warning"]


def test_quotes_and_bars_on_a_saturday_beat_the_calendar(ask):
    """This broker does not call its coin crypto. In both cases bars from the last hour are missing."""
    coin = ("TONUSD", "CFD", "M5", "2026-12-12 12:01")
    answer, _ = ask(*coin, [("2026-12-12 00:00", "2026-12-13 00:00")], missing=12)
    assert answer["error_code"] == "data_fetch_candles_stale_data"

    answer, _ = ask(*coin, [("2026-12-12 00:00", "2026-12-12 11:00"), ("2026-12-12 12:00", "2026-12-13 00:00")])
    assert "no bar between 2026-12-12T11:00:00Z and 2026-12-12T12:00:00Z" in answer["stale_warning"]
    assert "market_status" not in answer

    # The bars end on Friday, but the last quote is half a minute old.
    answer, _ = ask(*coin, [("2026-12-11 12:00", "2026-12-12 12:00:30")], missing=169)
    assert "latest M5 bar opened at 2026-12-11T21:55:00Z" in answer["error"]


def test_old_bars_are_refused_if_the_terminal_has_lost_its_broker(ask):
    """Quotes and bars then stop together, just as in a pause."""
    eurusd = ("EURUSD", "Forex", "H1", "2026-12-08 13:20", [("2026-12-06 22:00", "2026-12-08 07:59")])

    answer, _ = ask(*eurusd, connected=False)
    assert answer["error_code"] == "data_fetch_candles_stale_data"
    assert "no connection to the broker" in answer["error"]

    answer, _ = ask(*eurusd, connected=False, allow_stale=True)
    assert answer["data"][-1]["time"] == "2026-12-08T07:00Z"

    answer, _ = ask(*eurusd)
    assert answer["data"][-1]["time"] == "2026-12-08T07:00Z"
