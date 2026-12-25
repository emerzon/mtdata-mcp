"""The PC clock is measured against the quotes, so that a wrong one neither ages nor revives a price."""

from inspect import unwrap

import numpy as np
import pytest

from mtdata.core.data import data_fetch_candles, data_fetch_ticks
from mtdata.core.data.requests import DataFetchCandlesRequest, DataFetchTicksRequest
from mtdata.utils import mt5
from mtdata.utils.market_metadata import build_tick_freshness_context
from mtdata.utils.mt5 import broker_now_epoch
from mtdata.utils.time import pc_clock_error, pc_clock_warning
from tests._terminal import HOUR, Terminal

TUESDAY = "2026-12-08 14:00:00"


def _terminal(monkeypatch, now: str = TUESDAY, *, pc_error: float = 0.0, **setting) -> Terminal:
    terminal = Terminal(now, pc_error=pc_error).add("EURUSD").add("USDSEK", every=40.0)
    return terminal.install(monkeypatch, **(setting or {"server_tz": "America/New_York+7"}))


@pytest.mark.parametrize("pc_error", [-300, -45, -20, 12, 60, 300])
@pytest.mark.parametrize("setting", [{"server_tz": "America/New_York+7"}, {"offset_minutes": 120}])
def test_the_next_quote_shows_how_wrong_the_pc_clock_is(monkeypatch, pc_error, setting):
    terminal = _terminal(monkeypatch, pc_error=pc_error, **setting)
    started = terminal.now

    assert broker_now_epoch() == pytest.approx(terminal.now, abs=0.5)
    assert terminal.now - started < 2
    word = "slow" if pc_error < 0 else "fast"
    assert f"The PC clock is {abs(pc_error)} s {word}. mtdata allows for that. To correct it, press 'Sync now'" in pc_clock_warning()


@pytest.mark.parametrize("pc_error", [-1.5, 0.0, 1.5])
def test_a_good_pc_clock_costs_no_wait_and_no_warning(monkeypatch, pc_error):
    terminal = _terminal(monkeypatch, pc_error=pc_error)
    started = terminal.now

    assert broker_now_epoch() == pytest.approx(started, abs=2)
    assert terminal.now == started
    assert pc_clock_warning() is None


def test_a_few_seconds_are_allowed_for_without_waiting_or_warning(monkeypatch):
    """A quote from the future proves at least its own lead. A clock that Windows sets every few hours can be that slow."""
    terminal = _terminal(monkeypatch, pc_error=-6)
    started = terminal.now

    assert broker_now_epoch() == pytest.approx(started, abs=1)
    assert terminal.now == started
    assert pc_clock_error() == pytest.approx(6, abs=1)
    assert pc_clock_warning() is None


def test_one_quiet_symbol_does_not_make_the_pc_clock_suspect(monkeypatch):
    terminal = _terminal(monkeypatch, "2026-12-08 14:00:39")
    started = terminal.now

    assert started - mt5.MT5Adapter().symbol_info_tick("USDSEK").time == 39
    assert terminal.now == started
    assert pc_clock_warning() is None


@pytest.mark.parametrize("pc_error", [-300, -45, 0])
def test_a_dead_feed_is_never_taken_for_a_slow_clock(monkeypatch, pc_error):
    """The last quote is 200 s old. Nothing arrives, so nothing shows whether the clock or the feed is wrong."""
    terminal = Terminal(TUESDAY, pc_error=pc_error).add("EURUSD", last_quote="2026-12-08 13:56:40")
    terminal.install(monkeypatch, server_tz="America/New_York+7")

    now = broker_now_epoch()

    assert now == pytest.approx(terminal.now + pc_error, abs=0.5)
    assert pc_clock_warning() is None
    quote = mt5.MT5Adapter().symbol_info_tick("EURUSD")
    context = build_tick_freshness_context("EURUSD", tick_epoch=quote.time, now_epoch=now)
    assert context["usable_for_live_trading"] is False


def test_a_quiet_night_without_forex_or_crypto_is_no_reason_to_wait(monkeypatch):
    terminal = Terminal("2026-12-08 21:05").add("TSLA.NAS", path="Stocks\\US", last_quote="2026-12-08 20:59:59")
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    started = terminal.now

    broker_now_epoch()

    assert terminal.now == started


def test_the_clock_is_checked_again_after_a_minute_and_after_every_correction(monkeypatch):
    terminal = _terminal(monkeypatch, pc_error=-45)
    broker_now_epoch()
    looks = terminal.calls.count("symbols_get")
    terminal.wait(30)
    assert broker_now_epoch() == pytest.approx(terminal.now, abs=0.5)
    assert terminal.calls.count("symbols_get") == looks

    # Windows corrects the clock.
    terminal.pc_error = 0.0
    assert broker_now_epoch() == pytest.approx(terminal.now, abs=0.5)
    assert pc_clock_warning() is None

    # It drifts away again.
    terminal.pc_error = -25.0
    terminal.wait(61)
    assert broker_now_epoch() == pytest.approx(terminal.now, abs=0.5)


@pytest.mark.parametrize("quotes_until", [None, "2026-12-08 14:00:05"])
@pytest.mark.parametrize("seconds_per_minute", [8, 2])
def test_it_is_noticed_when_windows_corrects_the_clock(monkeypatch, quotes_until, seconds_per_minute):
    """Small errors are corrected at once or little by little. Both are seen without another quote."""
    terminal = Terminal(TUESDAY, pc_error=-8).add("EURUSD", last_quote=quotes_until)
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    broker_now_epoch()
    assert pc_clock_error() == pytest.approx(8, abs=0.5)

    while terminal.pc_error < 0:
        terminal.pc_error += seconds_per_minute
        terminal.wait(61)
        assert broker_now_epoch() == pytest.approx(terminal.now, abs=0.5)

    assert pc_clock_error() == pytest.approx(0, abs=0.5)


def test_a_night_asleep_is_not_taken_for_a_corrected_clock(monkeypatch):
    """Some computers stop their steady clock while they sleep. The error of the PC clock is then unknown again."""
    terminal = Terminal("2026-12-11 21:30", pc_error=-20).add("EURUSD", last_quote="2026-12-11 21:59:59")
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    asleep = 0.0
    monkeypatch.setattr("time.monotonic", lambda: terminal.now - asleep)
    assert broker_now_epoch() == pytest.approx(terminal.now, abs=0.5)

    asleep = 12 * HOUR
    terminal.wait(asleep)  # to Saturday, when no quote shows the time

    assert broker_now_epoch() == terminal.now + terminal.pc_error
    assert pc_clock_warning() is None


def test_a_fixed_offset_that_summer_time_makes_wrong_is_noticed_while_running(monkeypatch):
    terminal = _terminal(monkeypatch, "2026-03-06 14:00", offset_minutes=120)
    adapter = mt5.MT5Adapter()
    adapter.copy_rates_from_pos("EURUSD", 16385, 0, 1)

    terminal.wait(4 * 24 * HOUR)

    with pytest.raises(mt5.MT5TimestampConfigurationError, match="180 minutes"):
        adapter.copy_rates_from_pos("EURUSD", 16385, 0, 1)


def test_the_last_minutes_are_no_future_for_a_clock_that_is_ten_minutes_slow(monkeypatch):
    terminal = _terminal(monkeypatch, pc_error=-600)
    terminal.add_bars("EURUSD", 1, list(np.arange(terminal.now - HOUR, terminal.now + 1, 30)))
    start = "2026-12-08T13:55:00Z"

    ticks = unwrap(data_fetch_ticks)(DataFetchTicksRequest(symbol="EURUSD", start=start, limit=3))
    candles = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="EURUSD", timeframe="M1", start=start, limit=3))

    assert ticks["count"] == candles["count"] == 3
    assert mt5.inspect_mt5_time_alignment("EURUSD")["status"] == "ok"


def test_a_wrong_pc_clock_does_not_change_the_rating_of_a_quote(monkeypatch):
    terminal = _terminal(monkeypatch, pc_error=-45)
    now = broker_now_epoch()
    quote = mt5.MT5Adapter().symbol_info_tick("EURUSD")

    context = build_tick_freshness_context("EURUSD", tick_epoch=quote.time, now_epoch=now)

    assert context["usable_for_live_trading"] is True
    assert context["data_age_seconds"] < 1.5
    assert "timestamp_warning" not in context
    assert mt5.terminal_warnings() == [{"code": "pc_clock_wrong", "message": pc_clock_warning()}]
    assert "The PC clock is 45 s slow." in pc_clock_warning()
    assert terminal.connected
