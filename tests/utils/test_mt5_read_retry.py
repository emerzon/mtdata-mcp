"""How often bars are read, and how fast one after another."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mtdata.services.data_service import fetch_history_frame
from mtdata.utils import mt5 as mt5_mod
from tests._terminal import HOUR, Terminal


@pytest.fixture
def terminal(monkeypatch):
    """A terminal that fails to answer any request for bars."""
    terminal = Terminal("2026-12-08 13:20").add("EURUSD")
    terminal.add_bars("EURUSD", terminal.TIMEFRAME_H1, [terminal.now - age * HOUR for age in range(60)])
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    terminal.reads, terminal.failures = 0, 1000
    answer = terminal.copy_rates_from

    def copy_rates_from(*args):
        terminal.reads += 1
        return answer(*args) if terminal.reads > terminal.failures else None

    terminal.copy_rates_from = copy_rates_from
    return terminal


@pytest.mark.parametrize(("error", "reads", "pauses"), [
    (-2, 1, 0.0),  # wrong parameters
    (1, 2, 0.5),  # no error is named, the history may be loading
    (-4, 2, 0.5),  # no history
    (-10_004, 3, 1.5),  # the terminal cannot be reached
])
def test_a_failed_read_is_repeated_only_if_that_can_help(terminal, error, reads, pauses):
    terminal.last_error = lambda: (error, "a text")
    mt5_mod.mt5.symbol_info("EURUSD")
    started = terminal.now

    assert mt5_mod.mt5.copy_rates_from("EURUSD", terminal.TIMEFRAME_H1, terminal.now, 5) is None
    assert terminal.reads == reads
    assert terminal.now - started == pytest.approx(pauses, abs=0.2)


def test_the_history_loader_adds_no_attempts_of_its_own(terminal):
    with pytest.raises(RuntimeError, match="Failed to get rates"):
        fetch_history_frame("EURUSD", "H1", 5)
    assert terminal.reads == 2


def test_who_reads_many_symbols_asks_once_and_comes_back_later(terminal):
    started = terminal.now
    with pytest.raises(RuntimeError, match="Failed to get rates"):
        fetch_history_frame("EURUSD", "H1", 5, retry=False)
    assert terminal.reads == 1
    assert terminal.now - started < 0.2


def test_the_second_attempt_can_succeed(terminal):
    terminal.failures = 1
    assert len(fetch_history_frame("EURUSD", "H1", 5)) == 5


def test_a_lost_session_is_connected_again_before_the_next_attempt(terminal):
    mt5_mod.mt5_connection._ensure_connection()
    terminal.failures, terminal.connected = 1, False

    assert len(mt5_mod.mt5.copy_rates_from("EURUSD", terminal.TIMEFRAME_H1, terminal.now, 5)) == 5
    assert terminal.calls.count("initialize") == 2


def test_concurrent_reads_respect_minimum_spacing():
    read_at: list[float] = []
    module = SimpleNamespace(copy_rates_from_pos=lambda *_args: read_at.append(time.monotonic()) or [])

    with (
        patch.object(mt5_mod.MT5Adapter, "_module", lambda _self: module),
        patch.object(mt5_mod, "_terminal_mode", return_value="native_utc"),
        patch.object(mt5_mod, "_MT5_READ_MIN_SPACING", 0.02),
    ):
        threads = [
            threading.Thread(target=mt5_mod.MT5Adapter().copy_rates_from_pos, args=("EURUSD", 1, 0, 5))
            for _ in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    read_at.sort()
    assert len(read_at) == 3
    assert min(later - earlier for earlier, later in zip(read_at, read_at[1:])) >= 0.015


def test_the_pause_between_two_reads_leaves_the_terminal_to_others():
    """It was slept with the lock that every call needs. While eight threads read bars, a close took 900 ms instead of 1."""
    module = SimpleNamespace(copy_rates_from_pos=lambda *_args: [], account_info=lambda: "the account")
    with (
        patch.object(mt5_mod.MT5Adapter, "_module", lambda _self: module),
        patch.object(mt5_mod, "_terminal_mode", return_value="native_utc"),
        patch.object(mt5_mod, "_MT5_READ_MIN_SPACING", 1.0),
    ):
        adapter = mt5_mod.MT5Adapter()
        adapter.copy_rates_from_pos("EURUSD", 1, 0, 5)
        second = threading.Thread(target=adapter.copy_rates_from_pos, args=("EURUSD", 1, 0, 5))
        second.start()
        time.sleep(0.2)
        asked = time.monotonic()
        assert adapter.account_info() == "the account"
        assert time.monotonic() - asked < 0.4
        second.join()


class TestEnforceReadSpacing:
    """Verify minimum-spacing enforcement between reads."""

    def test_no_sleep_when_spacing_already_elapsed(self):
        mt5_mod._mt5_last_read_ts = 0.0  # ancient timestamp
        with patch.object(mt5_mod, "_MT5_READ_MIN_SPACING", 0.01):
            start = time.monotonic()
            mt5_mod._enforce_read_spacing()
            elapsed = time.monotonic() - start
        assert elapsed < 0.05  # no significant sleep

    def test_sleeps_to_honour_minimum_spacing(self):
        mt5_mod._mt5_last_read_ts = time.monotonic()
        with patch.object(mt5_mod, "_MT5_READ_MIN_SPACING", 0.15):
            start = time.monotonic()
            mt5_mod._enforce_read_spacing()
            elapsed = time.monotonic() - start
        assert elapsed >= 0.10  # slept at least most of the gap

    def test_updates_last_read_timestamp(self):
        mt5_mod._mt5_last_read_ts = 0.0
        with patch.object(mt5_mod, "_MT5_READ_MIN_SPACING", 0.0):
            mt5_mod._enforce_read_spacing()
        assert mt5_mod._mt5_last_read_ts > 0.0


class TestSymbolCandlePriceBasis:
    def test_chart_mode_int_and_string(self):
        from types import SimpleNamespace

        assert mt5_mod.symbol_candle_price_basis(SimpleNamespace(chart_mode=0)) == "bid"
        assert mt5_mod.symbol_candle_price_basis(SimpleNamespace(chart_mode=1)) == "last_trade"
        assert mt5_mod.symbol_candle_price_basis(
            SimpleNamespace(chart_mode="SYMBOL_CHART_MODE_BID")
        ) == "bid"
        assert mt5_mod.symbol_candle_price_basis(
            SimpleNamespace(chart_mode="SYMBOL_CHART_MODE_LAST")
        ) == "last_trade"
        assert mt5_mod.symbol_candle_price_basis(SimpleNamespace()) == "broker_chart_price"
        assert mt5_mod.symbol_candle_price_basis(None) == "broker_chart_price"

    def test_lookup_by_symbol_name(self):
        from types import SimpleNamespace

        with patch.object(
            mt5_mod,
            "get_symbol_info_cached",
            return_value=SimpleNamespace(chart_mode=1),
        ):
            assert mt5_mod.symbol_candle_price_basis_for("AAPL") == "last_trade"
        assert mt5_mod.symbol_candle_price_basis_for("") == "broker_chart_price"
        with patch.object(mt5_mod, "get_symbol_info_cached", side_effect=RuntimeError("offline")):
            assert mt5_mod.symbol_candle_price_basis_for("EURUSD") == "broker_chart_price"
