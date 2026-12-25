"""Hidden symbols are switched on for a moment. Other mtdata processes must neither see that nor wait for long."""

import os
import time
from inspect import unwrap

import pytest
from filelock import FileLock

import mtdata.core.trading as trading
from mtdata.analytics.requests import MarketRelativeStrengthRequest
from mtdata.core.analytics import market_relative_strength
from mtdata.core.data import data_fetch_candles
from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.core.market_depth import market_ticker
from mtdata.core.symbols import symbols_list, symbols_top_markets
from mtdata.core.trading.requests import TradeGetOpenRequest
from mtdata.utils import mt5
from tests._terminal import HOUR, Terminal


@pytest.fixture
def other_process():
    """The lock as another process has it: with a handle of its own on the same file."""
    return FileLock(os.environ["MTDATA_SYMBOL_VISIBILITY_LOCK"], timeout=0, thread_local=False)


@pytest.fixture
def terminal(monkeypatch):
    terminal = Terminal("2026-12-08 13:20").add("EURUSD").add("GBPJPY", visible=False)
    for name in ("EURUSD", "GBPJPY"):
        terminal.add_bars(name, terminal.TIMEFRAME_H1, [terminal.now - age * HOUR for age in range(60)])
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    monkeypatch.setattr(mt5, "_VISIBILITY_LOCK_TIMEOUT", 0.2)
    return terminal


def _others_must_wait(other_process) -> bool:
    try:
        with other_process:
            return False
    except TimeoutError:
        return True


@pytest.mark.parametrize(("symbol", "hidden"), [("EURUSD", False), ("GBPJPY", True)])
def test_only_a_hidden_symbol_keeps_others_waiting(terminal, other_process, symbol, hidden):
    with mt5.symbol_history_guard(symbol) as (error, _info):
        assert error is None
        assert terminal.symbols[symbol].visible is True
        assert _others_must_wait(other_process) is hidden
    assert terminal.symbols[symbol].visible is not hidden
    assert not _others_must_wait(other_process)


@pytest.mark.parametrize("read", [
    lambda: unwrap(market_ticker)(symbol="GBPJPY"),
    lambda: unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="GBPJPY", timeframe="H1", limit=5)),
])
def test_tools_read_hidden_symbols_under_the_lock(terminal, other_process, read, monkeypatch):
    """The candles need no quote if the newest one is there, so the reads of bars count as well."""
    seen = []

    def watched(real):
        def read_from_terminal(name, *arguments):
            if name == "GBPJPY" and terminal.symbols[name].visible:
                seen.append(_others_must_wait(other_process))
            return real(name, *arguments)
        return read_from_terminal

    for name in ("symbol_info_tick", "copy_rates_from"):
        monkeypatch.setattr(terminal, name, watched(getattr(terminal, name)))
    assert read()["success"] is True
    assert seen and all(seen)
    assert terminal.symbols["GBPJPY"].visible is False


@pytest.fixture
def turns(terminal, other_process, monkeypatch):
    """The pauses in which another process could take the lock. It looks 20 times a second whether it is free."""
    pauses = []

    def sleep(seconds):
        if not _others_must_wait(other_process):
            pauses.append(seconds)
        terminal.wait(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    return pauses


@pytest.mark.parametrize("read", [
    lambda: unwrap(symbols_top_markets)(universe="all", rank_by="spread"),
    lambda: unwrap(market_relative_strength)(MarketRelativeStrengthRequest(symbols="EURUSD,GBPJPY,USDCHF")),
])
def test_others_get_a_turn_between_two_hidden_symbols(terminal, turns, read):
    """Who read one hidden symbol after the other took the lock again at once, so all others waited until the end."""
    terminal.add("USDCHF", visible=False)
    for name in terminal.symbols:
        terminal.add_bars(name, terminal.TIMEFRAME_H1, [terminal.now - age * HOUR for age in range(400)])

    assert "error" not in read()

    assert turns.count(mt5._PAUSE_FOR_OTHERS) >= 2


def test_the_first_quote_of_a_hidden_symbol_is_noticed_soon(terminal):
    """It comes after 43 ms. Whoever looked again only after 200 ms read a third as many symbols in the same time."""
    asked = terminal.now
    with mt5._symbol_ready_guard("GBPJPY") as (error, _info):
        assert error is None and terminal.symbol_info_tick("GBPJPY").bid > 0
        assert terminal.now - asked < 0.07


def test_a_visible_symbol_costs_no_pause(turns):
    with mt5.symbol_history_guard("EURUSD"):
        pass
    assert turns == []


def test_a_process_that_holds_the_lock_for_long_is_named(terminal, other_process):
    with other_process:
        candles = unwrap(data_fetch_candles)(DataFetchCandlesRequest(symbol="GBPJPY", timeframe="H1", limit=5))
        symbols = unwrap(symbols_list)(universe="visible")
        # Reading positions switches no symbol on.
        positions = unwrap(trading.trade_get_open)(TradeGetOpenRequest(symbol="EURUSD"))

    for answer in (candles, symbols):
        assert "Another mtdata process has been reading a hidden symbol" in answer["error"]
    assert "error" not in positions
    assert terminal.symbols["GBPJPY"].visible is False


def test_open_positions_of_an_unknown_symbol(terminal):
    answer = unwrap(trading.trade_get_open)(TradeGetOpenRequest(symbol="EURUSDX"))
    assert answer["error_code"] == "symbol_not_found"


def test_a_failure_does_not_keep_the_lock(terminal, other_process):
    with pytest.raises(ValueError, match="broken"), mt5.symbol_history_guard("GBPJPY"):
        raise ValueError("broken")
    assert terminal.symbols["GBPJPY"].visible is False
    assert not _others_must_wait(other_process)
