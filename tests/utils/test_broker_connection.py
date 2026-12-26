"""A terminal can run without a connection to its broker. It then goes on to answer with what it has stored."""

import json
from inspect import unwrap
from unittest.mock import Mock

import pytest

import mtdata.core.trading as trading
from mtdata.core import mt5_gateway, server, web_api
from mtdata.core.data import data_fetch_candles, data_fetch_ticks
from mtdata.core.market_depth import market_ticker
from mtdata.core.market_status import market_status
from mtdata.core.symbols import market_scan, symbols_describe, symbols_top_markets
from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradeModifyRequest,
    TradePlaceRequest,
)
from mtdata.utils import mt5
from tests._terminal import HOUR, Terminal, utc

WARNING = "no connection to the broker (first noticed at 2026-12-08 13:20 UTC)"


@pytest.fixture
def terminal(monkeypatch):
    """The broker was lost ten seconds ago."""
    terminal = Terminal("2026-12-08 13:20:10").add("EURUSD", last_quote="2026-12-08 13:20:00")
    terminal.add_bars("EURUSD", terminal.TIMEFRAME_H1, [terminal.now - age * HOUR for age in range(60)])
    terminal.positions = [terminal.row(
        "Position", ticket=7, time=utc("2026-12-08 10:00"), time_update=utc("2026-12-08 10:00"), type=0, magic=0,
        identifier=7, reason=0, volume=0.1, price_open=1.1, sl=0.0, tp=0.0, price_current=1.1, swap=0.0, profit=0.0,
        symbol="EURUSD", comment="", external_id="",
    )]
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    terminal.connected = False
    return terminal


ANSWERS = {
    "candles": lambda: data_fetch_candles(symbol="EURUSD", timeframe="H1", limit=5),
    "ticks": lambda: data_fetch_ticks(symbol="EURUSD", limit=5),
    "ticker": lambda: market_ticker(symbol="EURUSD"),
    "status": lambda: market_status(symbol="EURUSD"),
    "describe": lambda: symbols_describe(symbol="EURUSD"),
    "scan": lambda: market_scan(symbols="EURUSD"),
    "top markets": lambda: symbols_top_markets(rank_by="spread"),
    "positions": lambda: trading.trade_get_open(),
}


@pytest.mark.parametrize("answer", ANSWERS.values(), ids=ANSWERS)
def test_answers_say_that_the_terminal_has_no_broker(terminal, answer):
    text = json.dumps(answer())
    assert text.count(WARNING) == 1 and "success: false" not in text

    terminal.connected = True
    assert "no connection to the broker" not in json.dumps(answer())


def test_no_position_can_be_opened_without_a_broker(terminal):
    status = unwrap(market_status)(symbol="EURUSD", detail="full")
    assert (status["can_open_new_positions"], status["reason"]) == (False, "no_broker_connection")
    assert unwrap(market_ticker)(symbol="EURUSD")["usable_for_live_trading"] is False


@pytest.mark.parametrize(("tool", "request_"), [
    (trading.trade_place, TradePlaceRequest(
        symbol="EURUSD", volume=0.1, order_type="BUY", stop_loss=1.0, take_profit=1.2, dry_run=False)),
    (trading.trade_place, TradePlaceRequest(
        symbol="EURUSD", volume=0.1, order_type="BUY_LIMIT", price=1.05, stop_loss=1.0, take_profit=1.2, dry_run=False)),
    (trading.trade_modify, TradeModifyRequest(ticket=7, stop_loss=1.0, dry_run=False)),
    (trading.trade_close, TradeCloseRequest(ticket=7, dry_run=False)),
])
def test_orders_are_refused_before_they_are_sent(terminal, tool, request_):
    answer = unwrap(tool)(request_)
    assert answer["error_code"] == "mt5_broker_connection_error"
    assert WARNING in answer["error"]
    assert terminal.sent == []


PROBES = (server._mcp_readiness_payload, web_api._readiness_payload)


def test_health_checks_fail_without_a_broker(terminal, monkeypatch):
    monkeypatch.setattr(mt5_gateway, "terminal_is_running", lambda: True)
    for check in PROBES:
        payload, status = check()
        assert (status, payload["ready"]) == (503, False)
        assert payload["components"]["mt5_connection"]["error_code"] == "mt5_broker_connection_error"
        terminal.connected = True
        assert check()[1] == 200
        terminal.connected = False


@pytest.mark.parametrize("check", PROBES)
def test_a_health_check_never_starts_a_closed_terminal(terminal, monkeypatch, check):
    """A monitor, or a website that showed its address as an image, opened MetaTrader and the robots on its charts again."""
    monkeypatch.setattr(mt5_gateway, "terminal_is_running", lambda: False)
    terminal.connected = True
    payload, status = check()
    assert (status, payload["components"]["mt5_connection"]["error_code"]) == (503, "mt5_connection_error")
    assert "initialize" not in terminal.calls

    market_ticker(symbol="EURUSD")  # Tools start it, because an unattended computer needs that.
    assert "initialize" in terminal.calls
    assert check()[1] == 200


@pytest.mark.parametrize(("pipes", "running"), [
    (["lsass", "MT5.Terminal.9F8E7D"], True), (["lsass", "MT5.Tester.9F8E7D"], False), (OSError(), False),
])
def test_a_running_terminal_shows_in_the_names_of_the_pipes(monkeypatch, pipes, running):
    # A pipe of our own with such a name could mislead the programs that trade on this computer.
    monkeypatch.setattr(mt5.os, "listdir", Mock(side_effect=[pipes]))
    assert mt5.terminal_is_running() is running


@pytest.mark.parametrize("login_works", [True, False])
def test_a_lost_broker_does_not_block_every_call(terminal, monkeypatch, login_works):
    """A new login can take half a minute, and it fails as long as the broker cannot be reached."""
    for name, value in {"get_login": 1, "get_password": "secret", "get_server": "Made-Up", "credential_state": "complete"}.items():
        monkeypatch.setattr(mt5.mt5_config, name, lambda value=value: value)
    terminal.connected = True
    mt5.ensure_mt5_connection_or_raise()
    terminal.connected = False
    terminal.initialize = lambda **_login: (terminal.wait(30), terminal.calls.append("initialize"), login_works)[-1]

    for seconds, attempts in [(0, 2), (3, 2), (50, 2), (8, 3), (1, 3)]:
        terminal.wait(seconds)
        mt5.ensure_mt5_connection_or_raise()
        assert WARNING.partition(" (")[0] in mt5.broker_connection_warning()
        assert terminal.calls.count("initialize") == attempts

    terminal.connected = True
    mt5.ensure_mt5_connection_or_raise()
    assert mt5.broker_connection_warning() is None


def test_a_terminal_that_is_gone_is_named_as_before(terminal):
    terminal.connected = True
    mt5.ensure_mt5_connection_or_raise()
    terminal.initialize, terminal.terminal_info = (lambda **_login: False), (lambda: None)
    with pytest.raises(mt5.MT5ConnectionError, match="Ensure MT5 terminal is running"):
        mt5.ensure_mt5_connection_or_raise()


def test_a_terminal_can_be_named_by_its_path(monkeypatch):
    """With several terminals, or a portable one, MetaTrader's package can find the wrong one, or none."""
    asked = []
    terminal = Terminal("2026-12-08 13:20:10").add("EURUSD")
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    monkeypatch.setattr(terminal, "initialize", lambda *args, **_options: asked.append(args) or True)
    for path in (r"D:\\Portable\\terminal64.exe", None):
        monkeypatch.setattr(mt5.mt5_config, "terminal_path", path)
        assert mt5.MT5Connection()._ensure_connection()
    assert asked == [(r"D:\\Portable\\terminal64.exe",), ()]


@pytest.mark.parametrize(("ask", "named"), [(1.1001, False), (1.13, True)])
def test_a_spread_that_costs_a_percent_is_named(monkeypatch, ask, named):
    """usable_for_live_trading only judges the age of the quote, and LTCUSD with a spread of 2.6% passed without a word."""
    terminal = Terminal("2026-12-08 13:20:10").add("EURUSD")
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    quote = terminal.symbol_info_tick
    monkeypatch.setattr(terminal, "symbol_info_tick", lambda name: quote(name)._replace(bid=1.1, ask=ask))
    monkeypatch.setattr(terminal, "copy_ticks_range", lambda *_args: None)
    answer = market_ticker("EURUSD", json=True)
    assert (answer["ask"], "wide_spread" in str(answer.get("warnings"))) == (ask, named)
