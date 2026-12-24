"""A terminal can run without a connection to its broker. It then goes on to answer with what it has stored."""

import json
from inspect import unwrap

import pytest

import mtdata.core.trading as trading
from mtdata.core import server, web_api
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


def test_health_checks_fail_without_a_broker(terminal):
    for check in (server._mcp_readiness_payload, web_api._readiness_payload):
        payload, status = check()
        assert (status, payload["ready"]) == (503, False)
        assert payload["components"]["mt5_connection"]["error_code"] == "mt5_broker_connection_error"
        terminal.connected = True
        assert check()[1] == 200
        terminal.connected = False


def test_the_terminal_is_not_started_again_with_every_call(terminal):
    """An attempt with a configured login can take half a minute."""
    for seconds, attempts in [(0, 1), (3, 1), (3, 1), (5, 2), (1, 2)]:
        terminal.wait(seconds)
        assert mt5.mt5_connection._ensure_connection() is True
        assert terminal.calls.count("initialize") == attempts
