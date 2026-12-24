"""Tests for trade place operations in mtdata.core.trading.

Covers:
- trade_place (dispatch logic)
- _place_market_order (MT5)
- _place_pending_order (MT5)
"""

import importlib
import math
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

# conftest.py installs this stand-in for every test of this file.
_mt5_stub = MagicMock()
_mt5_stub.ORDER_TYPE_BUY = 0
_mt5_stub.ORDER_TYPE_SELL = 1
_mt5_stub.ORDER_TYPE_BUY_LIMIT = 2
_mt5_stub.ORDER_TYPE_SELL_LIMIT = 3
_mt5_stub.ORDER_TYPE_BUY_STOP = 4
_mt5_stub.ORDER_TYPE_SELL_STOP = 5
_mt5_stub.TRADE_ACTION_DEAL = 1
_mt5_stub.TRADE_ACTION_PENDING = 5
_mt5_stub.TRADE_ACTION_SLTP = 6
_mt5_stub.TRADE_ACTION_MODIFY = 7
_mt5_stub.TRADE_ACTION_REMOVE = 8
_mt5_stub.TRADE_RETCODE_DONE = 10009
_mt5_stub.ORDER_TIME_GTC = 0
_mt5_stub.ORDER_TIME_SPECIFIED = 2
_mt5_stub.ORDER_FILLING_IOC = 1
_mt5_stub.POSITION_TYPE_BUY = 0
_mt5_stub.POSITION_TYPE_SELL = 1

from mtdata.core.trading import trade_place as _trade_place_tool
from mtdata.core.trading.orders import (
    _send_order_with_fill_mode_retry,
)
from mtdata.core.trading.requests import TradePlaceRequest

# ===================================================================
# Helpers
# ===================================================================

def trade_place(**kwargs):
    raw_output = bool(kwargs.pop("__cli_raw", False))
    request = kwargs.pop("request", None)
    if request is None:
        request = TradePlaceRequest(**kwargs)
    return _trade_place_tool(request=request, __cli_raw=raw_output)


def _unwrap_mcp(result):
    """MCP tool decorator serialises dicts to strings; return the raw dict
    when the underlying function is patched to return one, otherwise return
    the string for assertion with ``in``."""
    if isinstance(result, dict):
        return result
    return str(result)


def _sym(
    volume_min=0.01,
    volume_max=100.0,
    volume_step=0.01,
    point=0.00001,
    digits=5,
    visible=True,
    trade_contract_size=100000,
    trade_tick_value=1.0,
    trade_tick_size=0.00001,
):
    """Create a mock symbol_info object."""
    return SimpleNamespace(
        volume_min=volume_min,
        volume_max=volume_max,
        volume_step=volume_step,
        point=point,
        digits=digits,
        visible=visible,
        trade_contract_size=trade_contract_size,
        trade_tick_value=trade_tick_value,
        trade_tick_size=trade_tick_size,
        symbol="EURUSD",
    )


def _tick(bid=1.10000, ask=1.10020):
    return SimpleNamespace(bid=bid, ask=ask, time_msc=time.time() * 1000.0)


def _ready_account(mt5):
    mt5.account_info.return_value = SimpleNamespace(
        trade_allowed=True, trade_expert=True, equity=10000., margin=0., margin_free=10000.,
    )
    mt5.terminal_info.return_value = SimpleNamespace(
        trade_allowed=True, tradeapi_disabled=False, connected=True,
    )


def _order_result(retcode=10009, deal=1, order=1, volume=0.01, price=1.1,
                  bid=1.1, ask=1.1002, comment="done", request_id=1):
    return SimpleNamespace(
        retcode=retcode, deal=deal, order=order, volume=volume,
        price=price, bid=bid, ask=ask, comment=comment, request_id=request_id,
    )


def _position(ticket=1, symbol="EURUSD", type_=0, volume=0.01,
              price_open=1.1, sl=1.09, tp=1.12, profit=50.0,
              price_current=1.105, comment="", magic=234000,
              time=1700000000, time_update=1700000000, swap=0.0,
              identifier=None, position_id=None, order=None, deal=None):
    return SimpleNamespace(
        ticket=ticket, symbol=symbol, type=type_, volume=volume,
        price_open=price_open, sl=sl, tp=tp, profit=profit,
        price_current=price_current, comment=comment, magic=magic,
        time=time, time_update=time_update, swap=swap,
        identifier=identifier, position_id=position_id, order=order, deal=deal,
        _asdict=lambda: {
            "ticket": ticket, "symbol": symbol, "type": type_, "volume": volume,
            "price_open": price_open, "sl": sl, "tp": tp, "profit": profit,
            "price_current": price_current, "comment": comment, "magic": magic,
            "time": time, "time_update": time_update, "swap": swap,
            "identifier": identifier, "position_id": position_id, "order": order, "deal": deal,
        },
    )


def test_place_does_not_retry_fill_mode_after_timeout():
    mt5 = MagicMock()
    mt5.TRADE_RETCODE_DONE = 10009
    mt5.TRADE_RETCODE_DONE_PARTIAL = 10010
    mt5.TRADE_RETCODE_PLACED = 10008
    mt5.TRADE_RETCODE_TIMEOUT = 10012
    mt5.TRADE_RETCODE_INVALID_FILL = 10030
    mt5.retcode_name.side_effect = lambda value: str(value)
    mt5.order_send.side_effect = [
        _order_result(retcode=10012, comment="timeout"),
        _order_result(),
    ]

    result, _, attempts, _ = _send_order_with_fill_mode_retry(
        mt5, {"type_filling": 1}, symbol_info=None
    )

    assert result.retcode == 10012
    assert len(attempts) == 1
    assert mt5.order_send.call_count == 1


def test_place_retries_fill_mode_only_after_invalid_fill():
    mt5 = MagicMock()
    mt5.TRADE_RETCODE_DONE = 10009
    mt5.TRADE_RETCODE_DONE_PARTIAL = 10010
    mt5.TRADE_RETCODE_PLACED = 10008
    mt5.TRADE_RETCODE_INVALID_FILL = 10030
    mt5.ORDER_FILLING_FOK = 0
    mt5.ORDER_FILLING_IOC = 1
    mt5.ORDER_FILLING_RETURN = 2
    mt5.retcode_name.side_effect = lambda value: str(value)
    mt5.order_send.side_effect = [
        _order_result(retcode=10030, comment="invalid fill"),
        _order_result(),
    ]

    result, _, attempts, _ = _send_order_with_fill_mode_retry(
        mt5, {"type_filling": 1}, symbol_info=None
    )

    assert result.retcode == 10009
    assert len(attempts) == 2
    assert mt5.order_send.call_count == 2


# Patch MT5 connection helpers to avoid real terminal access in tests
@pytest.fixture(autouse=True)
def _bypass_auto_connect(monkeypatch):
    """Neutralize MT5 connection guards so no real terminal access is needed."""
    passthrough = lambda fn=None, **kw: fn if fn else (lambda f: f)
    monkeypatch.setattr("mtdata.core.trading.gateway.ensure_mt5_connection_or_raise", lambda: None)
    monkeypatch.setattr("mtdata.core.trading.gateway.ensure_mt5_connection_or_raise", lambda: None)
    for module_name in [
        "mtdata.core.trading.account",
        "mtdata.core.trading.execution",
        "mtdata.core.trading.orders",
        "mtdata.core.trading.positions",
        "mtdata.core.trading.risk",
        "mtdata.core.trading.validation",
    ]:
        module = importlib.import_module(module_name)
        if hasattr(module, "ensure_mt5_connection_or_raise"):
            monkeypatch.setattr(f"{module_name}.ensure_mt5_connection_or_raise", lambda: None)
    return passthrough


# ===================================================================
#  trade_place  (dispatch / validation – no MT5 calls for validation errors)
# ===================================================================

class TestTradePlace:

    def test_missing_symbol(self):
        with pytest.raises(ValidationError, match="symbol"):
            trade_place(symbol=None, volume=0.01, order_type="BUY")

    def test_missing_volume(self):
        with pytest.raises(ValidationError, match="volume"):
            trade_place(symbol="EURUSD", volume=None, order_type="BUY")

    def test_missing_order_type(self):
        with pytest.raises(ValidationError, match="order_type"):
            trade_place(symbol="EURUSD", volume=0.01, order_type=None)

    def test_all_missing(self):
        with pytest.raises(ValidationError, match="Field required"):
            trade_place()

    def test_empty_order_type_string(self):
        with pytest.raises(ValidationError, match="order_type"):
            trade_place(symbol="EURUSD", volume=0.01, order_type="  ")

    def test_invalid_order_type(self):
        with pytest.raises(ValidationError, match="order_type"):
            trade_place(symbol="EURUSD", volume=0.01, order_type="GARBAGE")

    def test_pending_without_price_returns_error(self):
        result = _unwrap_mcp(trade_place(symbol="EURUSD", volume=0.01, order_type="BUY_LIMIT", price=None))
        assert "price" in result.lower()

    def test_invalid_expiration_returns_error(self):
        result = _unwrap_mcp(trade_place(
            symbol="EURUSD", volume=0.01, order_type="BUY_LIMIT",
            price=1.09, expiration="not-a-date-at-all-xyz",
        ))
        assert "error" in result.lower() or "unsupported" in result.lower()

    @patch("mtdata.core.trading._place_market_order")
    def test_dispatches_to_market(self, mock_market):
        mock_market.return_value = {"retcode": 10009}
        trade_place(
            symbol="EURUSD",
            volume=0.01,
            order_type="BUY",
            require_stop_loss=False,
            dry_run=False,
        )
        mock_market.assert_called_once()

    @patch("mtdata.core.trading._place_pending_order")
    def test_dispatches_to_pending_explicit_type(self, mock_pending):
        mock_pending.return_value = {"success": True}
        trade_place(
            symbol="EURUSD",
            volume=0.01,
            order_type="BUY_LIMIT",
            price=1.09,
            require_stop_loss=False,
            dry_run=False,
        )
        mock_pending.assert_called_once()
