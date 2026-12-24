"""Tests for input validation and normalization in mtdata.core.trading.

Covers:
- _normalize_order_type_input (pure)
- _server_time_naive_to_mt5_timestamp (pure)
- _to_server_time_naive (config-dependent)
- _validate_volume (pure with symbol_info)
- _validate_deviation (pure)
"""

import importlib
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import MagicMock, patch

import pytest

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

from pydantic import ValidationError

from mtdata.core.trading import time, validation
from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradeHistoryRequest,
    TradePlaceRequest,
)
from mtdata.core.trading.time import (
    _server_time_naive_to_mt5_timestamp,
    _to_server_time_naive,
)
from mtdata.core.trading.use_cases import run_trade_place
from mtdata.core.trading.validation import (
    _candidate_fill_modes,
    _normalize_protection_level,
    _protection_level_tolerance,
    _protection_levels_match,
    _validate_deviation,
    _validate_volume,
)

# ===================================================================
# Helpers
# ===================================================================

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


def test_validation_type_hints_resolve_union_annotations():
    hints = get_type_hints(_validate_volume)

    assert "volume" in hints


def test_candidate_fill_modes_decodes_symbol_filling_bitmask():
    mt5 = SimpleNamespace(
        SYMBOL_FILLING_FOK=1,
        SYMBOL_FILLING_IOC=2,
        SYMBOL_FILLING_RETURN=4,
        ORDER_FILLING_FOK=0,
        ORDER_FILLING_IOC=1,
        ORDER_FILLING_RETURN=2,
    )
    symbol_info = SimpleNamespace(filling_mode=mt5.SYMBOL_FILLING_IOC)

    assert _candidate_fill_modes(mt5, symbol_info) == [
        mt5.ORDER_FILLING_IOC,
        mt5.ORDER_FILLING_FOK,
        mt5.ORDER_FILLING_RETURN,
    ]


# ===================================================================
#  _normalize_order_type_input  (pure)
# ===================================================================

# ===================================================================
#  _server_time_naive_to_mt5_timestamp (pure)
# ===================================================================

class TestServerTimeNaiveToMT5Timestamp:

    def test_epoch_zero(self):
        assert _server_time_naive_to_mt5_timestamp(datetime(1970, 1, 1)) == 0

    def test_known_timestamp(self):
        dt = datetime(2024, 1, 1, 0, 0, 0)
        expected = int((dt - datetime(1970, 1, 1)).total_seconds())
        assert _server_time_naive_to_mt5_timestamp(dt) == expected

    def test_strips_tzinfo(self):
        dt = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        result = _server_time_naive_to_mt5_timestamp(dt)
        expected = int((datetime(2024, 6, 15, 12, 0, 0) - datetime(1970, 1, 1)).total_seconds())
        assert result == expected

    def test_truncates_microseconds(self):
        dt = datetime(2024, 1, 1, 0, 0, 0, 500000)
        result = _server_time_naive_to_mt5_timestamp(dt)
        assert result == int((datetime(2024, 1, 1) - datetime(1970, 1, 1)).total_seconds())

    @patch("mtdata.core.trading.time.mt5_config")
    def test_applies_server_offset_when_datetime_is_server_local(self, mock_cfg):
        mock_cfg.get_server_tz.return_value = None
        mock_cfg.get_time_offset_seconds.return_value = 7200

        dt = datetime(2024, 1, 1, 14, 0, 0)
        result = _server_time_naive_to_mt5_timestamp(dt)

        expected = int(datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp())
        assert result == expected


# ===================================================================
#  _to_server_time_naive (config-dependent)
# ===================================================================

class TestToServerTimeNaive:

    @patch("mtdata.core.trading.time.mt5_config")
    def test_naive_utc_no_tz_config(self, mock_config):
        mock_config.get_server_tz.side_effect = Exception("no tz")
        mock_config.get_client_tz.side_effect = Exception("no tz")
        mock_config.get_time_offset_seconds.return_value = 0
        dt = datetime(2024, 1, 1, 12, 0, 0)
        result = _to_server_time_naive(dt)
        assert result.tzinfo is None
        assert result == datetime(2024, 1, 1, 12, 0, 0)

    @patch("mtdata.core.trading.time.mt5_config")
    def test_applies_offset_seconds(self, mock_config):
        mock_config.get_server_tz.return_value = None
        mock_config.get_client_tz.return_value = None
        mock_config.get_time_offset_seconds.return_value = 3600  # +1h
        dt = datetime(2024, 1, 1, 12, 0, 0)
        result = _to_server_time_naive(dt)
        assert result.tzinfo is None
        assert result == datetime(2024, 1, 1, 13, 0, 0)

    @patch("mtdata.core.trading.time.mt5_config")
    def test_aware_input_without_tz_config(self, mock_config):
        mock_config.get_server_tz.return_value = None
        mock_config.get_client_tz.return_value = None
        mock_config.get_time_offset_seconds.return_value = 0
        dt = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        result = _to_server_time_naive(dt)
        assert result.tzinfo is None
        # With no configured server timezone/offset, aware input is normalized to UTC.
        assert result == datetime(2024, 1, 1, 12, 0, 0)


# ===================================================================
#  _validate_volume (pure with symbol_info mock)
# ===================================================================

class TestValidateVolume:

    def test_valid_volume(self):
        vol, err = _validate_volume(0.05, _sym())
        assert err is None and vol == 0.05

    def test_non_numeric(self):
        vol, err = _validate_volume("abc", _sym())
        assert vol is None and "numeric" in err

    def test_zero_volume(self):
        vol, err = _validate_volume(0, _sym())
        assert vol is None and "positive" in err

    def test_negative_volume(self):
        vol, err = _validate_volume(-1, _sym())
        assert vol is None and "positive" in err

    def test_inf_volume(self):
        vol, err = _validate_volume(float("inf"), _sym())
        assert vol is None and "positive" in err or "finite" in err

    def test_nan_volume(self):
        vol, err = _validate_volume(float("nan"), _sym())
        assert vol is None

    def test_below_min(self):
        vol, err = _validate_volume(0.001, _sym(volume_min=0.01))
        assert vol is None and ">= 0.01" in err

    def test_above_max(self):
        vol, err = _validate_volume(200, _sym(volume_max=100))
        assert vol is None and "<= 100" in err

    def test_misaligned_step(self):
        vol, err = _validate_volume(0.015, _sym(volume_step=0.01))
        assert vol is None
        assert err == "volume must align to step 0.01. Try 0.01"

    def test_step_rounding_accepted(self):
        vol, err = _validate_volume(0.10, _sym(volume_step=0.01))
        assert err is None

    def test_step_alignment_without_lower_aligned_value_reports_minimum(self):
        vol, err = _validate_volume(0.005, _sym(volume_min=None, volume_step=0.01))
        assert vol is None
        assert err == "volume must align to step 0.01. Minimum aligned volume is 0.01"

    def test_none_constraints_accepted(self):
        si = SimpleNamespace(volume_min=None, volume_max=None, volume_step=None)
        vol, err = _validate_volume(5.0, si)
        assert err is None and vol == 5.0

    def test_zero_min_ignored(self):
        si = _sym(volume_min=0)
        vol, err = _validate_volume(0.01, si)
        assert err is None

    def test_zero_max_ignored(self):
        si = _sym(volume_max=0)
        vol, err = _validate_volume(0.01, si)
        assert err is None

    def test_zero_step_ignored(self):
        si = _sym(volume_step=0)
        vol, err = _validate_volume(0.05, si)
        assert err is None

    def test_non_numeric_constraints_handled(self):
        si = SimpleNamespace(volume_min="bad", volume_max="bad", volume_step="bad")
        vol, err = _validate_volume(1.0, si)
        assert err is None and vol == 1.0


# ===================================================================
#  protection readback comparison (pure)
# ===================================================================


def test_protection_tolerance_is_one_tenth_of_broker_point() -> None:
    assert _protection_level_tolerance(point=0.0001) == pytest.approx(0.00001)
    assert _protection_level_tolerance(point=0.0) == 1e-9


def test_protection_level_matching_uses_only_absolute_tolerance() -> None:
    tolerance = _protection_level_tolerance(point=0.0001)

    assert _protection_levels_match(1.1, 1.100009, tol=tolerance) is True
    assert _protection_levels_match(1.1, 1.100011, tol=tolerance) is False
    assert _protection_levels_match(100_000_000.0, 100_000_000.01, tol=tolerance) is False
    assert _protection_levels_match(None, None, tol=tolerance) is True
    assert _protection_levels_match(None, 1.1, tol=tolerance) is False


def test_protection_level_normalization_uses_shared_tolerance() -> None:
    tolerance = _protection_level_tolerance(point=0.0001)

    assert _normalize_protection_level(0.000009, tol=tolerance) is None
    assert _normalize_protection_level(0.000011, tol=tolerance) == 0.000011
    assert _normalize_protection_level(float("nan"), tol=tolerance) is None


# ===================================================================
#  _validate_deviation (pure)
# ===================================================================

class TestValidateDeviation:

    def test_valid(self):
        dev, err = _validate_deviation(20)
        assert dev == 20 and err is None

    def test_zero(self):
        dev, err = _validate_deviation(0)
        assert dev == 0 and err is None

    def test_negative(self):
        dev, err = _validate_deviation(-5)
        assert dev is None and ">= 0" in err

    def test_float_truncated(self):
        dev, err = _validate_deviation(10.9)
        assert dev == 10 and err is None

    def test_non_numeric(self):
        dev, err = _validate_deviation("abc")
        assert dev is None and "numeric" in err

    def test_none(self):
        dev, err = _validate_deviation(None)
        assert dev is None


@pytest.mark.parametrize(
    ("volume", "order_type", "dry_run", "match"),
    [
        (0, "BUY", True, "greater than 0"),
        (-0.01, "BUY", True, "greater than 0"),
        (0, "BUY", False, "greater than 0"),
        (-0.05, "SELL", False, "greater than 0"),
        (float("nan"), "BUY", True, "finite number"),
        (float("inf"), "BUY", True, "finite number"),
    ],
)
def test_trade_place_request_rejects_invalid_volume(volume, order_type, dry_run, match):
    with pytest.raises(ValidationError, match=match):
        TradePlaceRequest(
            symbol="EURUSD",
            volume=volume,
            order_type=order_type,
            dry_run=dry_run,
        )


def test_normalize_trade_side_filter_directional_collapse() -> None:
    preserved, error = validation._normalize_trade_side_filter("long")
    collapsed, directional_error = validation._normalize_trade_side_filter(
        "long",
        directional=True,
    )
    assert error is None
    assert directional_error is None
    assert preserved == "LONG"
    assert collapsed == "BUY"
    assert TradeCloseRequest(ticket=1, side="short").side == "SELL"
    assert TradeHistoryRequest(side="short").side == "SHORT"


def test_ticket_not_found_error_uses_checked_scopes() -> None:
    position = validation.ticket_not_found_error(123, checked_scopes=["positions"])
    pending = validation.ticket_not_found_error(
        456,
        checked_scopes=["pending_orders"],
        note="Partial close volume only applies to open positions.",
    )
    both = validation.ticket_not_found_error(
        789,
        checked_scopes=["positions", "pending_orders"],
    )

    assert position["error_code"] == "ticket_not_found"
    assert position["error"] == "Position 123 not found."
    assert position["checked_scopes"] == ["positions"]
    assert pending["error"] == (
        "Pending order 456 not found. "
        "Partial close volume only applies to open positions."
    )
    assert both["error"] == "Ticket 789 not found as position or pending order."
    assert validation.is_ticket_not_found(position)
    assert not validation.is_ticket_not_found({"error": "Position 123 not found."})
