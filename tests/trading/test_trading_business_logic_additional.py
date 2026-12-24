from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from mtdata.core._mcp_tools import _select_output_fields
from mtdata.core.trading.comments import (
    _attach_comment_preview_metadata,
    _comment_sanitization_info,
    _normalize_trade_comment,
)
from mtdata.core.trading.execution import _position_no_change_result
from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradeModifyRequest,
    TradePlaceRequest,
)
from mtdata.core.trading.use_cases import (
    run_trade_close,
    run_trade_modify,
    run_trade_place,
)
from mtdata.core.trading.validation import (
    _normalize_price_for_symbol,
    _normalize_trade_price_inputs,
    _retcode_is_accepted,
    _safe_float_attr,
    _trade_accepted_codes,
    _validate_deviation,
    _validate_live_protection_levels,
    _validate_pending_order_levels,
    _validate_volume,
)


def test_validate_volume_handles_bad_symbol_constraints_gracefully():
    symbol_info = SimpleNamespace(volume_min=-1, volume_max="bad", volume_step=0)

    volume, error = _validate_volume(0.13, symbol_info)

    assert error is None
    assert volume == 0.13


def test_validate_deviation_rejects_negative_and_non_numeric():
    value, error = _validate_deviation(-1)
    assert value is None
    assert error == "deviation must be >= 0"

    value, error = _validate_deviation("abc")
    assert value is None
    assert error == "deviation must be numeric"


def test_trade_done_helpers_use_safe_int_attr_and_cached_codes():
    mt5 = SimpleNamespace(
        TRADE_RETCODE_PLACED="10008",
        TRADE_RETCODE_DONE=True,
        TRADE_RETCODE_DONE_PARTIAL="10010",
    )

    accepted_codes = _trade_accepted_codes(mt5)

    assert accepted_codes == {10008, 10009, 10010}
    assert _retcode_is_accepted(mt5, "10008", accepted_codes) is True
    assert _retcode_is_accepted(mt5, "10010", accepted_codes) is True
    assert _retcode_is_accepted(mt5, 1, accepted_codes) is False


def test_normalize_price_for_symbol_rejects_negative_values():
    assert _normalize_price_for_symbol(-37.634, point=0.01, digits=2) is None


def test_normalize_price_for_symbol_removes_binary_tick_residue():
    assert _normalize_price_for_symbol(1.10001, point=0.00001, digits=5) == 1.10001
    assert _normalize_price_for_symbol(2654.56, point=0.01, digits=2) == 2654.56


def test_trade_prices_snap_to_trade_tick_size_when_coarser_than_point():
    symbol_info = SimpleNamespace(point=0.01, trade_tick_size=0.05, digits=2)

    normalized, error = _normalize_trade_price_inputs(
        symbol_info=symbol_info,
        price=2654.57,
        require_price=True,
        stop_loss=2650.02,
        take_profit=2660.03,
    )

    assert error is None
    assert normalized["point"] == 0.01
    assert normalized["price_increment"] == 0.05
    assert normalized["price"] == 2654.55
    assert normalized["stop_loss"] == 2650.0
    assert normalized["take_profit"] == 2660.05


def test_validate_live_protection_levels_accepts_negative_quotes():
    symbol_info = SimpleNamespace(point=0.01, trade_stops_level=0, trade_freeze_level=0)
    tick = SimpleNamespace(bid=-37.64, ask=-37.63)

    result = _validate_live_protection_levels(
        symbol_info=symbol_info,
        tick=tick,
        side="BUY",
        stop_loss=-37.80,
        take_profit=-37.20,
    )

    assert result is None


def test_protection_validators_accept_mapping_ticks():
    symbol_info = SimpleNamespace(
        point=0.0001,
        trade_stops_level=0,
        trade_freeze_level=0,
    )
    tick = {"bid": 1.1, "ask": 1.1002}

    live_result = _validate_live_protection_levels(
        symbol_info=symbol_info,
        tick=tick,
        side="BUY",
        stop_loss=1.09,
        take_profit=1.11,
    )
    pending_result = _validate_pending_order_levels(
        symbol_info=symbol_info,
        tick=tick,
        order_type_value=2,
        price=1.099,
        stop_loss=1.09,
        take_profit=1.11,
        mt5=SimpleNamespace(
            ORDER_TYPE_BUY_LIMIT=2,
            ORDER_TYPE_SELL_LIMIT=3,
            ORDER_TYPE_BUY_STOP=4,
            ORDER_TYPE_SELL_STOP=5,
        ),
    )

    assert live_result is None
    assert pending_result is None


@pytest.mark.parametrize(
    ("order_type", "trigger", "limit_price"),
    [(6, 1.1010, 1.1008), (7, 1.0990, 1.0992)],
)
def test_stop_limit_levels_accept_directional_price_relationship(
    order_type, trigger, limit_price
):
    result = _validate_pending_order_levels(
        symbol_info=SimpleNamespace(
            point=0.0001,
            trade_stops_level=0,
            trade_freeze_level=0,
        ),
        tick=SimpleNamespace(bid=1.1000, ask=1.1002),
        order_type_value=order_type,
        price=trigger,
        stop_limit_price=limit_price,
        stop_loss=1.09 if order_type == 6 else 1.11,
        take_profit=1.12 if order_type == 6 else 1.08,
        mt5=SimpleNamespace(
            ORDER_TYPE_BUY_LIMIT=2,
            ORDER_TYPE_SELL_LIMIT=3,
            ORDER_TYPE_BUY_STOP=4,
            ORDER_TYPE_SELL_STOP=5,
            ORDER_TYPE_BUY_STOP_LIMIT=6,
            ORDER_TYPE_SELL_STOP_LIMIT=7,
        ),
    )

    assert result is None


@pytest.mark.parametrize(
    ("order_type", "trigger", "limit_price", "message"),
    [
        (6, 1.1010, 1.1012, "at or below"),
        (7, 1.0990, 1.0988, "at or above"),
    ],
)
def test_stop_limit_levels_reject_reversed_price_relationship(
    order_type, trigger, limit_price, message
):
    result = _validate_pending_order_levels(
        symbol_info=SimpleNamespace(
            point=0.0001,
            trade_stops_level=0,
            trade_freeze_level=0,
        ),
        tick=SimpleNamespace(bid=1.1000, ask=1.1002),
        order_type_value=order_type,
        price=trigger,
        stop_limit_price=limit_price,
        stop_loss=None,
        take_profit=None,
        mt5=SimpleNamespace(
            ORDER_TYPE_BUY_LIMIT=2,
            ORDER_TYPE_SELL_LIMIT=3,
            ORDER_TYPE_BUY_STOP=4,
            ORDER_TYPE_SELL_STOP=5,
            ORDER_TYPE_BUY_STOP_LIMIT=6,
            ORDER_TYPE_SELL_STOP_LIMIT=7,
        ),
    )

    assert message in result["error"]


def test_run_trade_close_rejects_conflicting_profit_and_loss_filters():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        TradeCloseRequest(close_all=True, profit_only=True, loss_only=True)


def test_run_trade_close_uses_history_lookup_when_ticket_is_already_closed():
    request = TradeCloseRequest(ticket=123, dry_run=False)
    close_positions = MagicMock(
        return_value={
            "error": "Position 123 not found.",
            "error_code": "ticket_not_found",
        }
    )
    cancel_pending = MagicMock(
        return_value={
            "error": "Pending order 123 not found.",
            "error_code": "ticket_not_found",
        }
    )
    lookup_ticket_history = MagicMock(
        return_value={
            "message": "Ticket 123 was a Buy position that has already been closed at 2026-03-29 10:00 UTC. No action taken.",
            "no_action": True,
            "checked_scopes": ["positions", "pending_orders", "history_deals"],
        }
    )

    result = run_trade_close(
        request,
        close_positions=close_positions,
        cancel_pending=cancel_pending,
        lookup_ticket_history=lookup_ticket_history,
    )

    assert result["no_action"] is True
    assert "already been closed" in result["message"]
    assert result["checked_scopes"] == ["positions", "pending_orders", "history_deals"]
    lookup_ticket_history.assert_called_once_with(123)


def test_run_trade_close_passes_magic_filter_to_all_exposure_legs():
    request = TradeCloseRequest(
        magic=987,
        target="all_exposure",
        confirm_close_all=True,
        dry_run=False,
    )
    close_positions = MagicMock(return_value={"closed_count": 1})
    cancel_pending = MagicMock(return_value={"cancelled_count": 1})

    result = run_trade_close(
        request,
        close_positions=close_positions,
        cancel_pending=cancel_pending,
    )

    assert result["success"] is True
    assert result["closed_count"] == 1
    assert result["cancelled_count"] == 1
    close_positions.assert_called_once()
    cancel_pending.assert_called_once()
    assert close_positions.call_args.kwargs["magic"] == 987
    assert cancel_pending.call_args.kwargs["magic"] == 987


def test_run_trade_close_passes_side_only_to_position_leg():
    request = TradeCloseRequest(
        symbol="EURUSD",
        side="short",
        target="all_exposure",
        confirm_close_all=True,
        dry_run=False,
    )
    close_positions = MagicMock(return_value={"closed_count": 1})
    cancel_pending = MagicMock(return_value={"cancelled_count": 2})

    result = run_trade_close(
        request,
        close_positions=close_positions,
        cancel_pending=cancel_pending,
    )

    assert result["success"] is True
    assert request.side == "SELL"
    assert close_positions.call_args.kwargs["side"] == "SELL"
    assert cancel_pending.call_args.kwargs["symbol"] == "EURUSD"
    assert "side" not in cancel_pending.call_args.kwargs


def test_run_trade_close_preview_uses_transport_neutral_comment():
    result = run_trade_close(
        TradeCloseRequest(symbol="EURUSD", dry_run=True, confirm_close_all=True),
        close_positions=lambda **_kwargs: {"success": True, "matched_count": 1},
        cancel_pending=MagicMock(),
    )

    assert result["success"] is True
    assert result["comment"] == "mtdata close"
    assert result["applied_comment"] == "mtdata close"


def test_normalize_trade_comment_sanitizes_special_characters():
    comment = _normalize_trade_comment(
        "Short: EV+, R:R 9.65",
        default="ignored",
    )
    assert ":" not in comment
    assert "," not in comment
    assert "+" not in comment
    assert comment == "Short EV R R 9.65"


def test_comment_sanitization_info_reports_changes():
    info = _comment_sanitization_info(
        "Short: ETS bearish, barrier EV+, R:R 9.65",
        "Short ETS bearish barrier EV R R 9.65",
    )
    assert info == {
        "requested": "Short: ETS bearish, barrier EV+, R:R 9.65",
        "applied": "Short ETS bearish barrier EV R R 9.65",
    }


def test_comment_preview_reports_exact_close_comment_and_limit():
    requested = "Close 🚀 because this explanation is much too long"

    result = _attach_comment_preview_metadata(
        {"warnings": ["Existing warning"]},
        requested,
        default="MCP close",
        close=True,
    )

    assert result["requested_comment"] == requested
    assert result["applied_comment"] == "Close because this expla"
    assert result["comment"] == result["applied_comment"]
    assert result["comment_max_length"] == 24
    assert result["comment_changed"] is True
    assert result["comment_sanitization"]["requested"] == requested
    assert result["comment_truncation"]["max_length"] == 24
    assert result["warnings"][0] == "Existing warning"
    assert any("sanitized" in warning for warning in result["warnings"])
    assert any("truncated to 24" in warning for warning in result["warnings"])


def test_comment_preview_leaves_short_safe_comment_without_warning():
    result = _attach_comment_preview_metadata(
        {},
        "strategy 42",
        default="MCP order",
    )

    assert result["requested_comment"] == "strategy 42"
    assert result["applied_comment"] == "strategy 42"
    assert result["comment_max_length"] == 29
    assert "comment_changed" not in result
    assert "warnings" not in result


def test_run_trade_place_logs_finish_event(caplog):
    request = TradePlaceRequest(
        symbol="EURUSD",
        volume=0.1,
        order_type="BUY",
        require_stop_loss=False,
        dry_run=False,
    )

    with caplog.at_level("DEBUG", logger="mtdata.core.trading.use_cases"):
        result = run_trade_place(
            request,
            plan_order=None,
            place_market_order=lambda **kwargs: {"success": True, "order_id": 7},
            place_pending_order=lambda **kwargs: {"success": True, "order_id": 8},
            close_positions=lambda **kwargs: {"closed_count": 1},
        )

    assert result["success"] is True
    assert result["order_id"] == 7
    assert result["guardrails_enabled"] is False
    assert [warning["code"] for warning in result["warnings"]] == ["guardrails_not_configured"]
    assert any(
        "event=finish operation=trade_place success=True" in record.message
        for record in caplog.records
    )


def test_run_trade_modify_no_change_is_not_reported_as_submitted():
    request = TradeModifyRequest(ticket=42, stop_loss=1.08, dry_run=False)
    mt5 = SimpleNamespace(retcode_name=lambda value: "TRADE_RETCODE_NO_CHANGES")
    modify_position = MagicMock(
        return_value=_position_no_change_result(
            mt5,
            resolved_ticket=42,
            requested_ticket=42,
            ticket_resolution={"matched_by": "ticket"},
            desired_sl=1.08,
            desired_tp=1.12,
            dry_run=False,
        )
    )

    result = run_trade_modify(
        request,
        normalize_pending_expiration=lambda value: (value, False),
        modify_pending_order=MagicMock(),
        modify_position=modify_position,
        idempotency_store=None,
    )

    assert result["success"] is True
    assert result["no_change"] is True
    assert result["no_action"] is True
    assert result["order_sent"] is False
    assert result["would_send_order"] is False
    assert "guardrails_enabled" not in result
    assert not any(
        "Live trade submitted" in warning for warning in result.get("warnings", [])
    )


# ---------------------------------------------------------------------------
# _safe_float_attr tests
# ---------------------------------------------------------------------------

class TestSafeFloatAttr:
    def test_normal_float_attribute(self):
        obj = SimpleNamespace(price=1.2345)
        assert _safe_float_attr(obj, "price") == 1.2345

    def test_int_attribute_coerced(self):
        obj = SimpleNamespace(volume=100)
        assert _safe_float_attr(obj, "volume") == 100.0

    def test_string_numeric_coerced(self):
        obj = SimpleNamespace(value="3.14")
        assert _safe_float_attr(obj, "value") == 3.14

    def test_missing_attribute_returns_default(self):
        obj = SimpleNamespace()
        assert _safe_float_attr(obj, "price") == 0.0
        assert _safe_float_attr(obj, "price", -1.0) == -1.0

    def test_none_attribute_returns_default(self):
        obj = SimpleNamespace(profit=None)
        assert _safe_float_attr(obj, "profit") == 0.0

    def test_bool_attribute_returns_default(self):
        obj = SimpleNamespace(flag=True)
        assert _safe_float_attr(obj, "flag") == 0.0

    def test_nan_returns_default(self):
        obj = SimpleNamespace(price=float("nan"))
        assert _safe_float_attr(obj, "price") == 0.0

    def test_inf_returns_default(self):
        obj = SimpleNamespace(price=float("inf"))
        assert _safe_float_attr(obj, "price") == 0.0

    def test_negative_inf_returns_default(self):
        obj = SimpleNamespace(price=float("-inf"))
        assert _safe_float_attr(obj, "price") == 0.0

    def test_non_numeric_string_returns_default(self):
        obj = SimpleNamespace(price="not_a_number")
        assert _safe_float_attr(obj, "price") == 0.0

    def test_zero_is_valid(self):
        obj = SimpleNamespace(profit=0.0)
        assert _safe_float_attr(obj, "profit") == 0.0

    def test_negative_is_valid(self):
        obj = SimpleNamespace(profit=-42.5)
        assert _safe_float_attr(obj, "profit") == -42.5

    def test_getattr_exception_returns_default(self):
        class Broken:
            def __getattr__(self, name):
                raise RuntimeError("boom")
        assert _safe_float_attr(Broken(), "price") == 0.0

    def test_custom_default(self):
        obj = SimpleNamespace()
        assert _safe_float_attr(obj, "bid", 99.0) == 99.0
