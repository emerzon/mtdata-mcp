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
from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradePlaceRequest,
)
from mtdata.core.trading.use_cases import (
    run_trade_place,
)
from mtdata.core.trading.validation import (
    _normalize_price_for_symbol,
    _retcode_is_accepted,
    _safe_float_attr,
    _trade_accepted_codes,
    _validate_volume,
)


def test_validate_volume_handles_bad_symbol_constraints_gracefully():
    symbol_info = SimpleNamespace(volume_min=-1, volume_max="bad", volume_step=0)

    volume, error = _validate_volume(0.13, symbol_info)

    assert error is None
    assert volume == 0.13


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


def test_run_trade_close_rejects_conflicting_profit_and_loss_filters():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        TradeCloseRequest(close_all=True, profit_only=True, loss_only=True)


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


def test_comment_preview_reports_exact_comment_and_limit():
    requested = "Close 🚀 because this explanation is much too long"

    result = _attach_comment_preview_metadata(
        {"warnings": ["Existing warning"]},
        requested,
        default="MCP order",
    )

    assert result["requested_comment"] == requested
    assert result["applied_comment"] == "Close because this explanatio"
    assert result["comment"] == result["applied_comment"]
    assert result["comment_max_length"] == 29
    assert result["comment_changed"] is True
    assert result["comment_sanitization"]["requested"] == requested
    assert result["comment_truncation"]["max_length"] == 29
    assert result["warnings"][0] == "Existing warning"
    assert any("sanitized" in warning for warning in result["warnings"])
    assert any("truncated to 29" in warning for warning in result["warnings"])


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
        detail="full",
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
