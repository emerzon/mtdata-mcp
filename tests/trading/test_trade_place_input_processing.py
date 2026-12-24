from __future__ import annotations

import logging
import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

# Add src to path to ensure local package is found
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from mtdata.core.trading import trade_modify as _trade_modify_tool
from mtdata.core.trading import trade_place as _trade_place_tool
from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradeGetOpenRequest,
    TradeGetPendingRequest,
    TradeHistoryRequest,
    TradeModifyRequest,
    TradePlaceRequest,
)
from mtdata.core.trading.validation import (
    MT5_UINT64_MAX,
    _safe_int_magic,
    _safe_int_ticket,
)


def trade_place(**kwargs):
    raw_output = bool(kwargs.pop("__cli_raw", False))
    request = kwargs.pop("request", None)
    if request is None:
        request = TradePlaceRequest(**kwargs)
    return _trade_place_tool(request=request, __cli_raw=raw_output)


def trade_modify(**kwargs):
    raw_output = bool(kwargs.pop("__cli_raw", False))
    request = kwargs.pop("request", None)
    if request is None:
        request = TradeModifyRequest(**kwargs)
    return _trade_modify_tool(request=request, __cli_raw=raw_output)


def test_trading_order_requests_expose_canonical_detail_field() -> None:
    fields = TradePlaceRequest.model_fields
    base = {"symbol": "EURUSD", "volume": 0.01, "order_type": "BUY"}

    assert "detail" in fields
    assert "preview_detail" not in fields
    assert TradePlaceRequest(**base, detail="full").detail == "full"
    assert TradePlaceRequest(**base, detail="compact").detail == "compact"
    assert TradePlaceRequest(**base, detail="standard").detail == "standard"
    with pytest.raises(ValidationError, match="detail"):
        TradePlaceRequest(**base, detail="summary")
    assert TradeModifyRequest(ticket=100, detail="summary").detail == "summary"
    assert TradeCloseRequest(detail="summary").detail == "summary"


def test_execution_request_dry_run_defaults() -> None:
    # All trade mutators preview by default; pass dry_run=false to execute live.
    assert TradePlaceRequest(
        symbol="EURUSD", volume=0.01, order_type="BUY"
    ).dry_run is True
    assert TradeModifyRequest(ticket=100).dry_run is True
    assert TradeCloseRequest(ticket=100).dry_run is True


def test_trade_close_rejects_numeric_positional_symbol() -> None:
    with pytest.raises(ValidationError, match="--ticket"):
        TradeCloseRequest(symbol="1861825294")


@pytest.mark.parametrize(
    "request_factory",
    [
        lambda: TradePlaceRequest(
            symbol="EURUSD", volume=0.01, order_type="BUY", deviation=-1
        ),
        lambda: TradeCloseRequest(ticket=100, deviation=-1),
        lambda: TradeCloseRequest(ticket=100, volume=0),
        lambda: TradeCloseRequest(ticket=100, volume=-0.1),
        lambda: TradeModifyRequest(ticket="abc"),
        lambda: TradeModifyRequest(ticket=0),
    ],
)
def test_trade_requests_reject_invalid_execution_numerics(request_factory) -> None:
    with pytest.raises(ValidationError):
        request_factory()


def test_mt5_identifiers_preserve_full_uint64_precision() -> None:
    above_json_safe = (1 << 53) + 1

    assert _safe_int_ticket(str(above_json_safe)) == above_json_safe
    assert _safe_int_ticket(str(MT5_UINT64_MAX)) == MT5_UINT64_MAX
    assert _safe_int_ticket(float(above_json_safe)) is None
    assert _safe_int_ticket(str(MT5_UINT64_MAX + 1)) is None
    assert _safe_int_magic(0) == 0

    assert TradeModifyRequest(ticket=str(above_json_safe)).ticket == above_json_safe
    assert TradeCloseRequest(ticket=str(MT5_UINT64_MAX)).ticket == MT5_UINT64_MAX
    assert TradeHistoryRequest(deal_ticket=str(above_json_safe)).deal_ticket == above_json_safe


@pytest.mark.parametrize(
    "factory",
    [
        lambda value: TradePlaceRequest(
            symbol="EURUSD", volume=0.01, order_type="BUY", magic=value
        ),
        lambda value: TradeCloseRequest(magic=value),
        lambda value: TradeHistoryRequest(magic=value),
        lambda value: TradeGetOpenRequest(magic=value),
        lambda value: TradeGetPendingRequest(magic=value),
    ],
)
def test_all_public_magic_fields_enforce_mt5_uint64(factory) -> None:
    assert factory(0).magic == 0
    assert factory(str(MT5_UINT64_MAX)).magic == MT5_UINT64_MAX
    for invalid in (-1, str(MT5_UINT64_MAX + 1), 1.0):
        with pytest.raises(ValidationError):
            factory(invalid)


def test_close_magic_zero_keeps_exact_bulk_scope() -> None:
    from mtdata.core.trading.execution import _close_positions

    gateway = MagicMock()
    gateway.ensure_connection.return_value = None
    gateway.POSITION_TYPE_BUY = 0
    gateway.ORDER_TYPE_BUY = 0
    gateway.positions_get.return_value = [
        SimpleNamespace(
            ticket=101,
            symbol="EURUSD",
            type=0,
            volume=0.1,
            profit=1.0,
            magic=0,
        ),
        SimpleNamespace(
            ticket=202,
            symbol="EURUSD",
            type=0,
            volume=0.1,
            profit=1.0,
            magic=42,
        ),
    ]
    gateway.symbol_info_tick.return_value = None

    result = _close_positions(magic=0, dry_run=True, gateway=gateway)

    assert result["matched_count"] == 1
    assert result["matched_positions"][0]["ticket"] == 101
    assert result["filters_applied"] == {"magic": 0}


def test_trade_place_rejects_numeric_order_type() -> None:
    with pytest.raises(ValidationError):
        TradePlaceRequest(symbol="BTCUSD", volume=0.03, order_type=2, price=68750)


def test_trade_place_rejects_prefixed_order_type() -> None:
    with pytest.raises(ValidationError, match="order_type"):
        TradePlaceRequest(
            symbol="BTCUSD",
            volume=0.03,
            order_type="ORDER_TYPE_BUY_STOP",
            price=70650,
        )


def test_trade_place_routes_prefixed_market_order_type() -> None:
    with patch("mtdata.core.trading._place_market_order", return_value={"ok": True}) as mock_market:
        out = trade_place(
            symbol="BTCUSD",
            volume=0.03,
            order_type="BUY",
            require_stop_loss=False,
            dry_run=False,
            __cli_raw=True,
        )
        assert out["ok"] is True
        assert out["success"] is True
        assert re.fullmatch(r"[0-9a-f]{12}", out["correlation_id"])
        assert mock_market.call_args.kwargs["order_type"] == "BUY"


def test_trade_place_rejects_unknown_numeric_order_type() -> None:
    with pytest.raises(ValidationError):
        TradePlaceRequest(symbol="BTCUSD", volume=0.03, order_type=99, price=68750)


def test_trade_place_logs_finish_event(caplog) -> None:
    with patch("mtdata.core.trading._place_market_order", return_value={"success": True}), caplog.at_level(logging.DEBUG,
        logger="mtdata.core.trading",
    ):
        out = trade_place(
            symbol="BTCUSD",
            volume=0.03,
            order_type="BUY",
            require_stop_loss=False,
            dry_run=False,
            __cli_raw=True,
        )

    assert out["success"] is True
    assert any(
        "event=finish operation=trade_place success=True" in record.message
        for record in caplog.records
    )


def test_trade_place_blank_expiration_keeps_market_routing() -> None:
    with patch("mtdata.core.trading._place_market_order", return_value={"ok": True}) as mock_market, patch(
        "mtdata.core.trading._place_pending_order", return_value={"pending": True}
    ) as mock_pending:
        out = trade_place(
            symbol="BTCUSD",
            volume=0.03,
            order_type="BUY",
            expiration="",
            require_stop_loss=False,
            dry_run=False,
            __cli_raw=True,
        )
        assert out["ok"] is True
        assert out["success"] is True
        assert re.fullmatch(r"[0-9a-f]{12}", out["correlation_id"])
        mock_market.assert_called_once()
        mock_pending.assert_not_called()


def test_trade_modify_rejects_request_without_modification_fields() -> None:
    out = trade_modify(ticket=100, __cli_raw=True)

    assert out["success"] is False
    assert out["error_code"] == "no_modification_fields"
    assert "at least one field" in out["error"]
    assert out["ticket"] == 100


def test_trade_modify_blank_expiration_keeps_position_path() -> None:
    with patch("mtdata.core.trading._modify_position", return_value={"success": True}) as mock_pos, patch(
        "mtdata.core.trading._modify_pending_order", return_value={"success": True}
    ) as mock_pending:
        out = trade_modify(ticket=123, stop_loss=1.0, expiration="", __cli_raw=True)
        assert out.get("success") is True
        mock_pos.assert_called_once()
        mock_pending.assert_not_called()


@pytest.mark.parametrize("expiration", [0, -1, "0", "-1", "2020-01-01"])
def test_trade_modify_rejects_invalid_expiration_before_order_lookup(
    expiration,
) -> None:
    with patch("mtdata.core.trading._modify_pending_order") as mock_pending, patch(
        "mtdata.core.trading._modify_position"
    ) as mock_position:
        out = trade_modify(
            ticket=123,
            expiration=expiration,
            dry_run=True,
            __cli_raw=True,
        )

    assert out["success"] is False
    assert out["error_code"] == "invalid_pending_expiration"
    assert out["preview_ok"] is False
    assert out["validation"]["live_submission_eligible"] is False
    mock_pending.assert_not_called()
    mock_position.assert_not_called()


def test_trade_modify_pending_not_found_reports_checked_scope() -> None:
    with patch(
        "mtdata.core.trading._modify_pending_order",
        return_value={
            "error": "Pending order 123 not found.",
            "error_code": "ticket_not_found",
        },
    ):
        out = trade_modify(ticket=123, price=1.2, __cli_raw=True)
    assert "error" in out
    assert out.get("error_code") == "ticket_not_found"
    assert out.get("ticket") == 123
    assert out.get("checked_scopes") == ["pending_orders"]
    assert "trade_get_pending" in str(out.get("suggestion"))


def test_trade_modify_missing_ticket_reports_both_checked_scopes() -> None:
    with patch(
        "mtdata.core.trading._modify_position",
        return_value={
            "error": "Position 123 not found.",
            "error_code": "ticket_not_found",
        },
    ), patch(
        "mtdata.core.trading._modify_pending_order",
        return_value={
            "error": "Pending order 123 not found.",
            "error_code": "ticket_not_found",
        },
    ):
        out = trade_modify(ticket=123, stop_loss=1.0, __cli_raw=True)
    assert "error" in out
    assert out.get("error_code") == "ticket_not_found"
    assert out.get("ticket") == 123
    assert out.get("checked_scopes") == ["positions", "pending_orders"]
    assert "trade_get_open" in str(out.get("suggestion"))
    assert out.get("remediation")
