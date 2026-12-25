"""Trade modification use case."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from mtdata.core.trading import validation
from mtdata.core.trading.book import EndCall
from mtdata.core.trading.idempotency import TradeIdempotencyStoreProtocol
from mtdata.core.trading.requests import TradeModifyRequest
from mtdata.core.trading.use_cases.common import (
    _attach_live_guardrail_status,
    logger,
    mark_preview_or_live,
)
from mtdata.core.trading.use_cases.keys import run_once_per_key
from mtdata.shared.error_envelope import normalize_error_payload
from mtdata.shared.execution_logging import (
    infer_result_success,
    log_operation_finish,
    log_operation_start,
)

# What the broker has answered. After a success only detail=full shows it.
_REPLY_FIELDS = ("retcode", "retcode_name", "broker_message", "mt5_request_id")


def run_trade_modify(
    request: TradeModifyRequest,
    *,
    idempotency_store: Optional[TradeIdempotencyStoreProtocol] = None,
    gateway: Any = None,
    correlation_id: Optional[str] = None,
    **steps: Any,
) -> Dict[str, Any]:
    return run_once_per_key(
        request, lambda: _modify(request, gateway=gateway, correlation_id=correlation_id, **steps),
        operation="trade_modify", store=idempotency_store, gateway=gateway, correlation_id=correlation_id,
    )


def _modify(
    request: TradeModifyRequest,
    *,
    normalize_pending_expiration: Any,
    modify_pending_order: Any,
    modify_position: Any,
    explain_missing: Optional[Callable[[str], Dict[str, Any]]] = None,
    gateway: Any = None,
    correlation_id: Optional[str] = None,
) -> Dict[str, Any]:
    started_at = time.perf_counter()
    log_operation_start(
        logger,
        operation="trade_modify",
        correlation_id=correlation_id,
        ticket=request.ticket,
        dry_run=request.dry_run,
    )

    def _finish(
        result: Dict[str, Any],
        *,
        pending: Optional[bool] = None,
    ) -> Dict[str, Any]:
        result = mark_preview_or_live(result, dry_run=request.dry_run)
        if request.detail != "full" and result["success"]:
            result = {name: value for name, value in result.items() if name not in _REPLY_FIELDS}
        if correlation_id and str(result.get("error") or "").strip():
            result = normalize_error_payload(
                result,
                default_code="trade_modify_error",
                request_id=correlation_id,
                operation="trade_modify",
            )
        if result.get("stop_change") in ("widened", "removed"):  # Limits only matter to changes that raise the risk.
            result = _attach_live_guardrail_status(result, dry_run=request.dry_run, gateway=gateway)
        log_operation_finish(
            logger,
            operation="trade_modify",
            started_at=started_at,
            success=infer_result_success(result),
            correlation_id=correlation_id,
            ticket=request.ticket,
            pending=pending,
            dry_run=request.dry_run,
        )
        return result

    sl_zero = validation._zero_price_requested(request.stop_loss)
    tp_zero = validation._zero_price_requested(request.take_profit)
    if sl_zero and not request.clear_stop_loss:
        return _finish(
            {
                "success": False,
                "preview_ok": False,
                "error_code": "protection_clear_requires_flag",
                "error": (
                    "stop_loss=0 would remove stop-loss protection. Pass "
                    "clear_stop_loss=true to confirm."
                ),
                "remediation": (
                    "Use --clear-stop-loss true to remove the stop, or pass a "
                    "positive protective price."
                ),
                "ticket": request.ticket,
            }
        )
    if tp_zero and not request.clear_take_profit:
        return _finish(
            {
                "success": False,
                "preview_ok": False,
                "error_code": "protection_clear_requires_flag",
                "error": (
                    "take_profit=0 would remove take-profit protection. Pass "
                    "clear_take_profit=true to confirm."
                ),
                "remediation": (
                    "Use --clear-take-profit true to remove the take-profit, or "
                    "pass a positive protective price."
                ),
                "ticket": request.ticket,
            }
        )
    if request.clear_stop_loss and request.stop_loss is not None and not sl_zero:
        return _finish(
            {
                "success": False,
                "error_code": "conflicting_protection_fields",
                "error": "clear_stop_loss cannot be combined with a new stop_loss price.",
                "ticket": request.ticket,
            }
        )
    if request.clear_take_profit and request.take_profit is not None and not tp_zero:
        return _finish(
            {
                "success": False,
                "error_code": "conflicting_protection_fields",
                "error": (
                    "clear_take_profit cannot be combined with a new take_profit price."
                ),
                "ticket": request.ticket,
            }
        )
    new_values = (request.price, request.stop_limit_price, request.stop_loss, request.take_profit, request.expiration)
    if all(value is None for value in new_values) and not (request.clear_stop_loss or request.clear_take_profit):
        return _finish(
            {
                "success": False,
                "error_code": "no_modification_fields",
                "error": (
                    "trade_modify requires at least one field to change: price, "
                    "stop_limit_price, stop_loss, take_profit, expiration, "
                    "clear_stop_loss, or clear_take_profit."
                ),
                "remediation": (
                    "Provide at least one modification field. Price and expiration "
                    "apply only to pending orders."
                ),
                "ticket": request.ticket,
            }
        )

    price_val = request.price
    resolved_sl = 0.0 if request.clear_stop_loss else request.stop_loss
    resolved_tp = 0.0 if request.clear_take_profit else request.take_profit
    try:
        _, expiration_specified = normalize_pending_expiration(request.expiration)
    except (TypeError, ValueError) as ex:
        return _finish(
            {
                "success": False,
                "error_code": "invalid_pending_expiration",
                "error": str(ex),
                "expiration_context": getattr(ex, "context", None),
                "ticket": request.ticket,
            }
        )

    if (
        price_val is not None
        or request.stop_limit_price is not None
        or expiration_specified
    ):
        result = modify_pending_order(
            ticket=request.ticket,
            price=price_val,
            stop_limit_price=request.stop_limit_price,
            stop_loss=resolved_sl,
            take_profit=resolved_tp,
            expiration=request.expiration,
            dry_run=bool(request.dry_run),
        )
        if validation.is_ticket_not_found(result):
            result = _what_became_of_it(result, "orders", explain_missing)
        return _finish(result, pending=True)

    position_result = modify_position(
        ticket=request.ticket,
        stop_loss=resolved_sl,
        take_profit=resolved_tp,
        dry_run=bool(request.dry_run),
    )
    unreadable = position_result.get("error_code") == "positions_snapshot_unavailable"
    if unreadable or validation.is_ticket_not_found(position_result):
        pending_result = modify_pending_order(
            ticket=request.ticket,
            price=None,
            stop_limit_price=request.stop_limit_price,
            stop_loss=resolved_sl,
            take_profit=resolved_tp,
            expiration=None,
            dry_run=bool(request.dry_run),
        )
        if validation.is_ticket_not_found(pending_result):
            pending_result = _what_became_of_it(position_result, "positions", explain_missing)
        return _finish(pending_result, pending=True)
    return _finish(position_result, pending=False)


def _what_became_of_it(
    answer: Dict[str, Any], kind: str, explain_missing: Optional[Callable[[str], Dict[str, Any]]],
) -> Dict[str, Any]:
    """Say why there is nothing to change: closed, cancelled, filled, or never known."""
    try:
        answer = explain_missing(kind) if explain_missing else answer
    except EndCall as end:
        return end.answer
    if answer.get("success") is True:  # It ended, which is fine for a close, but not for a change.
        return {
            "success": False, "error": answer["message"], "ticket": answer["ticket"],
            "error_code": "position_closed" if answer["result"] == "already_closed" else "order_gone",
        }
    if kind == "orders" and answer.get("error_code") == "order_already_filled":
        answer = {**answer, "remediation": "Of a position, only stop_loss and take_profit can be changed."}
    return answer
