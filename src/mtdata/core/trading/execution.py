"""Changes of positions and pending orders."""

import logging
import math
from typing import Any, Dict, List, Optional, Union

from ...bootstrap.settings import trade_guardrails_config
from . import comments, prepare, time, validation
from .book import BookUnavailable, find_open
from .gateway import MT5TradingGateway, create_trading_gateway, trading_connection_error
from .safety import (
    _build_guardrail_block,
    _guardrail_snapshot,
    _guardrails_ignored_for_demo,
    evaluate_trade_guardrails,
    load_guardrail_book_snapshots,
    pending_order_risk_increased,
)
from .time import ExpirationValue
from .validation import (
    _normalize_protection_level,
    _protection_level_tolerance,
    _protection_levels_match,
)

logger = logging.getLogger(__name__)


def _position_matches_any_ticket(position: Any, ticket_values: set[int]) -> bool:
    if not ticket_values:
        return False
    for field in ("ticket", "identifier", "position_id", "position", "order", "deal"):
        value = validation._safe_int_ticket(getattr(position, field, None))
        if value is not None and value in ticket_values:
            return True
    return False


def _position_modify_readback(
    mt5: Any,
    *,
    resolved_ticket: Optional[int],
    price_increment: float,
    digits: int,
    price_tol: float,
) -> Optional[Dict[str, Optional[float]]]:
    try:
        row = validation._exact_ticket_row(
            mt5.positions_get(ticket=resolved_ticket),
            resolved_ticket,
        )
    except Exception:
        row = None
    if row is None:
        return None
    actual_sl = validation._normalize_price_for_symbol(
        getattr(row, "sl", None),
        point=price_increment,
        digits=digits,
    )
    actual_tp = validation._normalize_price_for_symbol(
        getattr(row, "tp", None),
        point=price_increment,
        digits=digits,
    )
    return {
        "applied_sl": _normalize_protection_level(actual_sl, tol=price_tol),
        "applied_tp": _normalize_protection_level(actual_tp, tol=price_tol),
    }


def _pending_modify_readback(
    mt5: Any,
    *,
    resolved_ticket: Optional[int],
    price_increment: float,
    digits: int,
    price_tol: float,
) -> Optional[Dict[str, Any]]:
    try:
        row = validation._exact_ticket_row(
            mt5.orders_get(ticket=resolved_ticket),
            resolved_ticket,
        )
    except Exception:
        row = None
    if row is None:
        return None

    def _price(name: str) -> Optional[float]:
        normalized = validation._normalize_price_for_symbol(
            getattr(row, name, None),
            point=price_increment,
            digits=digits,
        )
        return _normalize_protection_level(normalized, tol=price_tol)

    return {
        "applied_price": _price("price_open"),
        "applied_stop_limit_price": _price("price_stoplimit"),
        "applied_sl": _price("sl"),
        "applied_tp": _price("tp"),
        "applied_expiration": validation._safe_int_attr(
            row,
            "time_expiration",
            None,
        ),
        "applied_type_time": validation._safe_int_attr(row, "type_time", None),
    }


def _readback_adjustments(
    requested: Dict[str, Any],
    applied: Dict[str, Any],
    *,
    price_tol: float,
) -> Dict[str, Dict[str, Any]]:
    adjustments: Dict[str, Dict[str, Any]] = {}
    for key, requested_value in requested.items():
        applied_value = applied.get(key)
        if key in {
            "applied_price",
            "applied_stop_limit_price",
            "applied_sl",
            "applied_tp",
        }:
            matches = _protection_levels_match(
                requested_value,
                applied_value,
                tol=price_tol,
            )
        else:
            matches = requested_value == applied_value
        if not matches:
            adjustments[key.removeprefix("applied_")] = {
                "requested": requested_value,
                "applied": applied_value,
            }
    return adjustments


def _trade_rows_excluding_current(
    rows: Optional[List[Any]],
    *,
    resolved_ticket: Optional[int],
    requested_ticket: Optional[int],
) -> List[Any]:
    ticket_values = {
        value
        for value in (
            validation._safe_int_ticket(resolved_ticket),
            validation._safe_int_ticket(requested_ticket),
        )
        if value is not None
    }
    return [
        row
        for row in list(rows or [])
        if not _position_matches_any_ticket(row, ticket_values)
    ]


def _evaluate_position_modify_guardrails(
    mt5: Any,
    *,
    position: Any,
    resolved_ticket: Optional[int],
    requested_ticket: Optional[int],
    side: str,
    symbol_info: Any,
    current_stop_loss: Optional[float],
    candidate_stop_loss: Optional[float],
) -> Optional[Dict[str, Any]]:
    guardrail_config = _guardrail_snapshot(trade_guardrails_config)
    position_volume = validation._safe_float_attr(position, "volume")
    entry_price = validation._safe_float_attr(position, "price_current")
    if entry_price is None or not math.isfinite(float(entry_price)) or entry_price <= 0.0:
        entry_price = validation._safe_float_attr(position, "price_open")
    if not guardrail_config.is_enabled() or position_volume is None:
        return None
    current_has_stop = bool(
        current_stop_loss is not None
        and math.isfinite(float(current_stop_loss))
        and float(current_stop_loss) > 0.0
    )
    candidate_has_stop = bool(
        candidate_stop_loss is not None
        and math.isfinite(float(candidate_stop_loss))
        and float(candidate_stop_loss) > 0.0
    )
    if current_has_stop and not candidate_has_stop:
        risk_increased = True
    elif not current_has_stop or not candidate_has_stop:
        risk_increased = False
    elif side == "BUY":
        risk_increased = float(candidate_stop_loss) < float(current_stop_loss)
    else:
        risk_increased = float(candidate_stop_loss) > float(current_stop_loss)
    stop_loss_required = bool(
        guardrail_config.safety_policy.require_stop_loss
        or guardrail_config.wallet_risk_limits.has_configured_values()
    )
    if not risk_increased and not (stop_loss_required and not candidate_has_stop):
        return None
    try:
        account_info = mt5.account_info()
    except Exception:
        account_info = None
    if _guardrails_ignored_for_demo(guardrail_config, account_info=account_info):
        return None
    if stop_loss_required and not candidate_has_stop:
        block = _build_guardrail_block(
            ["Configured trading safety requires a stop-loss."],
            rule="safety_policy",
            context={"symbol": position.symbol, "side": side},
        )
        block["position_ticket"] = resolved_ticket
        block["ticket_requested"] = requested_ticket
        return block
    positions, pending_orders, snapshot_error = load_guardrail_book_snapshots(
        mt5,
        guardrail_config,
        account_info=account_info,
    )
    if snapshot_error is not None:
        return snapshot_error
    guardrail_block = evaluate_trade_guardrails(
        guardrail_config,
        symbol=position.symbol,
        volume=abs(float(position_volume)),
        stop_loss=candidate_stop_loss,
        deviation=None,
        side=side,
        entry_price=entry_price,
        account_info=account_info,
        existing_positions=_trade_rows_excluding_current(
            positions,
            resolved_ticket=resolved_ticket,
            requested_ticket=requested_ticket,
        ),
        existing_pending_orders=pending_orders,
        symbol_info=symbol_info,
        symbol_info_resolver=mt5.symbol_info,
        enforce_safety_policy=False,
        gateway=mt5,
    )
    if guardrail_block is not None:
        guardrail_block["position_ticket"] = resolved_ticket
        guardrail_block["ticket_requested"] = requested_ticket
    return guardrail_block


def _position_no_change_result(
    mt5: Any,
    *,
    resolved_ticket: Optional[int],
    requested_ticket: int,
    desired_sl: Optional[float],
    desired_tp: Optional[float],
    dry_run: bool,
) -> Dict[str, Any]:
    no_change_code = validation._safe_int_attr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
    out: Dict[str, Any] = {
        "success": True,
        "retcode": no_change_code,
        "retcode_name": mt5.retcode_name(no_change_code),
        "comment": "No changes",
        "position_ticket": resolved_ticket,
        "ticket_requested": requested_ticket,
        "applied_sl": desired_sl,
        "applied_tp": desired_tp,
        "no_change": True,
        "no_action": True,
        "no_action_reason": "requested_levels_already_match",
        "order_sent": False,
        "would_send_order": False,
        "message": "Requested SL/TP already match the live position.",
    }
    if dry_run:
        out.update(
            {
                "dry_run": True,
                "actionability": "preview_only",
                "operation": "modify_position",
                "scope": "positions",
                "would_send_order": False,
            }
        )
    return out


def _build_position_modify_request(
    mt5: Any,
    *,
    position: Any,
    resolved_ticket: Optional[int],
    stop_loss: float,
    take_profit: float,
    comment: Optional[str],
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": position.symbol,
        "position": resolved_ticket,
        "sl": stop_loss,
        "tp": take_profit,
        "comment": comments._normalize_trade_comment(
            comment,
            default="mtdata modify position",
        ),
    }
    request_magic = validation._safe_int_magic(getattr(position, "magic", None))
    if request_magic is not None:
        request["magic"] = request_magic
    return request


def _unexpected_operation_error(
    operation: str,
    exc: Exception,
    *,
    mt5: Any,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    logger.error(
        "Unexpected error while %s",
        operation,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    payload: Dict[str, Any] = {
        "error": f"Unexpected error while {operation}",
        "error_code": "internal_execution_error",
    }
    if context:
        payload["context"] = context
    return payload


def _protection_removed_fields(
    explicit_remove_sl: bool,
    explicit_remove_tp: bool,
) -> List[str]:
    removed: List[str] = []
    if explicit_remove_sl:
        removed.append("stop_loss")
    if explicit_remove_tp:
        removed.append("take_profit")
    return removed


def _modify_position(  # noqa: C901
    ticket: Union[int, str],
    stop_loss: Optional[Union[int, float]] = None,
    take_profit: Optional[Union[int, float]] = None,
    comment: Optional[str] = None,
    dry_run: bool = False,
    gateway: Optional[MT5TradingGateway] = None,
) -> dict:
    """Internal helper to modify a position by ticket."""
    mt5 = create_trading_gateway(
        gateway=gateway,
    )

    connection_error = trading_connection_error(mt5)
    if connection_error is not None:
        return connection_error

    def _modify_position():  # noqa: C901
        try:
            ticket_id = validation._safe_int_ticket(ticket)
            if ticket_id is None:
                return {"error": f"Invalid ticket {ticket!r}"}
            position = find_open(
                mt5, "positions", ticket_id, purpose=f"change position {ticket_id}", by_identifier=True,
            )
            if position is None:
                return validation.ticket_not_found_error(ticket, checked_scopes=["positions"])
            resolved_ticket = validation._safe_int_ticket(position.ticket)

            symbol_info = mt5.symbol_info(position.symbol)
            if symbol_info is None:
                return {"error": f"Failed to get symbol info for {position.symbol}"}

            price_inputs, price_inputs_error = validation._normalize_trade_price_inputs(
                symbol_info=symbol_info,
                stop_loss=stop_loss,
                take_profit=take_profit,
            )
            if price_inputs_error is not None:
                return {"error": price_inputs_error}
            point = float(price_inputs["point"])
            price_increment = float(price_inputs["price_increment"])
            digits = int(price_inputs["digits"])
            requested_sl = price_inputs["stop_loss"]
            requested_tp = price_inputs["take_profit"]
            explicit_remove_sl = bool(price_inputs["explicit_remove_stop_loss"])
            explicit_remove_tp = bool(price_inputs["explicit_remove_take_profit"])

            # Normalize SL/TP values
            existing_sl = validation._normalize_price_for_symbol(
                getattr(position, "sl", None),
                point=price_increment,
                digits=digits,
            )
            existing_tp = validation._normalize_price_for_symbol(
                getattr(position, "tp", None),
                point=price_increment,
                digits=digits,
            )
            norm_sl = (
                0.0
                if explicit_remove_sl
                else (
                    float(requested_sl)
                    if stop_loss is not None
                    else float(existing_sl or 0.0)
                )
            )
            norm_tp = (
                0.0
                if explicit_remove_tp
                else (
                    float(requested_tp)
                    if take_profit is not None
                    else float(existing_tp or 0.0)
                )
            )
            price_tol = _protection_level_tolerance(point=point)
            current_sl = _normalize_protection_level(existing_sl, tol=price_tol)
            current_tp = _normalize_protection_level(existing_tp, tol=price_tol)
            desired_sl = _normalize_protection_level(norm_sl, tol=price_tol)
            desired_tp = _normalize_protection_level(norm_tp, tol=price_tol)

            if _protection_levels_match(current_sl, desired_sl, tol=price_tol) and _protection_levels_match(current_tp, desired_tp, tol=price_tol):
                return _position_no_change_result(
                    mt5,
                    resolved_ticket=resolved_ticket,
                    requested_ticket=ticket_id,
                    desired_sl=desired_sl,
                    desired_tp=desired_tp,
                    dry_run=dry_run,
                )

            side = validation._resolve_position_side(position, mt5)
            if side is None:
                return {"error": "Unable to determine position side for protection validation."}
            plan = prepare.OrderPlan(position.symbol, side, 0.0, info=symbol_info, levels={
                name: level for name, level in (("sl", norm_sl), ("tp", norm_tp)) if level > 0.0
            })
            refused = prepare.refused_change(
                plan, {"stop_loss": existing_sl, "take_profit": existing_tp}, mt5.symbol_info_tick(position.symbol),
            )
            if refused is not None:
                return refused

            guardrail_block = _evaluate_position_modify_guardrails(
                mt5,
                position=position,
                resolved_ticket=resolved_ticket,
                requested_ticket=ticket_id,
                side=side,
                symbol_info=symbol_info,
                current_stop_loss=current_sl,
                candidate_stop_loss=desired_sl,
            )
            if guardrail_block is not None:
                return guardrail_block

            request = _build_position_modify_request(
                mt5,
                position=position,
                resolved_ticket=resolved_ticket,
                stop_loss=norm_sl,
                take_profit=norm_tp,
                comment=comment,
            )

            if dry_run:
                preview = {
                    "success": True,
                    "dry_run": True,
                    "actionability": "preview_only",
                    "operation": "modify_position",
                    "scope": "positions",
                    "ticket": ticket_id,
                    "position_ticket": resolved_ticket,
                    "ticket_requested": ticket_id,
                    "symbol": position.symbol,
                    "would_send_order": False,
                    "preview_ok": True,
                    "preview_scope_summary": (
                        "Validated position routing and protection levels; no modify request was sent to MT5."
                    ),
                    "applied_sl": 0.0 if explicit_remove_sl else desired_sl,
                    "applied_tp": 0.0 if explicit_remove_tp else desired_tp,
                    "not_estimated": [
                        "broker_acceptance",
                        "execution_latency",
                    ],
                }
                removed = _protection_removed_fields(
                    explicit_remove_sl,
                    explicit_remove_tp,
                )
                if removed:
                    preview["protection_removed"] = removed
                return preview

            result, comment_fallback, last_error = comments._send_order_with_comment_fallback(
                mt5,
                request,
            )
            if validation._ambiguous_trade_retcode(mt5, getattr(result, "retcode", None)):
                out = {
                    "error": (
                        "Position modification outcome is unknown; the broker may "
                        "have applied the requested SL/TP changes. Confirm the live "
                        "position before retrying."
                    ),
                    "error_code": "order_send_ambiguous",
                    "ambiguous": True,
                    "position_ticket": resolved_ticket,
                    "ticket_requested": ticket_id,
                    "last_error": last_error,
                }
                if isinstance(comment_fallback, dict):
                    out["comment_fallback"] = comment_fallback
                return out

            result_retcode = getattr(result, "retcode", None)
            no_change_code = validation._safe_int_attr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)

            if result_retcode == no_change_code:
                refreshed_position = None
                try:
                    refreshed_rows = mt5.positions_get(ticket=resolved_ticket)
                except Exception:
                    refreshed_rows = None
                if refreshed_rows:
                    try:
                        refreshed_position = list(refreshed_rows)[0]
                    except Exception:
                        refreshed_position = None
                refreshed_sl = validation._normalize_price_for_symbol(
                    getattr(refreshed_position, "sl", None) if refreshed_position is not None else getattr(position, "sl", None),
                    point=price_increment,
                    digits=digits,
                )
                refreshed_tp = validation._normalize_price_for_symbol(
                    getattr(refreshed_position, "tp", None) if refreshed_position is not None else getattr(position, "tp", None),
                    point=price_increment,
                    digits=digits,
                )
                final_sl = _normalize_protection_level(refreshed_sl, tol=price_tol)
                final_tp = _normalize_protection_level(refreshed_tp, tol=price_tol)
                if _protection_levels_match(final_sl, desired_sl, tol=price_tol) and _protection_levels_match(final_tp, desired_tp, tol=price_tol):
                    out = {
                        "success": True,
                        "retcode": result_retcode,
                        "retcode_name": mt5.retcode_name(result_retcode),
                        "deal": result.deal,
                        "order": result.order,
                        "comment": result.comment,
                        "mt5_request_id": result.request_id,
                        "position_ticket": resolved_ticket,
                        "ticket_requested": ticket_id,
                        "applied_sl": final_sl,
                        "applied_tp": final_tp,
                        "no_change": True,
                        "message": "Requested SL/TP already match the live position.",
                    }
                    if isinstance(comment_fallback, dict):
                        out["comment_fallback"] = comment_fallback
                    return out

                out = {
                    "error": "Broker reported no changes, but live SL/TP do not match the requested values.",
                    "retcode": result_retcode,
                    "retcode_name": mt5.retcode_name(result_retcode),
                    "comment": result.comment,
                    "mt5_request_id": result.request_id,
                    "position_ticket": resolved_ticket,
                    "ticket_requested": ticket_id,
                    "desired_sl": desired_sl,
                    "desired_tp": desired_tp,
                    "actual_sl": final_sl,
                    "actual_tp": final_tp,
                    "no_change": True,
                    "last_error": last_error,
                }
                if isinstance(comment_fallback, dict):
                    out["comment_fallback"] = comment_fallback
                return out

            if result_retcode != mt5.TRADE_RETCODE_DONE:
                out = {
                    "error": "Failed to modify position",
                    "retcode": result_retcode,
                    "retcode_name": mt5.retcode_name(result_retcode),
                    "comment": result.comment,
                    "mt5_request_id": result.request_id,
                    "last_error": last_error,
                }
                if isinstance(comment_fallback, dict):
                    out["comment_fallback"] = comment_fallback
                return out

            readback = _position_modify_readback(
                mt5,
                resolved_ticket=resolved_ticket,
                price_increment=price_increment,
                digits=digits,
                price_tol=price_tol,
            )
            out = {
                "success": True,
                "retcode": result_retcode,
                "retcode_name": mt5.retcode_name(result_retcode),
                "deal": result.deal,
                "order": result.order,
                "comment": result.comment,
                "mt5_request_id": result.request_id,
                "position_ticket": resolved_ticket,
                "ticket_requested": ticket_id,
                "requested_sl": desired_sl,
                "requested_tp": desired_tp,
            }
            if readback is None:
                out.update(
                    {
                        "applied_sl": None,
                        "applied_tp": None,
                        "verification_status": "unverified",
                        "warnings": [
                            "Broker accepted the position modification, but the live "
                            "SL/TP values could not be read back."
                        ],
                    }
                )
            else:
                out.update(readback)
                out["verification_status"] = "verified"
                adjustments = _readback_adjustments(
                    {
                        "applied_sl": desired_sl,
                        "applied_tp": desired_tp,
                    },
                    readback,
                    price_tol=price_tol,
                )
                if adjustments:
                    out["broker_adjusted"] = True
                    out["adjustment"] = adjustments
                    out["warnings"] = [
                        "Broker-reported SL/TP values differ from the requested modification."
                    ]
            if isinstance(comment_fallback, dict):
                out["comment_fallback"] = comment_fallback
            return out

        except BookUnavailable as exc:
            return exc.answer
        except Exception as e:
            return _unexpected_operation_error(
                "modifying position",
                e,
                mt5=mt5,
                context={"ticket": ticket},
            )

    return _modify_position()


def _modify_pending_order(  # noqa: C901
    ticket: Union[int, str],
    price: Optional[Union[int, float]] = None,
    stop_limit_price: Optional[Union[int, float]] = None,
    stop_loss: Optional[Union[int, float]] = None,
    take_profit: Optional[Union[int, float]] = None,
    expiration: Optional[ExpirationValue] = None,
    comment: Optional[str] = None,
    dry_run: bool = False,
    gateway: Optional[MT5TradingGateway] = None,
) -> dict:
    """Internal helper to modify a pending order by ticket."""
    mt5 = create_trading_gateway(
        gateway=gateway,
    )

    connection_error = trading_connection_error(mt5)
    if connection_error is not None:
        return connection_error

    def _modify_pending_order():  # noqa: C901
        try:
            ticket_id = validation._safe_int_ticket(ticket)
            if ticket_id is None:
                return {"error": f"Invalid ticket {ticket!r}"}
            order = find_open(mt5, "orders", ticket_id, purpose=f"change pending order {ticket_id}")
            if order is None:
                return validation.ticket_not_found_error(ticket, checked_scopes=["pending_orders"])
            resolved_ticket = ticket_id
            normalized_expiration, expiration_specified = time._normalize_pending_expiration(expiration)
            symbol_info = mt5.symbol_info(order.symbol)
            if symbol_info is None:
                return {"error": f"Failed to get symbol info for {order.symbol}"}
            order_type_value = validation._safe_int_attr(order, "type", -1)
            side = validation._pending_order_side(order_type_value, mt5)
            if side is None:
                return {
                    "error": f"Unsupported pending order type {order_type_value}.",
                    "error_code": "unsupported_pending_order_type",
                }
            stop_limit_types = {
                validation._safe_int_attr(mt5, "ORDER_TYPE_BUY_STOP_LIMIT", 6),
                validation._safe_int_attr(mt5, "ORDER_TYPE_SELL_STOP_LIMIT", 7),
            }
            is_stop_limit = order_type_value in stop_limit_types
            price_inputs, price_inputs_error = validation._normalize_trade_price_inputs(
                symbol_info=symbol_info,
                price=price if price is not None else getattr(order, "price_open", None),
                require_price=True,
                stop_loss=stop_loss,
                take_profit=take_profit,
            )
            if price_inputs_error is not None:
                return {"error": price_inputs_error}
            price_increment = float(price_inputs["price_increment"])
            digits = int(price_inputs["digits"])
            normalized_price = float(price_inputs["price"])
            requested_sl = price_inputs["stop_loss"]
            requested_tp = price_inputs["take_profit"]
            explicit_remove_sl = bool(price_inputs["explicit_remove_stop_loss"])
            explicit_remove_tp = bool(price_inputs["explicit_remove_take_profit"])
            stop_limit_source = (
                stop_limit_price
                if stop_limit_price is not None
                else getattr(order, "price_stoplimit", None)
            )
            normalized_stop_limit = validation._normalize_price_for_symbol(
                stop_limit_source,
                point=price_increment,
                digits=digits,
            )
            if is_stop_limit and normalized_stop_limit is None:
                return {
                    "error": (
                        f"Pending stop-limit order {ticket_id} has no valid "
                        "price_stoplimit value to preserve."
                    ),
                    "error_code": "invalid_stop_limit_price",
                }
            if not is_stop_limit and stop_limit_price is not None:
                return {
                    "error": "stop_limit_price applies only to stop-limit pending orders.",
                    "error_code": "incompatible_parameters",
                }

            existing_sl = validation._normalize_price_for_symbol(
                getattr(order, "sl", None),
                point=price_increment,
                digits=digits,
            )
            existing_tp = validation._normalize_price_for_symbol(
                getattr(order, "tp", None),
                point=price_increment,
                digits=digits,
            )
            request_sl = (
                0.0
                if explicit_remove_sl
                else (
                    float(requested_sl)
                    if stop_loss is not None
                    else float(existing_sl or 0.0)
                )
            )
            request_tp = (
                0.0
                if explicit_remove_tp
                else (
                    float(requested_tp)
                    if take_profit is not None
                    else float(existing_tp or 0.0)
                )
            )

            def refused_now() -> Optional[dict]:
                plan = prepare.OrderPlan(
                    order.symbol, validation.order_type_name(order_type_value), 0.0, info=symbol_info,
                    levels={name: level for name, level in (("sl", request_sl), ("tp", request_tp)) if level > 0.0},
                    request={"price": normalized_price, "stoplimit": normalized_stop_limit if is_stop_limit else None},
                )
                return prepare.refused_change(plan, {"price": order.price_open}, mt5.symbol_info_tick(order.symbol))

            refused = refused_now()
            if refused is not None:
                return refused

            current_volume = validation._safe_float_attr(
                order, "volume_current", None
            )
            order_volume = (
                current_volume
                if current_volume is not None
                else validation._safe_float_attr(order, "volume_initial", None)
            )
            if order_volume is None:
                order_volume = validation._safe_float_attr(order, "volume", None)
            if (
                order_volume is None
                or not math.isfinite(order_volume)
                or order_volume <= 0.0
            ):
                return {
                    "error": (
                        f"Pending order {ticket_id} has no positive remaining volume; "
                        "refusing to modify it."
                    ),
                    "error_code": "invalid_pending_order_volume",
                }
            existing_entry_price = (
                validation._safe_float_attr(order, "price_stoplimit")
                if is_stop_limit
                else validation._safe_float_attr(order, "price_open")
            )
            candidate_stop_loss = None if request_sl == 0.0 else float(request_sl)
            current_stop_loss = existing_sl
            candidate_entry_price = float(
                normalized_stop_limit
                if normalized_stop_limit is not None
                else normalized_price
            )
            risk_increased = pending_order_risk_increased(
                symbol_info=symbol_info,
                side=side,
                volume=float(order_volume),
                existing_entry_price=existing_entry_price,
                existing_stop_loss=current_stop_loss,
                candidate_entry_price=candidate_entry_price,
                candidate_stop_loss=candidate_stop_loss,
            )
            price_tol = _protection_level_tolerance(
                point=float(getattr(symbol_info, "point", 0.0) or 0.0)
            )
            unquantifiable_stop = (
                _normalize_protection_level(current_stop_loss, tol=price_tol) is None
                and _normalize_protection_level(candidate_stop_loss, tol=price_tol)
                is None
            )
            guardrail_config = _guardrail_snapshot(trade_guardrails_config)
            if (
                guardrail_config.is_enabled()
                and order_volume is not None
                and (risk_increased or unquantifiable_stop)
            ):
                try:
                    account_info = mt5.account_info()
                except Exception:
                    account_info = None
                if risk_increased:
                    positions, pending_orders, snapshot_error = load_guardrail_book_snapshots(
                        mt5,
                        guardrail_config,
                        account_info=account_info,
                    )
                    if snapshot_error is not None:
                        snapshot_error["pending_order_ticket"] = resolved_ticket
                        snapshot_error["ticket_requested"] = ticket_id
                        return snapshot_error
                    guardrail_block = evaluate_trade_guardrails(
                        guardrail_config,
                        symbol=order.symbol,
                        volume=float(order_volume),
                        stop_loss=candidate_stop_loss,
                        deviation=None,
                        side=side,
                        entry_price=candidate_entry_price,
                        account_info=account_info,
                        existing_positions=positions,
                        existing_pending_orders=_trade_rows_excluding_current(
                            pending_orders,
                            resolved_ticket=resolved_ticket,
                            requested_ticket=ticket_id,
                        ),
                        symbol_info=symbol_info,
                        symbol_info_resolver=mt5.symbol_info,
                        gateway=mt5,
                    )
                else:
                    guardrail_block = evaluate_trade_guardrails(
                        guardrail_config,
                        symbol=order.symbol,
                        volume=float(order_volume),
                        stop_loss=candidate_stop_loss,
                        deviation=None,
                        side=side,
                        entry_price=candidate_entry_price,
                        account_info=account_info,
                        symbol_info=symbol_info,
                        symbol_info_resolver=mt5.symbol_info,
                        enforce_safety_policy=False,
                        enforce_account_risk=False,
                        enforce_wallet_risk=False,
                    )
                if guardrail_block is not None:
                    guardrail_block["pending_order_ticket"] = resolved_ticket
                    guardrail_block["ticket_requested"] = ticket_id
                    return guardrail_block

            request = {
                "action": mt5.TRADE_ACTION_MODIFY,
                "order": ticket_id,
                "symbol": order.symbol,
                "volume": order_volume,
                "type": order_type_value,
                "price": float(normalized_price),
                "sl": request_sl,
                "tp": request_tp,
                "comment": comments._normalize_trade_comment(comment, default="mtdata modify pending order"),
            }
            if is_stop_limit and normalized_stop_limit is not None:
                request["stoplimit"] = float(normalized_stop_limit)
            request_magic = validation._safe_int_magic(getattr(order, "magic", None))
            if request_magic is not None:
                request["magic"] = request_magic

            if expiration_specified:
                if normalized_expiration is None:
                    request["type_time"] = mt5.ORDER_TIME_GTC
                else:
                    request["type_time"] = mt5.ORDER_TIME_SPECIFIED
                    request["expiration"] = normalized_expiration
            else:
                current_type_time = getattr(order, "type_time", None)
                current_expiration = getattr(order, "time_expiration", None)
                if current_type_time is not None:
                    request["type_time"] = current_type_time
                    dated = (mt5.ORDER_TIME_SPECIFIED, validation._safe_int_attr(mt5, "ORDER_TIME_SPECIFIED_DAY", 3))
                    if current_type_time in dated and current_expiration:
                        request["expiration"] = int(current_expiration)

            if dry_run:
                preview = {
                    "success": True,
                    "dry_run": True,
                    "actionability": "preview_only",
                    "operation": "modify_pending_order",
                    "scope": "pending_orders",
                    "ticket": ticket_id,
                    "pending_order_ticket": resolved_ticket,
                    "ticket_requested": ticket_id,
                    "symbol": order.symbol,
                    "would_send_order": False,
                    "preview_scope_summary": (
                        "Validated pending-order routing and price levels; no modify request was sent to MT5."
                    ),
                    "applied_price": request.get("price"),
                    "applied_stop_limit_price": request.get("stoplimit"),
                    "applied_sl": request.get("sl"),
                    "applied_tp": request.get("tp"),
                    "applied_expiration": request.get("expiration"),
                    "expiration_explicit": expiration_specified,
                    "expiration_policy": (
                        (
                            "gtc"
                            if normalized_expiration is None
                            else "expires_at"
                        )
                        if expiration_specified
                        else "preserve_existing"
                    ),
                    **(time.expiration_preview(request["expiration"]) if request.get("expiration") else {}),
                    "preview_ok": True,
                    "not_estimated": [
                        "broker_acceptance",
                        "execution_latency",
                    ],
                }
                removed = _protection_removed_fields(
                    explicit_remove_sl,
                    explicit_remove_tp,
                )
                if removed:
                    preview["protection_removed"] = removed
                return preview

            refused = refused_now()  # The price may have moved while the guardrails were checked.
            if refused is not None:
                return refused

            result, comment_fallback, last_error = comments._send_order_with_comment_fallback(
                mt5,
                request,
            )
            if validation._ambiguous_trade_retcode(mt5, getattr(result, "retcode", None)):
                out = {
                    "error": (
                        "Pending-order modification outcome is unknown; the broker "
                        "may have applied the requested changes. Confirm the live "
                        "order before retrying."
                    ),
                    "error_code": "order_send_ambiguous",
                    "ambiguous": True,
                    "pending_order_ticket": resolved_ticket,
                    "ticket_requested": ticket_id,
                    "last_error": last_error,
                }
                if isinstance(comment_fallback, dict):
                    out["comment_fallback"] = comment_fallback
                return out

            result_retcode = getattr(result, "retcode", None)
            no_change_code = validation._safe_int_attr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
            pending_readback = None
            pending_requested: Dict[str, Any] = {}
            pending_adjustments: Dict[str, Dict[str, Any]] = {}
            if result_retcode in {no_change_code, mt5.TRADE_RETCODE_DONE}:
                pending_readback = _pending_modify_readback(
                    mt5,
                    resolved_ticket=resolved_ticket,
                    price_increment=price_increment,
                    digits=digits,
                    price_tol=_protection_level_tolerance(point=price_increment),
                )
                pending_requested = {
                    "applied_price": float(normalized_price),
                    "applied_stop_limit_price": (
                        float(normalized_stop_limit)
                        if normalized_stop_limit is not None
                        else None
                    ),
                    "applied_sl": _normalize_protection_level(
                        request_sl,
                        tol=_protection_level_tolerance(point=price_increment),
                    ),
                    "applied_tp": _normalize_protection_level(
                        request_tp,
                        tol=_protection_level_tolerance(point=price_increment),
                    ),
                }
                if "type_time" in request:
                    pending_requested["applied_type_time"] = validation._safe_int_attr(
                        request,
                        "type_time",
                        request.get("type_time"),
                    )
                if "expiration" in request:
                    pending_requested["applied_expiration"] = validation._safe_int_ticket(
                        request.get("expiration")
                    )
                if pending_readback is not None:
                    pending_adjustments = _readback_adjustments(
                        pending_requested,
                        pending_readback,
                        price_tol=_protection_level_tolerance(point=price_increment),
                    )
            if result_retcode == no_change_code:
                if pending_readback is not None and pending_adjustments:
                    return {
                        "error": (
                            "Broker reported no changes, but the live pending order "
                            "does not match the requested values."
                        ),
                        "retcode": result_retcode,
                        "retcode_name": mt5.retcode_name(result_retcode),
                        "pending_order_ticket": resolved_ticket,
                        "ticket_requested": ticket_id,
                        "requested": pending_requested,
                        "actual": pending_readback,
                        "adjustment": pending_adjustments,
                        "no_change": True,
                    }
                out = {
                    "success": True,
                    "no_change": True,
                    "retcode": result_retcode,
                    "retcode_name": mt5.retcode_name(result_retcode),
                    "comment": getattr(result, "comment", None),
                    "mt5_request_id": getattr(result, "request_id", None),
                    "pending_order_ticket": resolved_ticket,
                    "ticket_requested": ticket_id,
                }
                if pending_readback is None:
                    out.update(
                        {
                            "applied_price": None,
                            "applied_stop_limit_price": None,
                            "applied_sl": None,
                            "applied_tp": None,
                            "applied_expiration": None,
                            "verification_status": "unverified",
                            "warnings": [
                                "Broker reported no changes, but the pending order "
                                "could not be read back."
                            ],
                        }
                    )
                else:
                    out.update(pending_readback)
                    out["verification_status"] = "verified"
                if isinstance(comment_fallback, dict):
                    out["comment_fallback"] = comment_fallback
                return out

            if result_retcode != mt5.TRADE_RETCODE_DONE:
                out = {
                    "error": "Failed to modify pending order",
                    "retcode": result_retcode,
                    "retcode_name": mt5.retcode_name(result_retcode),
                    "comment": result.comment,
                    "mt5_request_id": result.request_id,
                    "last_error": last_error,
                }
                if isinstance(comment_fallback, dict):
                    out["comment_fallback"] = comment_fallback
                return out

            out = {
                "success": True,
                "retcode": result.retcode,
                "retcode_name": mt5.retcode_name(result.retcode),
                "deal": result.deal,
                "order": result.order,
                "comment": result.comment,
                "mt5_request_id": result.request_id,
                "pending_order_ticket": resolved_ticket,
                "ticket_requested": ticket_id,
            }
            if pending_readback is None:
                out.update(
                    {
                        "applied_price": None,
                        "applied_stop_limit_price": None,
                        "applied_sl": None,
                        "applied_tp": None,
                        "applied_expiration": None,
                        "verification_status": "unverified",
                        "warnings": [
                            "Broker accepted the pending-order modification, but the "
                            "live values could not be read back."
                        ],
                    }
                )
            else:
                out.update(pending_readback)
                out["verification_status"] = "verified"
                if pending_adjustments:
                    out["broker_adjusted"] = True
                    out["adjustment"] = pending_adjustments
                    out["warnings"] = [
                        "Broker-reported pending-order values differ from the requested modification."
                    ]
            if isinstance(comment_fallback, dict):
                out["comment_fallback"] = comment_fallback
                if comment_fallback.get("used"):
                    out["warnings"] = [
                        "Broker rejected the comment field; pending order was retried with a minimal MT5-safe comment."
                    ]
            return out

        except time.PendingExpirationValidationError as e:
            return {
                "error": str(e),
                "error_code": e.error_code,
                "expiration_context": dict(e.context),
            }
        except BookUnavailable as exc:
            return exc.answer
        except Exception as e:
            return _unexpected_operation_error(
                "modifying pending order",
                e,
                mt5=mt5,
                context={"ticket": ticket},
            )

    return _modify_pending_order()
