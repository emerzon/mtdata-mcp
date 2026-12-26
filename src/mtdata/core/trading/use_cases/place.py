"""Trade placement use case."""

from __future__ import annotations

import math
import time
import uuid
from contextlib import suppress
from functools import partial
from typing import Any, Callable, Dict, List, Optional

from mtdata.core.trading import closing, comments, validation
from mtdata.core.trading.book import EndCall, find_open
from mtdata.core.trading.execution import _modify_pending_order, _modify_position
from mtdata.core.trading.gateway import create_trading_gateway
from mtdata.core.trading.idempotency import TradeIdempotencyStoreProtocol
from mtdata.core.trading.orders import _TRADE_DECISION_LOCK
from mtdata.core.trading.prepare import OrderPlan, level_distances, refusal
from mtdata.core.trading.requests import TradePlaceRequest
from mtdata.core.trading.use_cases.common import (
    _add_warning,
    _attach_live_guardrail_status,
    _standardize_trade_operation_payload,
    logger,
)
from mtdata.core.trading.use_cases.keys import run_once_per_key
from mtdata.shared.execution_logging import (
    infer_result_success,
    log_operation_finish,
    log_operation_start,
)
from mtdata.utils.quote import positive_quote_value

# What the answer to a live order says first, with the names of the request.
_FIRST = (
    "success", "error", "error_code", "remediation", "account", "ticket", "symbol", "order_type", "volume",
    "unfilled_volume", "price", "stop_limit_price", "slippage_points", "stop_loss", "take_profit", "risk_currency",
    "expiration", "order_status", "magic", "comment", "deal",
)
# What only detail=full adds: other names for the same, and how mtdata has sent and checked the order.
_ONLY_IN_FULL = frozenset({
    "applied_comment", "ask", "auto_close_result", "bid", "deviation", "expiration_broker_time", "expiration_policy",
    "fill_mode_attempts", "fill_status", "filled_volume", "guardrails_enabled", "idempotency_durable",
    "idempotency_scope", "position_ticket", "position_ticket_resolution", "price_source", "requested_comment",
    "requested_volume", "sl_tp_result", "submission_status", "type_filling_used", "would_send_order",
})
# These explain a failure. After a success, they say nothing new.
_ONLY_IN_FAILURES = frozenset({
    "broker_message", "execution_status", "mt5_request_id", "quoted_price", "retcode", "retcode_name",
})


def run_trade_place(
    request: TradePlaceRequest,
    *,
    idempotency_store: Optional[TradeIdempotencyStoreProtocol] = None,
    gateway: Any = None,
    correlation_id: Optional[str] = None,
    find_order: Optional[Callable[..., Dict[str, Any]]] = None,
    **steps: Any,
) -> Dict[str, Any]:
    order = {name: getattr(request, name) for name in (
        "symbol", "volume", "order_type", "price", "stop_limit_price", "stop_loss", "take_profit", "expiration", "comment",
        "magic", "deviation", "require_stop_loss",
    )}
    mark = uuid.uuid4().hex[:8]  # Not the correlation id: HTTP clients choose it, maybe the same one twice.
    answer = run_once_per_key(
        request, lambda: _place(request, order, mark, gateway=gateway, correlation_id=correlation_id, **steps),
        operation="trade_place", store=idempotency_store, gateway=gateway, correlation_id=correlation_id, mark=mark,
        find_order=partial(find_order, **order) if find_order else None,
    )
    return answer if request.dry_run else _shape(answer, full=request.detail == "full")


def _shape(answer: Dict[str, Any], *, full: bool) -> Dict[str, Any]:
    """The answer to a live order: what counts first, and everything else only if somebody asks for it."""
    if answer.get("duplicate") and "filled_volume" in answer:  # Its volume in the answer to a repeated key.
        answer["volume"] = answer["filled_volume"]
    out = {name: answer[name] for name in _FIRST if name in answer}
    out.update((name, value) for name, value in answer.items() if name not in out)
    if full:
        return out
    hidden = _ONLY_IN_FULL | _ONLY_IN_FAILURES if out.get("success") else _ONLY_IN_FULL
    if out.get("ticket"):
        hidden |= {"order"}
    as_wanted = ("unfilled_volume", 0), ("protection_status", "protected")  # The levels themselves are in the answer.
    return {
        name: value for name, value in out.items()
        if name not in hidden and (name, value) not in as_wanted and (value is not None or name == "stop_loss")
    }


def _place(
    request: TradePlaceRequest,
    order: Dict[str, Any],
    mark: str,
    *,
    plan_order: Any,
    place_market_order: Any,
    place_pending_order: Any,
    close_positions: Any,
    gateway: Any = None,
    correlation_id: Optional[str] = None,
) -> Dict[str, Any]:
    started_at = time.perf_counter()
    fields = {
        "correlation_id": correlation_id, "symbol": request.symbol, "order_type": request.order_type,
        "dry_run": request.dry_run,
    }
    log_operation_start(logger, operation="trade_place", **fields)
    pending = request.order_type in validation._PENDING_ORDER_TYPES
    problems = _contradictions(request, pending)
    if problems:
        answer = refusal(problems)
    elif request.dry_run:
        answer = _describe(plan_order(**order), request)
    elif pending:
        with _TRADE_DECISION_LOCK:  # The next order has to count this one, so the terminal has to show it first.
            answer = _compare_with_broker(place_pending_order(**order, tag=mark), gateway)
    else:
        answer = _close_if_unprotected(place_market_order(**order, tag=mark), request, close_positions)
    answer = _standardize_trade_operation_payload(
        answer, operation="trade_place", default_error_code="trade_place_error", request_id=correlation_id,
        dry_run=request.dry_run,
    )
    answer = _attach_live_guardrail_status(answer, dry_run=request.dry_run, gateway=gateway)
    log_operation_finish(
        logger, operation="trade_place", started_at=started_at, success=infer_result_success(answer), **fields,
    )
    return answer


def _contradictions(request: TradePlaceRequest, pending: bool) -> List[Dict[str, Any]]:
    """What is wrong with the request whatever the market does. This needs no terminal."""
    problems: List[Dict[str, Any]] = []

    def refuse(code: str, text: str) -> None:
        problems.append({"error_code": code, "error": text})

    kind = request.order_type
    if not request.symbol.strip():
        refuse("symbol_required", "symbol is required.")
    if pending and request.price is None:
        refuse("invalid_pending_price", f"price is required for {kind} orders.")
    if not pending and request.price is not None:
        refuse("price_not_allowed", (
            f"{kind} is a market order, which has no price. Leave price out, or use {kind}_LIMIT or {kind}_STOP for an "
            "order that waits for this price."
        ))
    if not pending and str(request.expiration or "GTC").strip().upper() not in ("", "GTC"):
        refuse("expiration_not_allowed", (
            f"{kind} is a market order, which is carried out at once. Only pending orders expire."
        ))
    if kind in validation._STOP_LIMIT_ORDER_TYPES and request.stop_limit_price is None:
        refuse("invalid_stop_limit_price", (
            f"stop_limit_price is required for {kind} orders: the limit that counts once price is reached."
        ))
    if kind not in validation._STOP_LIMIT_ORDER_TYPES and request.stop_limit_price is not None:
        refuse("stop_limit_price_not_allowed", "stop_limit_price is only for BUY_STOP_LIMIT and SELL_STOP_LIMIT orders.")
    return problems


def _describe(plan: OrderPlan, request: TradePlaceRequest) -> Dict[str, Any]:
    """The preview: the decision first, then the order as it would be sent, and what it could cost."""
    shown, order = plan.shown, plan.request
    entry = shown.get("stop_limit_price") or order.get("price")
    levels = plan.sent_levels
    guardrails = shown.get("guardrails_preview") or {}
    preview: Dict[str, Any] = {
        "success": True,
        "preview_ok": not plan.problems,
        "dry_run": True,
        "would_send_order": False,
        **(refusal(plan.problems) if plan.problems else {
            "blockers": [],
            "message": (
                "Nothing was sent. The broker has not seen this order: it decides about margin, levels and fill. "
                "Repeat the call with --dry-run false to send it."
            ),
        }),
        "symbol": plan.symbol,
        "order_type": plan.order_type,
        "volume": plan.volume,
        "bid": shown.get("bid"),
        "ask": shown.get("ask"),
        "spread_points": shown.get("spread_points"),
        "spread_pips": shown.get("spread_pips"),
        "price" if plan.pending else "estimated_fill_price": order.get("price"),
        "stop_limit_price": shown.get("stop_limit_price"),
        "stop_loss": levels.get("sl"),
        "take_profit": levels.get("tp"),
        **level_distances(plan, entry),
        "candidate_risk": shown.get("candidate_risk"),
        "margin_required": shown.get("margin_required"),
        "margin_free": shown.get("margin_free"),
        "margin_level_after_pct": shown.get("margin_level_after_pct"),
        "deviation": order.get("deviation") if not plan.pending and shown.get("deviation_enforced") is not False else None,
    }
    if plan.netting:
        preview.update(position_effect=plan.effect, position_volume_after=plan.volume_after() if not plan.pending else None)
    preview.update(plan.expiration_shown)
    comment = comments._normalize_trade_comment(
        request.comment, default="mtdata pending order" if plan.pending else "mtdata order",
    )
    if change := comments.comment_change(request.comment, comment):
        plan.warn("comment_changed", change)
    preview.update(guardrails_enabled=bool(guardrails.get("enabled")), warnings=plan.warnings or None)
    if request.detail != "compact":
        preview.update(
            quote_context=shown.get("quote_context"), account_state=shown.get("account_state"),
            guardrails_preview=guardrails, min_distance_points=shown.get("min_distance_points"),
            deviation=order.get("deviation"), deviation_enforced=shown.get("deviation_enforced"), magic=order.get("magic"),
            applied_comment=comment,
        )
    return {name: value for name, value in preview.items() if value is not None}


def _compare_with_broker(answer: Dict[str, Any], gateway: Any) -> Dict[str, Any]:
    """Show a pending order as the broker keeps it. It must not wait without the stop loss that it was to have."""
    if not answer.get("success"):
        return answer
    wanted = {name: answer[name] for name in ("stop_loss", "take_profit") if answer.get(name)}
    mt5, ticket = create_trading_gateway(gateway), answer["ticket"]
    kind, row = _find_placed(mt5, ticket)
    if row is not None and "stop_loss" in wanted and not row.sl:
        change = _modify_pending_order if kind == "orders" else _modify_position
        why = change(ticket, **wanted, gateway=mt5).get("error") or ""
        kind, row = _find_placed(mt5, ticket)
        if row is None or not row.sl:
            return _cancel_without_stop(answer, mt5, kind, row, why)
    if row is None:
        if wanted:
            _add_warning(answer, "levels_not_checked", (
                "The terminal does not show the order yet, so nobody knows whether the broker keeps its stop and target."
            ))
        return answer
    if kind == "positions":
        answer.update(order_status="filled", fill_status="filled", price=row.price_open)
    kept = dict(zip(("stop_loss", "take_profit"), validation._position_protection_levels(row)))
    answer.update(kept)
    others = [
        f"{name} {kept[name]} instead of {level}" if kept[name] else f"no {name} instead of {level}"
        for name, level in wanted.items() if not math.isclose(kept[name] or 0.0, level)
    ]
    if others:
        _add_warning(answer, "broker_adjusted", f"The broker has set {' and '.join(others)}.")
    return answer


def _find_placed(mt5: Any, ticket: int) -> tuple[Optional[str], Any]:
    """The pending order, or its position if it was filled at once. None if the terminal shows neither within a second."""
    with suppress(EndCall):  # It does not hand out its lists.
        for wait in (0.0, 0.1, 0.3, 0.6):
            time.sleep(wait)
            for kind in ("orders", "positions"):
                if row := find_open(mt5, kind, ticket, purpose="check the levels of the order"):
                    return kind, row
    return None, None


def _cancel_without_stop(answer: Dict[str, Any], mt5: Any, kind: Optional[str], row: Any, why: str) -> Dict[str, Any]:
    """Cancel an order that waits without its stop loss. One that cannot be read may have it by now."""
    ticket, stop = answer["ticket"], answer["stop_loss"]
    if kind == "orders" and closing.cancel_orders(mt5, [row], closing.Run())[0].result == "cancelled":
        answer.update(order_status="cancelled", error=(
            f"The broker did not keep the stop loss of this order, so mtdata has cancelled it. Nothing was bought or sold. {why}"
        ).strip())
    else:
        answer.update(
            error=f"The broker did not keep the stop loss {stop} of order {ticket}, and mtdata could not set it. {why}".strip(),
            remediation=f"Set it at once with trade_modify --ticket {ticket} --stop-loss {stop} --dry-run false. "
            "trade_get_pending and trade_get_open show whether it is waiting or filled.",
        )
    answer.update(success=False, error_code="protection_not_applied", stop_loss=None)
    return answer


def _close_if_unprotected(answer: Dict[str, Any], request: TradePlaceRequest, close_positions: Any) -> Dict[str, Any]:
    """Close a position that the broker opened without the stop or target that the order asked for."""
    result = answer.get("sl_tp_result") or {}
    status, wanted = result.get("status"), result.get("requested")
    if status == "closed":
        ended = answer["exit"]
        _add_warning(
            answer, "position_closed_already", f"The position was closed again at {ended['price']} by {ended['reason']}.",
        )
        return answer
    if status not in ("failed", "unverified") or not wanted:
        return answer
    ticket = answer.get("position_ticket")
    why = result.get("error") or ""
    levels = " and ".join(f"{name} {wanted[key]}" for key, name in (("sl", "stop loss"), ("tp", "target")) if key in wanted)
    flags = "".join(f" --{name} {wanted[key]}" for key, name in (("sl", "stop-loss"), ("tp", "take-profit")) if key in wanted)
    set_them = f"trade_modify --ticket {ticket or 'TICKET'}{flags} --dry-run false"
    said = [answer["error"]] if answer.get("error") else []
    answer["success"] = False
    if result.get("kept_from_position"):
        # The order added to a position that has lost its levels. Closing the added part would not bring them back.
        answer.update(
            error=" ".join([*said, f"The order was carried out, but the position no longer shows its {levels}. {why}"]),
            error_code="position_levels_lost", remediation=f"Set them at once: {set_them}",
        )
        return answer
    closed = _close_fill(answer, request, close_positions)
    answer.update(
        auto_close_result=closed, error_code="protection_not_applied" if status == "failed" else "protection_not_verified",
    )
    if closed.get("result") in ("closed", "reduced", "already_closed"):
        price = f" at {closed['price']}" if closed.get("price") else ""
        profit = f", with a result of {closed['net_pnl']:.2f}" if closed.get("net_pnl") is not None else ""
        # On a netting account, others can have added to the position in the meantime. Their part stays open.
        others = closed["position_volume_left"] if closed["result"] == "reduced" else 0.0
        what = f"the {closed['closed_volume']:g} lots of the order" if others else "it"
        how = "and it is closed already" if closed["result"] == "already_closed" else (
            f"so mtdata closed {what} again{price}{profit}"
        )
        said.append(f"The position did not get the {levels} of its order, {how}. {why}".strip())
        if others:
            said.append(f"The {others:g} lots that somebody else has added stay open.")
        answer.update(error=" ".join(said), protection_status="auto_closed_after_sl_tp_fail")
        return answer
    said.append(
        f"The position{f' {ticket}' if ticket else ''} may be open without the {levels} of its order, and mtdata could not "
        f"close it. {why} {closed.get('error') or ''}".strip()
    )
    find = "" if ticket else "Find its ticket with trade_get_open. "
    answer.update(
        error=" ".join(said),
        remediation=f"{find}Set the levels at once with {set_them}, or close the position with trade_close.",
    )
    return answer


def _close_fill(answer: Dict[str, Any], request: TradePlaceRequest, close_positions: Any) -> Dict[str, Any]:
    """Close only what is proven to be this order's fill, never a position that merely has the number of an order."""
    found = answer.get("position_ticket_resolution")
    ticket = validation._safe_int_ticket(answer.get("position_ticket"))
    if ticket is None or not isinstance(found, dict) or found.get("matched") is not True:
        return {"error": "Auto-close skipped: it is not certain which volume belongs to this order."}
    if answer.get("execution_status") not in {"complete", "partial"} or answer.get("ambiguous") is True:
        return {"error": "Auto-close skipped: execution unverified."}
    volume = positive_quote_value(answer.get("filled_volume"))
    if volume is None or volume > request.volume + 1e-12:
        return {"error": "Auto-close skipped: filled volume unverified."}
    slippage = {} if request.deviation is None else {"deviation": request.deviation}
    return close_positions(
        ticket=ticket, volume=found.get("position_volume") or volume, symbol=request.symbol, side=request.order_type,
        magic=found.get("magic_filter"), comment="AUTO-CLOSE: TP/SL protection unresolved", **slippage,
    )
