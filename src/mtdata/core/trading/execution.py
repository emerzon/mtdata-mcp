"""Changes of positions and pending orders: new levels, prices and expirations. Preview and live run take the same steps."""

from __future__ import annotations

import math
import time as _stdlib_time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from ...bootstrap.settings import trade_guardrails_config
from ...utils.coercion import exact_integer
from ...utils.mt5 import ORDER_NOT_SENT
from ...utils.quote import positive_quote_value
from ...utils.time import format_epoch_utc
from . import common, prepare, time, validation
from .book import BookUnavailable, EndCall, find_open, unknown_side
from .gateway import (
    MT5TradingGateway,
    create_trading_gateway,
    send_order_once,
    trading_connection_error,
)
from .refusals import explain_refusal
from .safety import (
    _account_uses_netting,
    _build_guardrail_block,
    _estimate_order_risk_currency,
    _guardrail_snapshot,
    _guardrails_ignored_for_demo,
    _resolve_existing_symbol_net,
    account_number,
    evaluate_trade_guardrails,
    load_guardrail_book_snapshots,
    pending_order_risk_increased,
)
from .time import ExpirationValue

# The lists of the terminal follow the broker with a delay, so new values are looked for during one second.
_LOOKS = (0.0, 0.05, 0.15, 0.3, 0.5)
_NOUNS = {"positions": "position", "orders": "pending order"}


@dataclass
class _Change:
    """A position or pending order as it is, and as it shall be."""

    kind: str  # "positions" or "orders"
    row: Any
    side: str
    volume: float
    plan: prepare.OrderPlan  # collects problems and warnings
    before: Dict[str, Any]
    after: Dict[str, Any]

    @property
    def name(self) -> str:
        return f"{_NOUNS[self.kind]} {self.row.ticket}"

    def entry(self, values: Dict[str, Any]) -> Optional[float]:
        """Where a loss up to the stop is counted from: the present price, or the entry of a pending order."""
        if self.kind == "orders":
            return values["stop_limit_price"] or values["price"]
        return positive_quote_value(getattr(self.row, "price_current", None)) or positive_quote_value(self.row.price_open)

    def same(self, one: Dict[str, Any], other: Dict[str, Any], name: str) -> bool:
        first, second = one[name], other[name]
        if not isinstance(first, float) or not isinstance(second, float):
            return first == second
        tolerance = validation._protection_level_tolerance(point=validation._safe_float_attr(self.plan.info, "point"))
        return validation._protection_levels_match(first, second, tol=tolerance)


def _modify_position(
    ticket: Union[int, str], stop_loss: Optional[float] = None, take_profit: Optional[float] = None, dry_run: bool = False,
    gateway: Optional[MT5TradingGateway] = None,
) -> Dict[str, Any]:
    """Change the levels of a position, or preview that. A level of zero removes it."""
    return _modify("positions", ticket, dry_run, gateway, stop_loss=stop_loss, take_profit=take_profit)


def _modify_pending_order(
    ticket: Union[int, str], price: Optional[float] = None, stop_limit_price: Optional[float] = None,
    stop_loss: Optional[float] = None, take_profit: Optional[float] = None, expiration: Optional[ExpirationValue] = None,
    dry_run: bool = False, gateway: Optional[MT5TradingGateway] = None,
) -> Dict[str, Any]:
    """Change the price, the levels or the end of a pending order, or preview that."""
    return _modify(
        "orders", ticket, dry_run, gateway, price=price, stop_limit_price=stop_limit_price, stop_loss=stop_loss,
        take_profit=take_profit, expiration=expiration,
    )


def _modify(
    kind: str, ticket: Union[int, str], dry_run: bool, gateway: Optional[MT5TradingGateway], **wanted: Any,
) -> Dict[str, Any]:
    mt5 = create_trading_gateway(gateway=gateway)
    connection_error = trading_connection_error(mt5)
    if connection_error is not None:
        return connection_error
    try:
        change = _prepare(mt5, kind, ticket, **wanted)
    except EndCall as end:
        return end.answer
    plan = change.plan
    if not plan.problems and all(change.same(change.before, change.after, name) for name in change.after):
        return {
            "success": True, "no_change": True, "no_action": True, "ticket": change.row.ticket,
            "message": f"Nothing was sent: {change.name} is like that already.",
        }
    if dry_run and (problem := common.terminal_problem(mt5)):
        plan.refuse(problem["error_code"], problem["error"], problem["remediation"])
    _check_guardrails(mt5, change)
    # The price can move while the limits are checked, so this comes last.
    present = {"price": change.before["price"]} if kind == "orders" else change.before
    prepare.check_change(plan, present, mt5.symbol_info_tick(change.row.symbol))
    if plan.problems:
        return {**prepare.refusal(plan.problems), "ticket": change.row.ticket, "symbol": plan.symbol}
    if dry_run:
        return {"success": True, "blockers": [], "message": "Nothing was sent.", **_describe(mt5, change, change.after)}
    reply, last_error = send_order_once(mt5, _request(mt5, change))
    return _outcome(mt5, change, reply, last_error)


# --- the change


def _values(kind: str, row: Any) -> Dict[str, Any]:
    """What can be changed, as the terminal shows it. None stands for a level that is not set."""
    levels = {"stop_loss": positive_quote_value(row.sl), "take_profit": positive_quote_value(row.tp)}
    if kind == "positions":
        return levels
    return {
        "price": positive_quote_value(row.price_open),
        "stop_limit_price": positive_quote_value(getattr(row, "price_stoplimit", None)), **levels,
        "expiration": (
            validation._safe_int_attr(row, "type_time", 0), validation._safe_int_attr(row, "time_expiration", 0),
        ),
    }


def _prepare(
    mt5: Any, kind: str, ticket: Union[int, str], *, price: Optional[float] = None,
    stop_limit_price: Optional[float] = None, stop_loss: Optional[float] = None, take_profit: Optional[float] = None,
    expiration: Optional[ExpirationValue] = None,
) -> _Change:
    """Find the position or order, and put together what it shall be. What is not given stays as it is."""
    number = validation._safe_int_ticket(ticket)
    if number is None:
        raise EndCall({"error": f"Invalid ticket {ticket!r}", "error_code": "invalid_ticket"})
    row = find_open(mt5, kind, number, purpose=f"change {_NOUNS[kind]} {number}", by_identifier=kind == "positions")
    if row is None:
        raise EndCall(validation.ticket_not_found_error(
            number, checked_scopes=["positions" if kind == "positions" else "pending_orders"],
        ))
    info = mt5.symbol_info(row.symbol)
    if info is None:
        raise EndCall({"error": f"Failed to get symbol info for {row.symbol}", "error_code": "symbol_unavailable"})
    waiting = kind == "orders"
    side = validation._pending_order_side(row.type, mt5) if waiting else validation._resolve_position_side(row, mt5)
    if side is None:
        raise EndCall(unknown_side(kind, row.ticket))
    volume = _remaining_volume(row) if waiting else validation._safe_float_attr(row, "volume")
    before = _values(kind, row)
    plan = prepare.OrderPlan(row.symbol, validation.order_type_name(row.type) if waiting else side, volume, info=info)
    is_stop_limit = plan.order_type in validation._STOP_LIMIT_ORDER_TYPES
    prepare._check_prices(
        plan, price, stop_limit_price,
        None if validation._zero_price_requested(stop_loss) else stop_loss,
        None if validation._zero_price_requested(take_profit) else take_profit,
    )
    after = {
        **before,
        "stop_loss": before["stop_loss"] if stop_loss is None else plan.levels.get("sl"),
        "take_profit": before["take_profit"] if take_profit is None else plan.levels.get("tp"),
    }
    if waiting:
        if price is not None:
            after["price"] = plan.request["price"]
        if is_stop_limit and stop_limit_price is not None:
            after["stop_limit_price"] = plan.request["stoplimit"]
        plan.request.update(price=after["price"], stoplimit=after["stop_limit_price"])
        if expiration not in (None, ""):
            end: Dict[str, Any] = {}
            prepare._set_expiration(mt5, plan, end, expiration)
            after["expiration"] = (end.get("type_time", 0), end.get("expiration", 0))
        if stop_limit_price is not None and not is_stop_limit:
            plan.refuse(
                "stop_limit_price_not_allowed", "stop_limit_price is only for BUY_STOP_LIMIT and SELL_STOP_LIMIT orders.",
            )
        if is_stop_limit and stop_limit_price is None and before["stop_limit_price"] is None:
            plan.refuse("invalid_stop_limit_price", f"Pending order {row.ticket} has no valid limit price to keep.")
        if price is None and before["price"] is None:
            plan.refuse("invalid_pending_price", f"Pending order {row.ticket} has no valid price to keep.")
    plan.levels = {
        name: after[level] for name, level in (("sl", "stop_loss"), ("tp", "take_profit")) if after[level] is not None
    }
    if row.ticket != number:
        plan.warn("ticket_changed", f"Position {number} now has the ticket {row.ticket}.")
    return _Change(kind, row, side, volume, plan, before, after)


def _remaining_volume(order: Any) -> float:
    volume = next((
        getattr(order, name) for name in ("volume_current", "volume_initial", "volume") if getattr(order, name, None) is not None
    ), None)
    if positive_quote_value(volume) is None:
        raise EndCall({
            "error": f"Pending order {order.ticket} has no positive remaining volume; refusing to modify it.",
            "error_code": "invalid_pending_order_volume",
        })
    return float(volume)


def _request(mt5: Any, change: _Change) -> Dict[str, Any]:
    row, after = change.row, change.after
    levels = {"sl": after["stop_loss"] or 0.0, "tp": after["take_profit"] or 0.0}
    magic = validation._safe_int_magic(getattr(row, "magic", None))
    also = {} if magic is None else {"magic": magic}
    if change.kind == "positions":
        return {"action": mt5.TRADE_ACTION_SLTP, "symbol": row.symbol, "position": row.ticket, **levels, **also}
    request = {
        "action": mt5.TRADE_ACTION_MODIFY, "order": row.ticket, "symbol": row.symbol, "volume": change.volume,
        "type": row.type, "price": after["price"], **levels, "type_time": after["expiration"][0], **also,
    }
    if after["stop_limit_price"] is not None:
        request["stoplimit"] = after["stop_limit_price"]
    dated = (mt5.ORDER_TIME_SPECIFIED, validation._safe_int_attr(mt5, "ORDER_TIME_SPECIFIED_DAY", 3))
    if after["expiration"][0] in dated and after["expiration"][1]:
        request["expiration"] = after["expiration"][1]
    return request


# --- the answer


def _describe(mt5: Any, change: _Change, after: Dict[str, Any]) -> Dict[str, Any]:
    """The position or order before and after the change, and what that means for the loss at its stop."""
    row, before = change.row, change.before
    out: Dict[str, Any] = {"ticket": row.ticket, "symbol": row.symbol}
    out["side" if change.kind == "positions" else "order_type"] = change.plan.order_type
    out["volume"] = change.volume
    for name in after:
        old, new = before[name], after[name]
        if name == "expiration":
            old, new = (_end_in_words(mt5, *value) for value in (old, new))
        if change.same(before, after, name):
            out.update({name: new} if new is not None else {})
        else:
            out.update({f"previous_{name}": old, f"new_{name}": new})
            if name == "expiration" and after[name][1]:
                out["expiration_broker_time"] = time.expiration_preview(after[name][1])["expiration_broker_time"]
    stop_change = _stop_change(change, after)
    if stop_change is None:
        return {**out, "warnings": change.plan.warnings} if change.plan.warnings else out
    out["stop_change"] = stop_change
    risks = [_loss_at_stop(mt5, change, values) for values in (before, after)]
    equity = account_number(_account(mt5), "equity") or 0.0
    if stop_change != "unchanged":
        out["risk_to_stop"] = {
            f"{when}{unit}": round(risk * factor, 2)
            for when, risk in zip(("before", "after"), risks) if risk is not None
            for unit, factor in (("", 1.0), ("_pct_of_equity", 100.0 / equity if equity > 0 else None)) if factor
        }
    warnings = list(change.plan.warnings)
    if stop_change == "removed":
        warnings.append({"code": "stop_removed", "message": (
            f"After this change, nothing limits the loss of {change.name}: it has no stop loss."
        )})
    elif stop_change == "widened":
        text = "The stop loss is further away than before."
        if None not in risks:
            start = "present price" if change.kind == "positions" else "entry"
            share = f" ({risks[1] / equity:.1%} of the equity)" if equity > 0 else ""
            text += f" From the {start} to the stop, {risks[1]:,.2f} can be lost{share} instead of {risks[0]:,.2f}."
        warnings.append({"code": "stop_widened", "message": text})
    return {**out, "warnings": warnings} if warnings else out


def _end_in_words(mt5: Any, kind: int, ends: int) -> str:
    if ends:
        return format_epoch_utc(ends)
    return "DAY" if kind == validation._safe_int_attr(mt5, "ORDER_TIME_DAY", 1) else "GTC"


def _stop_change(change: _Change, after: Dict[str, Any]) -> Optional[str]:
    """Whether the stop limits the loss more or less than before. None if there is none before and after."""
    old, new = change.before["stop_loss"], after["stop_loss"]
    if old is None or new is None:
        return None if old == new else "added" if old is None else "removed"
    sign = 1 if change.side == "BUY" else -1
    entries = change.entry(change.before), change.entry(after)
    further = round(sign * ((entries[1] - new) - (entries[0] - old)), 10)
    point = validation._safe_float_attr(change.plan.info, "point")
    if abs(further) <= validation._protection_level_tolerance(point=point):
        return "unchanged"
    return "widened" if further > 0 else "tightened"


def _loss_at_stop(mt5: Any, change: _Change, values: Dict[str, Any]) -> Optional[float]:
    if values["stop_loss"] is None:
        return None
    return _estimate_order_risk_currency(
        symbol_info=change.plan.info, volume=change.volume, entry_price=change.entry(values),
        stop_loss=values["stop_loss"], side=change.side, wrong_side_policy="secured", gateway=mt5,
        opened=change.row.price_open if change.kind == "positions" else None,
    )[0]


def _account(mt5: Any) -> Any:
    try:
        return mt5.account_info()
    except Exception:
        return None


def _outcome(mt5: Any, change: _Change, reply: Any, last_error: Any) -> Dict[str, Any]:
    """What became of a change. After an unclear reply, the lists of the terminal decide."""
    try:
        code = exact_integer(getattr(reply, "retcode", None))
    except ValueError:
        code = None
    text, ticket = getattr(reply, "comment", None), change.row.ticket
    said = {name: value for name, value in {
        "retcode": code, "retcode_name": None if code is None else mt5.retcode_name(code), "broker_message": text or None,
        "mt5_request_id": getattr(reply, "request_id", None),
    }.items() if value is not None}
    if reply is not None and code == ORDER_NOT_SENT:
        return {
            "success": False, "error": f"The change did not leave this computer. MetaTrader says: {text}.",
            "error_code": "order_not_sent", "ticket": ticket,
            "remediation": "Correct what MetaTrader names, or check that the terminal is running, and try again.",
        }
    unclear = reply is None or validation._ambiguous_trade_retcode(mt5, code)
    unchanged = code == validation._safe_int_attr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
    refused = not (unclear or unchanged or validation._retcode_is_accepted(mt5, code))
    shown = _look(mt5, change, once=refused)
    head = {"success": True, "order_sent": True}
    if shown == {}:
        return {
            "success": False, "order_sent": True, "ticket": ticket,
            "error_code": "position_closed" if change.kind == "positions" else "order_gone",
            "error": f"There is nothing left to change: {change.name} is gone.",
            "remediation": "trade_get_open and trade_history show what became of it.", **said,
        }
    if refused:
        return {**explain_refusal(code, text, f"change {change.name}"), "ticket": ticket, "symbol": change.plan.symbol, **said}
    if shown is not None and all(change.same(shown, change.after, name) for name in change.after):
        out = {**head, **_describe(mt5, change, shown), "verification_status": "verified", **said}
        return {**out, "no_change": True} if unchanged else out
    wanted = [name for name in change.after if not change.same(change.before, change.after, name)]
    # Somebody else can have changed what this request leaves alone. That says nothing about it.
    moved = shown is not None and any(not change.same(shown, change.before, name) for name in wanted)
    if unclear or unchanged and not moved:
        seen = "cannot be read now" if shown is None else "does not show the change"
        problem: Dict[str, Any] = {
            "error_code": "change_not_applied",
            "error": f"The broker says that there is nothing to change, but {change.name} {seen}.",
        }
        if unclear:
            problem = {
                "error_code": "order_send_ambiguous", "ambiguous": True,
                "error": f"MetaTrader gave no clear answer, and {change.name} {seen}. The change may still be carried out.",
                "remediation": "Look at trade_get_open and trade_get_pending before you send it again.",
            }
            if not validation._is_success_last_error(last_error):
                problem["last_error"] = last_error
        return {"success": False, **problem, "order_sent": True, "ticket": ticket, "symbol": change.plan.symbol, **said}
    if moved:
        out = {**head, **_describe(mt5, change, shown), "verification_status": "verified", "broker_adjusted": True, **said}
        out.update({
            f"requested_{name}": _end_in_words(mt5, *change.after[name]) if name == "expiration" else change.after[name]
            for name in shown if not change.same(shown, change.after, name)
        })
        note = "broker_adjusted", "The broker has set other values than the ones that were asked for."
    else:
        out = {**head, **_describe(mt5, change, change.after), "verification_status": "pending", **said}
        note = "change_not_visible_yet", (
            "The broker has accepted the change, but the terminal does not show it yet. Look at it again in a moment."
        )
    out["warnings"] = [*out.get("warnings", ()), {"code": note[0], "message": note[1]}]
    return out


def _look(mt5: Any, change: _Change, *, once: bool) -> Optional[Dict[str, Any]]:
    """The values that the terminal shows, as soon as they are the new ones, or after a second if not only ``once``.

    Empty if the position or order is gone, None if the list cannot be read.
    """
    shown: Optional[Dict[str, Any]] = None
    for wait in _LOOKS[:1] if once else _LOOKS:
        if wait:
            _stdlib_time.sleep(wait)
        try:
            row = find_open(mt5, change.kind, change.row.ticket, purpose=f"tell what {change.name} looks like now")
        except BookUnavailable:
            return None
        if row is None:
            return {}
        shown = _values(change.kind, row)
        if all(change.same(shown, change.after, name) for name in change.after):
            break
    return shown


# --- guardrails


def _check_guardrails(mt5: Any, change: _Change) -> None:
    stops = {"current_stop_loss": change.before["stop_loss"], "candidate_stop_loss": change.after["stop_loss"]}
    if change.plan.problems:
        return
    if change.kind == "positions":
        block = _evaluate_position_modify_guardrails(
            mt5, position=change.row, side=change.side, symbol_info=change.plan.info, **stops,
        )
    else:
        block = _evaluate_order_modify_guardrails(mt5, change, **stops)
    if block is None:
        return
    details = {name: value for name, value in block.items() if name not in ("success", "error", "error_code")}
    rule = f" ({block['guardrail_rule']})" if block.get("guardrail_rule") else ""
    text = f"Change blocked by guardrails{rule}: {' '.join(block['violations'])}" if block.get("violations") else block["error"]
    change.plan.refuse(block.get("error_code") or "trade_guardrail_blocked", text, **details)


def _rows_except(rows: Optional[List[Any]], ticket: int) -> List[Any]:
    """The other positions or orders, for limits that count this one with its new values."""
    return [
        row for row in rows or ()
        if ticket not in (getattr(row, "ticket", None), getattr(row, "identifier", None))
    ]


def _evaluate_position_modify_guardrails(
    mt5: Any,
    *,
    position: Any,
    side: str,
    symbol_info: Any,
    current_stop_loss: Optional[float],
    candidate_stop_loss: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Refuse a stop that raises the risk beyond the limits of the account, or that is missing if one is required."""
    guardrail_config = _guardrail_snapshot(trade_guardrails_config)
    position_volume = validation._safe_float_attr(position, "volume")
    entry_price = validation._safe_float_attr(position, "price_current")
    if entry_price is None or not math.isfinite(float(entry_price)) or entry_price <= 0.0:
        entry_price = validation._safe_float_attr(position, "price_open")
    if not guardrail_config.is_enabled() or position_volume is None:
        return None
    if candidate_stop_loss is None:
        risk_increased = current_stop_loss is not None
    elif current_stop_loss is None:
        risk_increased = False
    else:
        risk_increased = (candidate_stop_loss < current_stop_loss) == (side == "BUY") and (
            candidate_stop_loss != current_stop_loss
        )
    stop_loss_required = bool(
        guardrail_config.safety_policy.require_stop_loss
        or guardrail_config.wallet_risk_limits.has_configured_values()
    )
    if not risk_increased and not (stop_loss_required and candidate_stop_loss is None):
        return None
    account_info = _account(mt5)
    if _guardrails_ignored_for_demo(guardrail_config, account_info=account_info):
        return None
    if stop_loss_required and candidate_stop_loss is None:
        return _build_guardrail_block(
            ["Configured trading safety requires a stop-loss."],
            rule="safety_policy",
            context={"symbol": position.symbol, "side": side},
        )
    positions, pending_orders, snapshot_error = load_guardrail_book_snapshots(
        mt5,
        guardrail_config,
        account_info=account_info,
    )
    if snapshot_error is not None:
        return snapshot_error
    return evaluate_trade_guardrails(
        guardrail_config,
        symbol=position.symbol,
        volume=abs(float(position_volume)),
        stop_loss=candidate_stop_loss,
        deviation=None,
        side=side,
        entry_price=entry_price,
        account_info=account_info,
        existing_positions=_rows_except(positions, position.ticket),
        existing_pending_orders=pending_orders,
        symbol_info=symbol_info,
        symbol_info_resolver=mt5.symbol_info,
        enforce_safety_policy=False,
        gateway=mt5,
    )


def _evaluate_order_modify_guardrails(
    mt5: Any, change: _Change, *, current_stop_loss: Optional[float], candidate_stop_loss: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Refuse a change that raises the risk of a pending order beyond the limits.

    An order that had no stop is only checked against the kill switch and the rules for symbols, and not at all if it
    just gets one.
    """
    guardrail_config = _guardrail_snapshot(trade_guardrails_config)
    info, entry = change.plan.info, change.entry(change.after)
    risk_increased = pending_order_risk_increased(
        symbol_info=info,
        side=change.side,
        volume=change.volume,
        existing_entry_price=change.entry(change.before),
        existing_stop_loss=current_stop_loss,
        candidate_entry_price=entry,
        candidate_stop_loss=candidate_stop_loss,
        gateway=mt5,
    )
    first_stop = candidate_stop_loss is not None and entry == change.entry(change.before)
    if not guardrail_config.is_enabled() or not (risk_increased or current_stop_loss is None and not first_stop):
        return None
    account_info = _account(mt5)
    checked: Dict[str, Any] = {
        "enforce_safety_policy": False, "enforce_account_risk": False, "enforce_wallet_risk": False,
    }
    if risk_increased:
        positions, pending_orders, snapshot_error = load_guardrail_book_snapshots(
            mt5,
            guardrail_config,
            account_info=account_info,
        )
        if snapshot_error is not None:
            return snapshot_error
        held_side, held = _resolve_existing_symbol_net(symbol=change.plan.symbol, existing_positions=positions)
        change.plan.netting = _account_uses_netting(account_info)
        need = prepare.margin_need(mt5, change.plan, entry, 0.0 if held_side in (None, change.side) else held)
        checked = {
            "existing_positions": positions, "existing_pending_orders": _rows_except(pending_orders, change.row.ticket),
            "margin_level_after": prepare.level_after(account_info, *need), "pending": True, "gateway": mt5,
        }
    return evaluate_trade_guardrails(
        guardrail_config,
        symbol=change.plan.symbol,
        volume=change.volume,
        stop_loss=candidate_stop_loss,
        deviation=None,
        side=change.side,
        entry_price=entry,
        account_info=account_info,
        symbol_info=info,
        symbol_info_resolver=mt5.symbol_info,
        **checked,
    )
