"""Changes of positions and pending orders: new levels, prices and expirations. Preview and live run take the same steps."""

from __future__ import annotations

import math
import time as _stdlib_time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Optional, Union

from ...bootstrap.settings import trade_guardrails_config
from ...shared.request_context import mark_as_protective
from ...shared.trade_limits import TradeLimits
from ...utils.coercion import exact_integer
from ...utils.mt5 import ORDER_NOT_SENT
from ...utils.quote import positive_quote_value
from ...utils.time import format_epoch_utc
from . import common, prepare, time, validation
from .book import BookUnavailable, EndCall, find_open, unknown_side
from .gateway import (
    MT5TradingGateway,
    account_changed_error,
    create_trading_gateway,
    send_order_once,
    trading_connection_error,
)
from .orders import _TRADE_DECISION_LOCK
from .refusals import explain_refusal
from .safety import (
    _account_uses_netting,
    _estimate_order_risk_currency,
    _guardrail_snapshot,
    _resolve_existing_symbol_net,
    account_number,
    evaluate_trade_guardrails,
    load_guardrail_book_snapshots,
    pending_order_risk_increased,
)
from .sizing import broker_pnl
from .time import ExpirationValue

# The lists of the terminal follow the broker with a delay, so new values are looked for during one second. A fill, a stop
# or a target takes the broker 0.25 to 0.5 s, in which it refuses every change.
_LOOKS = (0.0, 0.05, 0.15, 0.3, 0.5)
_GONE_OR_BUSY = {10013, 10029, 10035, 10036}  # INVALID, FROZEN, INVALID_ORDER, POSITION_CLOSED
_WRONG_PRICE = {10015, 10016}  # INVALID_PRICE, INVALID_STOPS: the terminal compares prices that stay, too.
_NOW_A_LIMIT = "Its price is its limit from now on. Send the change again if you still want it."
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

    @property
    def wanted(self) -> List[str]:
        """The names of the values that this request changes. All others go out as they were read."""
        return [name for name in self.after if not self.same(self.before, self.after, name)]

    @property
    def moves(self) -> bool:
        """Whether a pending order gets another price, limit or end. The next quote may fill it then."""
        return bool({"price", "stop_limit_price", "expiration"} & {*self.wanted})

    @property
    def adds_risk(self) -> bool:
        """Whether this change has to respect the limits. A closer stop, a first one and a target always work."""
        return self.moves or _stop_change(self, self.after) in ("widened", "removed")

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
    with ExitStack() as turn:
        try:
            for _attempt in range(3):
                change = _prepare(mt5, kind, ticket, **wanted)
                if not dry_run and change.adds_risk:
                    if problem := account_changed_error():
                        return problem
                    if _had_to_wait(turn) and not _is_as_read(mt5, change):
                        continue
                answer = _check(mt5, change, dry_run)
                if answer is not None:
                    return answer
                if _is_as_read(mt5, change):
                    break
            else:
                return {
                    "success": False, "error": f"Another program keeps changing {change.name}. Nothing was sent.",
                    "error_code": "order_changed" if kind == "orders" else "position_changed", "ticket": change.row.ticket,
                    "remediation": "Try again in a moment.", "retryable": True,
                }
        except EndCall as end:
            return end.answer
        if not change.adds_risk:
            mark_as_protective()
        reply, last_error = send_order_once(mt5, _request(mt5, change))
        return _outcome(mt5, change, reply, last_error)


def _had_to_wait(turn: ExitStack) -> bool:
    """Let no other request of this process use the same room below the limits until ``turn`` ends, as in trade_place."""
    is_free = _TRADE_DECISION_LOCK.acquire(blocking=False)
    if not is_free:
        _TRADE_DECISION_LOCK.acquire()
    turn.callback(_TRADE_DECISION_LOCK.release)
    return not is_free


def _check(mt5: Any, change: _Change, dry_run: bool) -> Optional[Dict[str, Any]]:
    """The answer if the change does not go out: the preview, what speaks against it, or that there is nothing to do."""
    plan, row = change.plan, change.row
    if not plan.problems and not change.wanted:
        return {
            "success": True, "no_change": True, "no_action": True, "ticket": row.ticket,
            "message": f"Nothing was sent: {change.name} is like that already.",
        }
    if dry_run and (problem := common.terminal_problem(mt5)):
        plan.refuse(problem["error_code"], problem["error"], problem["remediation"])
    _check_guardrails(mt5, change)
    # The price can move while the limits are checked, so this comes last.
    tick = mt5.symbol_info_tick(row.symbol)
    if reached := _reached(change, tick, change.before.keys() - set(change.wanted)):
        plan.refuse(*reached)
    else:
        prepare.check_change(plan, {"price": change.before["price"]} if change.kind == "orders" else change.before, tick)
    if not plan.problems and _stop_change(change, change.after) in ("added", "widened"):
        prepare.judge_loss(plan, _loss_at_stop(mt5, change, change.after), account_number(_account(mt5), "equity"))
    if plan.problems:
        return {**prepare.refusal(plan.problems), "ticket": row.ticket, "symbol": plan.symbol}
    if dry_run:
        text = "Nothing was sent. Repeat the call with --dry-run false to send it."
        return {"success": True, "blockers": [], "message": text, **_describe(mt5, change, change.after)}
    return None


def _is_as_read(mt5: Any, change: _Change) -> bool:
    """Look again right before the send: a request also sets what it does not change, so it could undo what others did.

    A stop limit order that was triggered meanwhile ends the call, because its price is its limit then.
    """
    row = find_open(mt5, change.kind, change.row.ticket, purpose=f"change {change.name}")
    if row is None:
        return False
    if change.kind == "orders" and row.type != change.row.type:
        raise EndCall({
            "success": False, "error": f"{_as_limit_order(row)} Nothing was sent.", "error_code": "order_changed",
            "ticket": row.ticket, "symbol": row.symbol, "remediation": _NOW_A_LIMIT,
        })
    if change.kind == "orders" and _remaining_volume(row) != change.volume:
        return False
    now = _values(change.kind, row)
    if row.type != change.row.type or not all(change.same(now, change.before, name) for name in now):
        return False
    change.row = row  # It has the present price.
    return True


def _as_limit_order(row: Any) -> str:
    kind = validation.order_type_name(row.type)
    return f"Order {row.ticket} is a {kind} at {row.price_open} now, because its trigger was reached."


def _reached(
    change: _Change, tick: Any, names: Collection[str], *, refused: bool = False,
) -> Optional[tuple[str, str, str]]:
    """Code, text and remedy if the market has reached one of the prices that the ticket has now.

    The broker is acting on it then, and takes no change. ``names`` are the prices to look at.
    """
    plan, sign = change.plan, 1 if change.side == "BUY" else -1
    quote = positive_quote_value(dict(zip(("bid", "ask"), validation._tick_bid_ask(tick)))[plan.quote_side])
    tolerance = prepare._tolerance(plan)
    for name in ("price",) if change.kind == "orders" else ("stop_loss", "take_profit"):
        value = change.before[name]
        if quote is None or value is None or name not in names:
            continue
        rises_to_it = name == "take_profit" or name == "price" and "STOP" in plan.order_type  # for a BUY
        beyond = sign * (quote - value) * (1 if rises_to_it else -1)
        # An entry exactly at the market can wait for another quote. If the broker has refused the change, it does not.
        if beyond < -tolerance or name == "price" and not refused and beyond <= tolerance:
            continue
        text = f"The market has reached the {name.replace('_', ' ')} {value} of {change.name}, so"
        if change.kind == "positions":
            return "position_being_closed", f"{text} the broker is closing it now.", "Look at trade_get_open in a moment."
        if limit := change.before["stop_limit_price"]:
            return "order_being_triggered", f"{text} it is becoming a {change.side}_LIMIT order at {limit} now.", (
                "Look at trade_get_pending in a moment."
            )
        return "order_being_filled", f"{text} the broker is filling it now.", (
            "Look at trade_get_open in a moment. trade_modify changes the stop and target of the position, too."
        )
    return None


# --- the change


def _values(kind: str, row: Any) -> Dict[str, Any]:
    """What can be changed, as the terminal shows it. None stands for a level that is not set."""
    levels = {"stop_loss": positive_quote_value(row.sl), "take_profit": positive_quote_value(row.tp)}
    if kind == "positions":
        return levels
    type_time = validation._safe_int_attr(row, "type_time", 0)
    # A change that meets the trigger can leave the second price behind in what is a plain limit order then.
    has_limit = validation.order_type_name(row.type) in validation._STOP_LIMIT_ORDER_TYPES
    return {
        "price": positive_quote_value(row.price_open),
        "stop_limit_price": positive_quote_value(getattr(row, "price_stoplimit", None)) if has_limit else None, **levels,
        "expiration": (type_time, time.real_end(type_time, validation._safe_int_attr(row, "time_expiration", 0))),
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
            type_time = end.get("type_time", 0)
            after["expiration"] = (type_time, time.real_end(type_time, end.get("expiration", 0)))
        if stop_limit_price is not None and not is_stop_limit:
            triggered = plan.order_type in ("BUY_LIMIT", "SELL_LIMIT")
            plan.refuse("stop_limit_price_not_allowed", (
                f"stop_limit_price is only for stop limit orders, and order {row.ticket} is a {plan.order_type}."
                + (f" If you placed it as {side}_STOP_LIMIT, its trigger was reached, and price is its limit now." if triggered else "")
            ))
        if is_stop_limit and stop_limit_price is None and before["stop_limit_price"] is None:
            plan.refuse("invalid_stop_limit_price", f"Pending order {row.ticket} has no valid limit price to keep.")
        if price is None and before["price"] is None:
            plan.refuse("invalid_pending_price", f"Pending order {row.ticket} has no valid price to keep.")
    plan.levels = {
        name: after[level] for name, level in (("sl", "stop_loss"), ("tp", "take_profit")) if after[level] is not None
    }
    if row.ticket != number:
        plan.warn("ticket_changed", f"Position {number} now has the ticket {row.ticket}.")
    change = _Change(kind, row, side, volume, plan, before, after)
    plan.changes = change.wanted
    return change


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
    type_time, ends = after["expiration"]
    if ends and type_time != validation._safe_int_attr(mt5, "ORDER_TIME_DAY", 1):
        # Of an end with a date, the broker keeps only the day in which this second lies.
        request["expiration"] = ends - 1 if type_time in time.ENDS_WITH_DAY else ends
    return request


# --- the answer


def _describe(mt5: Any, change: _Change, after: Dict[str, Any]) -> Dict[str, Any]:
    """The position or order before and after the change, and what that means for the loss at its stop."""
    row, before = change.row, change.before
    out: Dict[str, Any] = {"ticket": row.ticket, "symbol": row.symbol}
    out["side" if change.kind == "positions" else "order_type"] = change.plan.order_type
    out["volume"] = change.volume
    for name in after:
        old, new = (_in_words(name, values[name]) for values in (before, after))
        if name not in change.wanted or change.same(before, after, name):
            out.update({name: new} if new is not None or name == "stop_loss" else {})
        else:
            out.update({f"previous_{name}": old, f"new_{name}": new})
            if name == "expiration" and after[name][1]:
                out["expiration_broker_time"] = time.expiration_preview(after[name][1])["expiration_broker_time"]
    stop_change, warnings = _stop_change(change, after), list(change.plan.warnings)
    if after["stop_loss"] is None:
        warnings.append({"code": "stop_removed" if stop_change else "no_stop_loss", "message": (
            f"After this change, nothing limits the loss of {change.name}: it has no stop loss."
        )})
    if stop_change:
        out["stop_change"] = stop_change
    risks, results = ([value_of(mt5, change, values) for values in (before, after)] for value_of in (_loss_at_stop, _result_at_stop))
    equity, whens = account_number(_account(mt5), "equity") or 0.0, ("before", "after") if stop_change else ("after",)
    out["risk_to_stop"] = {
        f"{when}{unit}": round(risk * factor, 2)
        for when, risk in zip(("before", "after"), risks) if risk is not None and when in whens
        for unit, factor in (("", 1.0), ("_pct_of_equity", 100.0 / equity if equity > 0 else None)) if factor
    }
    out["result_at_stop"] = {
        when: round(result, 2) for when, result in zip(("before", "after"), results) if result is not None and when in whens
    }
    out = {name: value for name, value in out.items() if value != {}}
    if stop_change == "widened":
        text = "The stop loss is further away than before."
        if None not in risks:
            start = "present price" if change.kind == "positions" else "entry"
            share = f" ({risks[1] / equity:.1%} of the equity)" if equity > 0 else ""
            text += f" From the {start} to the stop, {risks[1]:,.2f} can be lost{share} instead of {risks[0]:,.2f}."
        warnings.append({"code": "stop_widened", "message": text})
    return {**out, "warnings": warnings} if warnings else out


def _in_words(name: str, value: Any) -> Any:
    """A price as it is, and the end of an order as a time or GTC."""
    if name != "expiration":
        return value
    return format_epoch_utc(value[1]) if value[1] else "GTC"


def _stop_change(change: _Change, after: Dict[str, Any]) -> Optional[str]:
    """Whether the stop limits the loss more or less than before. None if it does so as before, or never did."""
    old, new = change.before["stop_loss"], after["stop_loss"]
    if old is None or new is None:
        return None if old == new else "added" if old is None else "removed"
    sign = 1 if change.side == "BUY" else -1
    entries = [change.entry(values) or 0.0 for values in (change.before, after)]
    further = round(sign * ((entries[1] - new) - (entries[0] - old)), 10)
    point = validation._safe_float_attr(change.plan.info, "point")
    if abs(further) <= validation._protection_level_tolerance(point=point):
        return None
    return "widened" if further > 0 else "tightened"


def _loss_at_stop(mt5: Any, change: _Change, values: Dict[str, Any]) -> Optional[float]:
    if values["stop_loss"] is None:
        return None
    return _estimate_order_risk_currency(
        symbol_info=change.plan.info, volume=change.volume, entry_price=change.entry(values),
        stop_loss=values["stop_loss"], side=change.side, wrong_side_policy="secured", gateway=mt5,
        opened=change.row.price_open if change.kind == "positions" else None,
    )[0]


def _result_at_stop(mt5: Any, change: _Change, values: Dict[str, Any]) -> Optional[float]:
    """What a position brings at its stop, from its opening price on, without swap and commission."""
    if change.kind != "positions" or values["stop_loss"] is None:
        return None
    with suppress(Exception):  # The change may be out. A figure that MT5 cannot give must not hide what became of it.
        return broker_pnl(
            mt5, change.row.symbol, change.plan.info, side=change.side, volume=change.volume, opened=change.row.price_open,
            closed=values["stop_loss"],
        )
    return None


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
    text, ticket, plan = getattr(reply, "comment", None), change.row.ticket, change.plan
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
    tail = {"order_sent": True, "ticket": ticket, "symbol": plan.symbol, **said}
    reached = _reached_now(mt5, change) if refused else None
    readable, row = _look(
        mt5, change, until_new=not refused, once=refused and code not in _GONE_OR_BUSY and not (code in _WRONG_PRICE and reached),
    )
    if readable and row is None:  # trade_modify says what has become of it.
        scope = "positions" if change.kind == "positions" else "pending_orders"
        return {**validation.ticket_not_found_error(ticket, checked_scopes=[scope]), **tail}
    if row is not None and change.kind == "positions":
        change.volume = validation._safe_float_attr(row, "volume")  # Others can have closed a part.
    if row is not None and change.kind == "orders" and row.type != change.row.type:
        limit = change.after["stop_limit_price"]
        problem: Dict[str, Any] = {"success": False, "error": _as_limit_order(row), "error_code": "order_changed"}
        if refused:
            return {**problem, "remediation": _NOW_A_LIMIT, **tail}
        if not change.same(_values(change.kind, row), {"price": limit}, "price"):
            problem["error"] += f" The change came at that moment, so its limit stands at the old trigger instead of {limit}."
            problem["remediation"] = f"Put it back with trade_modify --ticket {ticket} --price {limit} --dry-run false."
            return {**problem, **tail}
        plan.warn("order_triggered", _as_limit_order(row))
        plan.order_type = validation.order_type_name(row.type)
        for values in (change.before, change.after):
            values.update(price=values["stop_limit_price"], stop_limit_price=None)
    if refused:
        reached = reached or _reached_now(mt5, change)
        if reached and code in _GONE_OR_BUSY | _WRONG_PRICE:
            return {
                "success": False, "error_code": reached[0], "error": reached[1], "remediation": reached[2],
                "order_accepted": False, **tail,
            }
        return prepare.name_the_quote(
            mt5, plan, {**explain_refusal(code, text, f"change {change.name}"), **tail}, change.wanted,
        )

    head = {"success": True, "order_sent": True}
    shown, wanted = None if row is None else _values(change.kind, row), change.wanted
    others = {
        name: (_in_words(name, shown[name]), _in_words(name, change.after[name])) for name in shown or ()
        if name not in wanted and not change.same(shown, change.before, name)
    }
    if others:
        plan.warn("changed_by_others", f"Another program has changed {change.name} meanwhile: " + ", ".join(
            f"{name} is {now or 'gone'}{f', not {before}' if before else ''}" for name, (now, before) in others.items()
        ) + ".")
    if shown is not None and all(change.same(shown, change.after, name) for name in wanted):
        out = {**head, **_describe(mt5, change, shown), "verification_status": "verified", **said}
        return {**out, "no_change": True} if unchanged else out
    moved = shown is not None and any(not change.same(shown, change.before, name) for name in wanted)
    if unclear or unchanged and not moved:
        seen = "cannot be read now" if shown is None else "does not show the change"
        problem = {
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
        return {"success": False, **problem, **tail}
    if others and not moved:
        # Requests set all values of a ticket. The other program had read it before this change, and has undone it.
        now = {name: _in_words(name, value) for name, value in shown.items()}
        lost = ", ".join(f"{name} is {now[name]}, not {_in_words(name, change.after[name])}" for name in wanted)
        return {
            "success": False, "error_code": "change_overwritten",
            "error": f"Another program changed {change.name} at the same moment, and this change is lost: {lost}.",
            "remediation": "Send it again if you still want it.", **tail,
            **{name: value for name, value in now.items() if value is not None},
        }
    if moved:
        out = {**head, **_describe(mt5, change, shown), "verification_status": "verified", "broker_adjusted": True, **said}
        out.update({
            f"requested_{name}": _in_words(name, change.after[name])
            for name in wanted if not change.same(shown, change.after, name)
        })
        note = "broker_adjusted", (
            "The broker has set other values than the ones that were asked for, or another program has changed them since."
        )
    else:
        out = {**head, **_describe(mt5, change, change.after), "verification_status": "pending", **said}
        note = "change_not_visible_yet", (
            "The broker has accepted the change, but the terminal does not show it yet. Look at it again in a moment."
        )
    out["warnings"] = [*out.get("warnings", ()), {"code": note[0], "message": note[1]}]
    return out


def _reached_now(mt5: Any, change: _Change) -> Optional[tuple[str, str, str]]:
    with suppress(Exception):  # The request is out. Nothing may keep its answer from the user now.
        return _reached(change, mt5.symbol_info_tick(change.plan.symbol), change.before, refused=True)
    return None


def _look(mt5: Any, change: _Change, *, until_new: bool, once: bool) -> tuple[bool, Any]:
    """Whether the terminal could be read, and the ticket as it shows it, or None if that is gone.

    Unless it shall look only ``once``, it looks for up to a second until the ticket is gone or has another type, or
    ``until_new`` values show up that were asked for.
    """
    row = None
    for wait in _LOOKS[:1] if once else _LOOKS:
        if wait:
            _stdlib_time.sleep(wait)
        try:
            row = find_open(mt5, change.kind, change.row.ticket, purpose=f"tell what {change.name} looks like now")
        except BookUnavailable:
            return False, None
        if row is None or row.type != change.row.type:
            break
        shown = _values(change.kind, row)
        if until_new and all(change.same(shown, change.after, name) for name in change.wanted):
            break
    return True, row


# --- guardrails


def _check_guardrails(mt5: Any, change: _Change) -> None:
    trade_guardrails_config.renew()
    limits = _guardrail_snapshot(trade_guardrails_config)
    if change.plan.problems or not limits.is_enabled():
        return
    block = _broken_limit(mt5, change, limits)
    if block is None and limits.guardrails_ignore_on_demo:
        would_be = _broken_limit(mt5, change, limits.model_copy(update={"guardrails_ignore_on_demo": False}))
        if would_be is not None:
            prepare.warn_of_real_accounts(change.plan, "change", would_be.get("violations") or [would_be["error"]])
    if block is None:
        return
    details = {name: value for name, value in block.items() if name not in ("success", "error", "error_code")}
    rule = f" ({block['guardrail_rule']})" if block.get("guardrail_rule") else ""
    text = f"Change blocked by guardrails{rule}: {' '.join(block['violations'])}" if block.get("violations") else block["error"]
    way_out = f"You can still cancel it with trade_close --ticket {change.row.ticket} --target pending."
    change.plan.refuse(
        block.get("error_code") or "trade_guardrail_blocked", text, way_out if change.kind == "orders" else None, **details,
    )


def _broken_limit(mt5: Any, change: _Change, limits: TradeLimits) -> Optional[Dict[str, Any]]:
    stops = {"current_stop_loss": change.before["stop_loss"], "candidate_stop_loss": change.after["stop_loss"]}
    if change.kind == "orders":
        return _evaluate_order_modify_guardrails(mt5, change, limits, **stops)
    return _evaluate_position_modify_guardrails(
        mt5, limits, position=change.row, side=change.side, symbol_info=change.plan.info, **stops,
    )


def _rows_except(rows: Optional[List[Any]], ticket: int) -> List[Any]:
    """The other positions or orders, for limits that count this one with its new values."""
    return [
        row for row in rows or ()
        if ticket not in (getattr(row, "ticket", None), getattr(row, "identifier", None))
    ]


def _evaluate_position_modify_guardrails(
    mt5: Any,
    limits: TradeLimits,
    *,
    position: Any,
    side: str,
    symbol_info: Any,
    current_stop_loss: Optional[float],
    candidate_stop_loss: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Refuse to widen or remove a stop if that breaks a limit. A new target or a first stop raises no risk."""
    position_volume = validation._safe_float_attr(position, "volume")
    entry_price = validation._safe_float_attr(position, "price_current")
    if entry_price is None or not math.isfinite(float(entry_price)) or entry_price <= 0.0:
        entry_price = validation._safe_float_attr(position, "price_open")
    if position_volume is None:
        return None
    if candidate_stop_loss is None:
        risk_increased = current_stop_loss is not None
    elif current_stop_loss is None:
        risk_increased = False
    else:
        risk_increased = (candidate_stop_loss < current_stop_loss) == (side == "BUY") and (
            candidate_stop_loss != current_stop_loss
        )
    if not risk_increased:
        return None
    account_info = _account(mt5)
    positions, pending_orders, snapshot_error = load_guardrail_book_snapshots(mt5, limits, account_info=account_info)
    if snapshot_error is not None:
        return snapshot_error
    return evaluate_trade_guardrails(
        limits,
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
        change=True,
        gateway=mt5,
    )


def _evaluate_order_modify_guardrails(
    mt5: Any, change: _Change, limits: TradeLimits, *, current_stop_loss: Optional[float],
    candidate_stop_loss: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Hold a pending order to the limits if a change raises its risk, or moves it to another price, limit or end.

    A moved order can be filled with the next quote, so it counts like a new one. Only the limits on lots and risk do not
    stop a change that lowers the risk. Without a stop before and after, every change minds the kill switch and the rules
    for symbols. A closer stop, or the first one, always works.
    """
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
    if not (risk_increased or change.moves or current_stop_loss is candidate_stop_loss is None):
        return None
    account_info = _account(mt5)
    checked: Dict[str, Any] = {
        "enforce_safety_policy": False, "enforce_account_risk": False, "enforce_wallet_risk": False,
    }
    if risk_increased or change.moves:
        positions, pending_orders, snapshot_error = load_guardrail_book_snapshots(mt5, limits, account_info=account_info)
        if snapshot_error is not None:
            return snapshot_error
        held_side, held = _resolve_existing_symbol_net(symbol=change.plan.symbol, existing_positions=positions)
        change.plan.netting = _account_uses_netting(account_info)
        opposite = 0.0 if held_side in (None, change.side) else held
        need = prepare.margin_need(mt5, change.plan, entry, opposite, worst=True)
        checked = {
            "existing_positions": positions, "existing_pending_orders": _rows_except(pending_orders, change.row.ticket),
            "margin_level_after": prepare.level_after(account_info, *need), "pending": True, "gateway": mt5,
        }
        if not risk_increased and _stop_change(change, change.after) == "tightened":
            checked["enforce_wallet_risk"], limits = False, limits.model_copy(update={"max_total_exposure_lots": None})
    return evaluate_trade_guardrails(
        limits,
        symbol=change.plan.symbol,
        volume=change.volume,
        stop_loss=candidate_stop_loss,
        deviation=None,
        side=change.side,
        entry_price=entry,
        account_info=account_info,
        symbol_info=info,
        symbol_info_resolver=mt5.symbol_info,
        change=True,
        **checked,
    )
