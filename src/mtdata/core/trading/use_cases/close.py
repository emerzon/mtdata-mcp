"""Trade close and cancel use cases: checks of the request, and the answer, once for all kinds of clients."""

from __future__ import annotations

import math
from contextlib import suppress
from typing import Any, Dict, List, Optional

from mtdata.bootstrap.settings import trade_guardrails_config
from mtdata.core.trading import closing, comments, validation
from mtdata.core.trading.book import EndCall, HistoryLookup, in_words, unknown_side
from mtdata.core.trading.closing import Run, Scope, Target
from mtdata.core.trading.common import terminal_problem
from mtdata.core.trading.gateway import (
    account_changed_error,
    create_trading_gateway,
    trading_connection_error,
)
from mtdata.core.trading.idempotency import TradeIdempotencyStoreProtocol
from mtdata.core.trading.prepare import OrderPlan, _allowed_slippage, refusal
from mtdata.core.trading.requests import TradeCloseRequest
from mtdata.core.trading.use_cases.common import (
    _add_warning,
    mark_preview_or_live,
    open_result,
)
from mtdata.core.trading.use_cases.keys import WHERE_TO_LOOK, run_once_per_key
from mtdata.shared.request_context import mark_as_protective
from mtdata.utils.mt5 import broker_now_epoch
from mtdata.utils.quote import positive_quote_value

_CONFIRM = "--confirm-close-all true"
_NET_PNL_NOTE = "net_pnl leaves out the commission for opening the position. trade_journal_analyze includes it."
# What each kind of target is called: in words, when it is done, and in the answers.
_WORDS = {"positions": ("position", "closed"), "orders": ("pending order", "cancelled")}
_MATCHED = {
    "positions": ("matched_count", "matched_positions"), "orders": ("matched_pending_count", "matched_pending_orders"),
}
_LEGS = {"positions": "closed_positions", "orders": "cancelled_pending_orders"}
_LEFT = {"positions": "positions_left", "orders": "pending_orders_left"}


def run_trade_close(
    request: TradeCloseRequest,
    *,
    lookup_ticket_history: Optional[HistoryLookup] = None,
    idempotency_store: Optional[TradeIdempotencyStoreProtocol] = None,
    gateway: Any = None,
    correlation_id: Optional[str] = None,
) -> Dict[str, Any]:
    return run_once_per_key(
        request, lambda: _run(request, gateway, lookup_ticket_history),
        operation="trade_close", store=idempotency_store, gateway=gateway, correlation_id=correlation_id,
    )


def _run(request: TradeCloseRequest, gateway: Any, history: Optional[HistoryLookup]) -> Dict[str, Any]:
    mark_as_protective()
    answer = _contradiction(request)
    if answer is None:
        mt5 = create_trading_gateway(gateway)
        answer = trading_connection_error(mt5)
    if answer is None and request.ticket is None and not request.dry_run:  # A ticket belongs to one account only.
        answer = account_changed_error()
    if answer is None:
        scope = Scope(request.symbol, request.magic, request.side, request.pnl_filter)
        try:
            answer = (_preview if request.dry_run else _live)(mt5, request, scope, history)
        except EndCall as end:
            answer = end.answer
            if request.volume is not None and answer.get("result") == "already_closed":  # Not what was asked for.
                answer.update(success=False, error=answer.pop("message"), error_code="position_closed")
    return mark_preview_or_live(answer, dry_run=request.dry_run)


def _contradiction(request: TradeCloseRequest) -> Optional[Dict[str, Any]]:
    """What is wrong with the request, whatever is open. This needs no terminal."""
    target, scoped = request.target, request.symbol is not None or request.magic is not None
    useless = [name for name, given in (
        ("side", request.side), ("deviation", request.deviation), ("close_priority", request.close_priority),
        ("volume", request.volume), ("pnl_filter", request.profit_only or request.loss_only or None),
    ) if given is not None and target == "pending"]
    problem = code = remedy = None
    if useless:
        problem = f"These are only for positions, not for pending orders: {', '.join(useless)}."
    elif target == "all_exposure" and (request.volume is not None or request.profit_only or request.loss_only):
        problem = "volume and pnl_filter are valid only with target=positions."
    elif request.volume is not None and request.ticket is None:
        problem = "volume is only for closing a part of one position, so it needs its ticket."
    elif request.volume is not None and (request.profit_only or request.loss_only):
        problem = "volume cannot be combined with pnl_filter. Use ticket and volume alone for a partial close."
    elif request.ticket is not None and (target == "all_exposure" or request.close_all):
        problem = "ticket names one position or pending order, so it does not go with close_all or target=all_exposure."
    elif target == "all_exposure" and request.side is not None and not (scoped or request.close_all):
        code = "close_scope_required"
        problem = "side filters positions only, and does not say which pending orders to cancel."
        remedy = "Also specify --symbol or --magic, or pass --close-all true."
    elif request.ticket is None and not (scoped or request.side is not None or request.close_all):
        code = "close_scope_required"
        problem = (
            "Say what to close: pass --close-all true for an account-wide operation, or specify --ticket, --symbol, "
            "--side, or --magic."
        )
    elif request.ticket is None and not request.dry_run and not request.confirm_close_all:
        code = "confirmation_required"
        problem = "A live request that can act on several positions or orders needs your confirmation. Nothing was sent."
        remedy = f"Look at the preview with --dry-run true, and pass {_CONFIRM} if you want all that it lists."
    if problem is None:
        return None
    answer = {"success": False, "error": problem, "error_code": code or "invalid_close_target_options"}
    if code == "confirmation_required":
        answer["required_confirmation"] = _CONFIRM
    return {**answer, "remediation": remedy} if remedy else answer


# --- the preview


def _preview(
    mt5: Any, request: TradeCloseRequest, scope: Scope, history: Optional[HistoryLookup],
) -> Dict[str, Any]:
    """What would be closed and cancelled, and everything that speaks against it."""
    full = request.detail == "full"
    kinds = {"positions": ["positions"], "pending": ["orders"], "all_exposure": ["orders", "positions"]}[request.target]
    found = {kind: closing.select(
        mt5, kind, scope, ticket=request.ticket, priority=request.close_priority, history=history,
    ) for kind in kinds}
    problems: List[Dict[str, Any]] = []
    answer: Dict[str, Any] = {"target": request.target}
    notes: Dict[str, Any] = {}
    if any(found.values()) and (problem := terminal_problem(mt5)):
        problems.append(problem)
    for kind, rows in found.items():
        totals: Dict[str, Any] = {}
        if kind == "orders":
            shown = [_order_row(row) for row in rows]
        else:
            quotes = _check_quotes(mt5, rows, problems, notes)
            shown = [_position_row(mt5, row, request, quotes, problems, notes) for row in rows]
            totals = {
                "close_volume": round(math.fsum(row.pop("lots") for row in shown), 8),
                "close_net_profit": _sum(row.pop("lots_net_profit") for row in shown),
            }
        count, name = _MATCHED[kind]
        one = request.ticket is not None
        answer.update({**shown[0], **totals} if one else {count: len(rows), **totals, name: shown})
    everything = [row for rows in found.values() for row in rows]
    if request.ticket is None and everything and not request.confirm_close_all:
        answer["required_confirmation"] = _CONFIRM
    _warn_of_waiting_orders(notes, mt5, request, scope)
    _warn_of_others(notes, request, everything)
    _note_comment(notes, request, found.get("positions", []), full)
    if everything:
        confirm = f" and {_CONFIRM}" if "required_confirmation" in answer else ""
        said = {
            "blockers": [], "message": f"Nothing was sent. Repeat the call with --dry-run false{confirm} to send it.",
        }
    else:
        said = {"blockers": [], "message": _nothing_matches(kinds), "no_action": True}
    return {"success": not problems, **(refusal(problems) if problems else said), **answer, **notes}


def _check_quotes(
    mt5: Any, rows: List[Any], problems: List[Dict[str, Any]], notes: Dict[str, Any],
) -> Dict[tuple[str, Optional[str]], closing.Quote]:
    """One look at the price of each symbol, by the rule of the live close."""
    quotes = {}
    for symbol, side in dict.fromkeys((row.symbol, validation._resolve_position_side(row, mt5)) for row in rows):
        quote = closing.quote_to_close(mt5, symbol, side, mt5.symbol_info(symbol))
        problem = closing.closed_market_problem(symbol) or quote.problem
        if problem and problem not in problems:
            problems.append(problem)
        if quote.warning and not problem:
            _add_warning(notes, "quote_stale", quote.warning)
        quotes[symbol, side] = quote
    return quotes


def _position_row(
    mt5: Any, row: Any, request: TradeCloseRequest, quotes: Dict[Any, closing.Quote], problems: List[Dict[str, Any]],
    notes: Dict[str, Any],
) -> Dict[str, Any]:
    side, info = validation._resolve_position_side(row, mt5), mt5.symbol_info(row.symbol)
    lots, problem = closing.lots_to_close(row, request.volume, info)
    problem = unknown_side("positions", row.ticket) if side is None else problem
    if problem:
        problems.append(problem)
    result, held = open_result(row), validation._safe_float_attr(row, "volume")
    out = {
        "ticket": row.ticket, "symbol": row.symbol, "side": side, "volume": held,
        "entry_price": row.price_open, "price_current": row.price_current,
        "sl": positive_quote_value(row.sl), "tp": positive_quote_value(row.tp),
        "profit": row.profit, "swap": row.swap, "net_profit": None if result is None else round(result, 2),
        "magic": row.magic, "comment": row.comment,
        "lots": lots, "lots_net_profit": None if result is None or not held else result * lots / held,
    }
    if request.volume is not None:
        out["position_volume_left"] = left = round(held - lots, 8)
        comment = closing.comment_to_send(request.comment, row, lots)
        if 0 < lots < held and comment != row.comment:
            _add_warning(
                notes, "position_comment_changed", closing.new_comment_warning(row.ticket, row.comment, comment),
            )
        if not problem and (text := closing.small_rest_warning(row.ticket, left, info)):
            _add_warning(notes, "rest_below_smallest_volume", text)
    needed = closing.parts(lots, info)
    if needed > 1:
        out["orders_needed"] = needed
        _add_warning(notes, "closed_in_parts", (
            f"Position {row.ticket} is larger than the largest order that the broker takes, {info.volume_max:g} lots. "
            f"It takes {needed} orders to close it."
        ))
    plan = OrderPlan(row.symbol, "SELL" if side == "BUY" else "BUY", lots, info=info)
    allowed = _allowed_slippage(plan, request.deviation, quotes[row.symbol, side].both)
    if request.detail == "full":
        out.update(deviation=allowed, deviation_enforced=plan.shown["deviation_enforced"])
    for warning in plan.warnings:
        _add_warning(notes, warning["code"], warning["message"])
    return out


def _order_row(row: Any) -> Dict[str, Any]:
    kind = validation.order_type_name(row.type)
    has_limit = kind in validation._STOP_LIMIT_ORDER_TYPES  # Others can have such a price left from before their trigger.
    return {
        "ticket": row.ticket, "symbol": row.symbol, "order_type": kind,
        "volume": row.volume_current, "trigger_price": row.price_open,
        "stop_limit_price": positive_quote_value(getattr(row, "price_stoplimit", None)) if has_limit else None,
        "sl": positive_quote_value(row.sl), "tp": positive_quote_value(row.tp),
        "magic": row.magic, "comment": row.comment,
    }


def _nothing_matches(kinds: List[str]) -> str:
    names = {"positions": "open position", "orders": "pending order"}
    return f"No {' or '.join(names[kind] for kind in reversed(kinds))} matches."


def _warn_of_others(notes: Dict[str, Any], request: TradeCloseRequest, rows: List[Any]) -> None:
    """Point out what other programs or a person may have opened, because closing it would come as a surprise to them."""
    groups: Dict[Any, List[Any]] = {}
    for row in rows:
        groups.setdefault(validation._safe_int_magic(getattr(row, "magic", None)), []).append(row)
    own = trade_guardrails_config.order_magic
    others = len(rows) - len(groups.get(own, ()))
    if request.ticket is not None or request.magic is not None or not others:
        return

    def lots(row: Any) -> float:
        return validation._safe_float_attr(row, "volume_current" if hasattr(row, "volume_current") else "volume")

    notes["by_magic"] = [{
        "magic": magic, "count": len(group), "volume": round(math.fsum(map(lots, group)), 8),
        "net_profit": _sum(open_result(row) for row in group if not hasattr(row, "volume_current")),
        "comment": next((row.comment for row in group if row.comment), None),
    } for magic, group in groups.items()]
    _add_warning(notes, "other_magic_numbers", (
        f"{others} of {len(rows)} do not have mtdata's own magic number {own}, so other programs or a person may have "
        "opened them. Give --magic to act only on those with one number."
    ))


def _warn_of_new_positions(notes: Dict[str, Any], mt5: Any, scope: Scope, targets: List[Target]) -> None:
    """Name what was opened while the others were closed. It stays open, because nobody has confirmed to close it."""
    if scope.pnl != "all":  # What turns into a profit or loss meanwhile is not new.
        return
    known = {target.row.ticket for target in targets}
    with suppress(EndCall):
        new = [row for row in closing.select(mt5, "positions", scope) if row.ticket not in known]
        if new:
            _add_warning(notes, "opened_meanwhile", (
                f"Opened during this close, and still open: {', '.join(in_words(mt5, 'positions', row) for row in new)}."
            ))


def _warn_of_waiting_orders(notes: Dict[str, Any], mt5: Any, request: TradeCloseRequest, scope: Scope) -> None:
    """Orders that go on waiting can open positions again, which may surprise whoever has just closed all of them."""
    if request.target != "positions" or request.ticket is not None or scope.pnl != "all":
        return
    with suppress(EndCall):
        if count := len(closing.select(mt5, "orders", scope)):
            _add_warning(notes, "orders_still_waiting", (
                f"Matching pending orders that go on waiting: {count}. They can open positions again. --target all_exposure "
                "cancels them, too."
            ))


def _note_comment(notes: Dict[str, Any], request: TradeCloseRequest, positions: List[Any], full: bool) -> None:
    """Say how the comment of the closing deals reads if it is not the one that was asked for."""
    if request.target == "pending" and str(request.comment or "").strip():
        _add_warning(notes, "comment_has_no_effect", "MetaTrader stores no comment when an order is cancelled.")
    if not positions:
        return
    applied = closing.comment_to_send(request.comment, positions[0], request.volume or math.inf)
    if change := comments.comment_change(request.comment, applied):
        _add_warning(notes, "comment_changed", change)
    if full:
        notes["applied_comment"] = applied


def _sum(values: Any) -> Optional[float]:
    numbers = list(values)
    return None if not numbers or None in numbers else round(math.fsum(numbers), 2)


# --- the live run


def _live(mt5: Any, request: TradeCloseRequest, scope: Scope, history: Optional[HistoryLookup]) -> Dict[str, Any]:
    full, notes = request.detail == "full", {}
    if request.target == "all_exposure":
        return _flatten(mt5, request, scope, history, full)
    run = Run(may_stop=True)
    kind = "orders" if request.target == "pending" else "positions"
    rows = closing.select(mt5, kind, scope, ticket=request.ticket, priority=request.close_priority, history=history)
    if not rows:
        _warn_of_waiting_orders(notes, mt5, request, scope)
        return {"success": True, "no_action": True, "message": _nothing_matches([kind]), **notes}
    targets = _act(mt5, kind, rows, request, scope, run, history)
    if kind == "positions" and request.ticket is None:
        _warn_of_new_positions(notes, mt5, scope, targets)
    _warn_of_waiting_orders(notes, mt5, request, scope)
    _warn_of_others(notes, request, rows)
    _note_comment(notes, request, rows if kind == "positions" else [], full)
    if request.ticket is not None:
        answer = _one(mt5, targets[0], kind, full)
    else:
        answer = _several(mt5, targets, kind, full)
    for target in targets:
        for warning in target.warnings:
            _add_warning(notes, warning["code"], warning["message"])
    return {**answer, **notes}


def _act(
    mt5: Any, kind: str, rows: List[Any], request: TradeCloseRequest, scope: Scope, run: Run,
    history: Optional[HistoryLookup],
) -> List[Target]:
    targets = closing.cancel_orders(mt5, rows, run) if kind == "orders" else closing.close_positions(
        mt5, rows, scope, run, volume=request.volume, deviation=request.deviation, comment=request.comment,
    )
    for target in targets:
        if history and target.result in ("already_closed", "already_gone"):
            with suppress(Exception):  # The requests are out. Nothing may keep the answer from the user now.
                past = history(target.row.ticket, kind)
                if past and past.state in ("closed", "gone"):  # It can be behind the lists.
                    target.end = past
    return targets


def close_fill(
    *, ticket: int, volume: float, symbol: str, side: str, magic: Optional[int], comment: str,
    deviation: Optional[int] = None, gateway: Any = None,
) -> Dict[str, Any]:
    """Close a position that the broker has opened without the levels of its order. trade_place uses this."""
    mt5, scope = create_trading_gateway(gateway), Scope(symbol, magic, side)
    try:
        rows = closing.select(mt5, "positions", scope, ticket=ticket)
    except EndCall as end:
        return end.answer
    part = volume if volume < validation._safe_float_attr(rows[0], "volume") - 1e-9 else None
    # Without a part, all goes that is there, also if somebody else makes the position smaller right now.
    targets = closing.close_positions(mt5, rows, scope, Run(), volume=part, deviation=deviation, comment=comment)
    return _one(mt5, targets[0], "positions", full=False)


def _one(mt5: Any, target: Target, kind: str, full: bool) -> Dict[str, Any]:
    """The answer for a single ticket."""
    row = _result(mt5, target, kind, full)
    answer = {"success": target.done, "order_sent": target.sent_at is not None, **row}
    if target.result in ("already_closed", "already_gone"):
        text = target.end.text if target.end else f"The {_WORDS[kind][0]} {target.row.ticket} was gone already."
        if target.closed:
            text = f"Something else has closed the rest. {text}"
        if target.done:  # The sentence comes before the numbers.
            answer = {"success": True, "order_sent": answer["order_sent"], "message": text, **answer}
        else:
            answer.update(error=text, error_code="position_closed")
        if target.done and not answer["order_sent"]:
            answer["no_action"] = True
    if kind == "positions":
        answer.update(_net_pnl([row]))
    return answer


def _net_pnl(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What the closing deals have brought together, and what that leaves out. Empty if nothing was closed."""
    closed = [row["net_pnl"] for row in rows if row["closed_volume"]]
    if not closed:
        return {}
    total = _sum(closed)
    return {"net_pnl": total, "net_pnl_note": _NET_PNL_NOTE if total is not None else (
        "The terminal does not show all closing deals yet. trade_history will."
    )}


def _several(mt5: Any, targets: List[Target], kind: str, full: bool) -> Dict[str, Any]:
    """The answer for several positions or pending orders: how it went, then one row for each."""
    noun, done_word = _WORDS[kind]
    failed = [target for target in targets if not target.done and not target.skipped]
    counts: Dict[str, int] = {f"{done_word}_count": 0}
    for target in targets:
        counts[f"{target.result}_count"] = counts.get(f"{target.result}_count", 0) + 1
    answer: Dict[str, Any] = {"success": not failed, "order_sent": any(target.sent_at is not None for target in targets)}
    if failed:
        done = sum(target.done for target in targets)
        answer.update(
            _joint_problem(failed),
            partial_failure=any(target.closed for target in targets),
            **{_LEFT[kind]: [target.row.ticket for target in failed if target.left != 0]},
        )
        how_far = f"{done} of {len(targets)} {noun}s are {done_word}, but not" if done else f"No {noun} is {done_word}:"
        answer["error"] = f"{how_far} {', '.join(str(target.row.ticket) for target in failed)}. {answer['error']}"
    answer.update(counts)
    rows = [_result(mt5, target, kind, full) for target in targets]
    if kind == "positions":
        answer.update(_net_pnl(rows))
    answer["results"] = rows
    return answer


def _joint_problem(failed: List[Target]) -> Dict[str, Any]:
    """The different reasons for the failures, one example of each, and a common code if there is one."""
    reasons: Dict[Any, Dict[str, Any]] = {}
    for target in failed:
        problem = _problem(target)
        reasons.setdefault(problem.get("error_code"), problem)
    first = next(iter(reasons.values()))
    remedies = dict.fromkeys(reason["remediation"] for reason in reasons.values() if reason.get("remediation"))
    out = {
        "error": " ".join(reason["error"] for reason in reasons.values()),
        "error_code": first["error_code"] if len(reasons) == 1 else "close_incomplete",
    }
    if remedies:
        out["remediation"] = " ".join(remedies)
    if any(target.result == "unknown" for target in failed):
        out["ambiguous"] = True
    return out


def _problem(target: Target) -> Dict[str, Any]:
    """What went wrong with a position or order, in words, with a code and what to do."""
    ticket = target.row.ticket
    problem = {"error": f"{ticket} is still there.", "error_code": "close_incomplete", **target.problem}
    if target.result == "skipped":
        return {"error": f"Position {ticket} {target.skipped}. It was left open.", "error_code": "close_scope_changed"}
    if target.result in ("queued", "unknown"):
        problem.update(closing.unclear_problem(target), remediation=WHERE_TO_LOOK)
        if target.result == "unknown":
            problem["ambiguous"] = True
    elif target.result == "partly_closed":
        why = f" {target.problem['error']}" if target.problem.get("error") else ""
        # Without a volume, what was to stay open would be closed, too.
        missing = f" --volume {target.wanted - target.closed:g}" if target.wanted < target.held - 1e-9 else ""
        problem.update(
            error=f"Only {target.closed:g} of {target.wanted:g} lots of position {ticket} were closed.{why}",
            error_code="partly_closed",
            remediation=f"Close the rest with trade_close --ticket {ticket}{missing}, or keep it.",
        )
    return problem


def _result(mt5: Any, target: Target, kind: str, full: bool) -> Dict[str, Any]:
    """What became of one position or pending order: the same row for a single one and for each of several."""
    row = target.row
    out: Dict[str, Any] = {"result": target.result, "ticket": row.ticket, "symbol": row.symbol}
    if kind == "orders":
        out.update(
            order_type=validation.order_type_name(row.type), volume=row.volume_current, trigger_price=row.price_open,
        )
    else:
        out.update(
            side=validation._resolve_position_side(row, mt5), closed_volume=target.closed, position_volume_left=target.left,
            **(target.end.facts if target.end and not target.closed else closing.money(target)),
        )
        if 0 < target.closed < target.wanted:
            out["unfilled_volume"] = round(target.wanted - target.closed, 8)
        if len(target.deal_numbers) == 1:
            out["deal"] = target.deal_numbers[0]
    if not target.done:
        problem = _problem(target)
        out.update({key: value for key, value in problem.items() if key != "retryable" or value})
    if full:
        out.update(
            tries=target.tries, attempts=target.attempts, orders=target.orders, deals=target.deal_numbers,
        )
        if kind == "positions" and target.closed:
            opened = validation._time_sort_key(row, ("time_msc", "time"))
            out.update(
                entry_price=row.price_open, quoted_price=target.quoted,
                slippage_points=target.slippage(mt5, out["price"]),
                seconds_open=int(broker_now_epoch() - opened) if opened else None,
            )
    return out


def _flatten(
    mt5: Any, request: TradeCloseRequest, scope: Scope, history: Optional[HistoryLookup], full: bool,
) -> Dict[str, Any]:
    """Cancel the orders, close the positions, and look at both lists again. Only this last look decides about success.

    The orders go first: one that is filled in the meantime is a position by the time the positions are read. What turns
    up during the first round gets a second one. A client that cancels the call does not end this, because the orders that
    are gone already may have protected the positions.
    """
    run = Run()
    acted: Dict[str, List[Target]] = {"orders": [], "positions": []}
    left: Dict[str, List[int]] = {}
    unreadable: Dict[str, Dict[str, Any]] = {}

    def listed(kind: str) -> List[Any]:
        """What is in the scope now. If one list cannot be read, the other kind has to go all the same."""
        unreadable.pop(kind, None)
        try:
            return closing.select(mt5, kind, scope, priority=request.close_priority)
        except EndCall as end:
            unreadable[kind] = end.answer
            return []

    def fresh(kind: str, ticket: int) -> bool:
        return all(ticket != target.row.ticket for target in acted[kind])

    for _round in range(2):
        for kind in acted:
            rows = [row for row in listed(kind) if fresh(kind, row.ticket)]
            acted[kind] += _act(mt5, kind, rows, request, scope, run, history)
        left = {kind: [row.ticket for row in listed(kind)] for kind in acted}
        if not any(fresh(kind, ticket) for kind, tickets in left.items() for ticket in tickets):
            break
    everything = [target for targets in acted.values() for target in targets]
    if not everything:
        nothing = {"success": True, "no_action": True, "message": _nothing_matches(list(acted))}
        return next(iter(unreadable.values()), nothing)
    answer: Dict[str, Any] = {
        "success": not unreadable and not any(left.values()), "target": "all_exposure",
        "order_sent": any(target.sent_at is not None for target in everything),
    }
    if not answer["success"]:
        still = [
            f"{_WORDS[kind][0]}{'s' if len(tickets) > 1 else ''} {', '.join(map(str, tickets))}"
            for kind, tickets in left.items() if tickets
        ]
        problems = [
            {"error": f"What is left could not be read. {problem['error']}", "error_code": problem["error_code"]}
            for problem in unreadable.values()
        ]
        if still:
            problems.append({"error": f"The terminal still lists {' and '.join(still)}.", "error_code": "account_not_flat"})
        failed = [target for target in everything if not (target.done or target.skipped or target.result == "filled")]
        if failed:
            problems.append(_joint_problem(failed))
        answer["remediation"] = WHERE_TO_LOOK
        for problem in problems:  # The last one says the most.
            answer.update(problem)
        answer.update(
            {_LEFT[kind]: tickets for kind, tickets in left.items() if tickets},
            error=" ".join(problem["error"] for problem in problems),
            partial_failure=any(target.closed for target in everything),
        )
    shown = {kind: [_result(mt5, target, kind, full) for target in targets] for kind, targets in acted.items()}
    for row, target in zip(shown["orders"], acted["orders"]):
        if target.result != "filled":
            continue
        for name in ("error", "error_code", "remediation"):  # It is a position now, and that has a row of its own.
            del row[name]
        if request.side not in (None, validation._pending_order_side(target.row.type, mt5)):  # That one stays open.
            _add_warning(answer, target.problem["error_code"], target.problem["error"])
    for kind, targets in acted.items():
        answer[f"{_WORDS[kind][1]}_count"] = sum(target.result == _WORDS[kind][1] for target in targets)
    answer.update(_net_pnl(shown["positions"]))
    answer.update({_LEGS[kind]: rows for kind, rows in shown.items() if rows})
    _warn_of_others(answer, request, [target.row for target in everything])
    _note_comment(answer, request, [target.row for target in acted["positions"]], full)
    for target in everything:
        for warning in target.warnings:
            _add_warning(answer, warning["code"], warning["message"])
    return answer
