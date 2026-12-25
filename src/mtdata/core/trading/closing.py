"""Closing positions and cancelling pending orders: which ones, the requests for them, and what became of them.

The preview and the live run choose their targets with the same function and judge quotes and volumes by the same rules.
"""

from __future__ import annotations

import logging
import math
import time as _stdlib_time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from ...shared.request_context import cancelled_after_first_order
from ...utils.coercion import exact_integer
from ...utils.journal_costs import DEAL_MONEY_FIELDS, deal_net_pnl
from ...utils.mt5 import ORDER_NOT_SENT, broker_now, broker_now_epoch
from ...utils.quote import positive_quote_value, quote_age_warning, tick_value
from . import comments, prepare, time, validation
from .book import (
    BookUnavailable,
    EndCall,
    HistoryLookup,
    explain_missing,
    find_open,
    in_words,
    read_open,
    unknown_side,
)
from .gateway import send_order_once, watch_sent_requests
from .orders import _send_order_with_fill_mode_retry, _slippage
from .outcome import recent_deals
from .refusals import explain_refusal
from .use_cases.common import _sort_close_positions, _trade_row_to_dict, open_result

logger = logging.getLogger(__name__)

_TINY = 1e-9  # Volumes are no closer to each other than this unless they are equal.
# These refusals pass after a moment: no quotes, too many requests, a request that is still being processed, and an order
# that is just being filled or a position at its stop. That takes the broker 0.3 to 0.5 s.
_BUSY = {10021, 10024, 10028, 10029}
_MOST_TRIES = 5
# Seconds to wait because of them. Clients give up after a minute or so. Orders and positions have as much each: a broker
# that is busy with many cancelled orders must not keep the positions open.
_PATIENCE = 15.0
# These can mean that something else has just closed a part of the position: the volume is too large then (10013, 10014,
# 10038), or look_again has ended the tries after a new price or a way to fill that the broker does not take.
_LOOK_AGAIN = {10004, 10013, 10014, 10020, 10030, 10038}
# The broker or the terminal has switched off automatic trading. No other request can work then.
_HOPELESS = {10026, 10027}
_CLOSED_ALREADY = 10036
# The lists of the terminal follow the broker with a delay. They are read until they show what was done, or for 1.5 s.
_LOOKS = (0.0, 0.1, 0.2, 0.4, 0.8)
_UNCLEAR = {
    "queued": ("order_queued", "The broker has taken the request, but not finished it yet."),
    "unknown": ("order_send_ambiguous", "MetaTrader gave no clear answer, so the request may still be carried out."),
}


# --- which ones


@dataclass(frozen=True)
class Scope:
    """Which positions and pending orders are meant. ``side`` and ``pnl`` only concern positions."""

    symbol: Optional[str] = None
    magic: Optional[int] = None
    side: Optional[str] = None
    pnl: str = "all"

    def excludes(self, mt5: Any, kind: str, row: Any) -> Optional[str]:
        """Why a position or order is not meant, to follow its name. None if it is."""
        if self.symbol is not None and row.symbol != self.symbol:
            return f"belongs to {row.symbol}, not to {self.symbol}"
        magic = validation._safe_int_magic(getattr(row, "magic", None))
        if self.magic is not None and magic != self.magic:
            return f"has the magic number {magic}, not {self.magic}"
        if kind == "orders":
            return None
        side = validation._resolve_position_side(row, mt5)
        if self.side is not None and side != self.side:
            return f"is a {side} position, not a {self.side} position"
        result = open_result(row) or 0.0
        if self.pnl == "profit" and result <= 0 or self.pnl == "loss" and result >= 0:
            return f"is not in {self.pnl}, with swap included"
        return None


def select(
    mt5: Any, kind: str, scope: Scope, *, ticket: Optional[int] = None, priority: Optional[str] = None,
    history: Optional[HistoryLookup] = None,
) -> List[Any]:
    """The open ``positions`` or pending ``orders`` that are meant, in the order in which they are to go."""
    noun = "position" if kind == "positions" else "pending order"
    if ticket is not None:
        purpose = f"{'close position' if kind == 'positions' else 'cancel pending order'} {ticket}"
        row = find_open(mt5, kind, ticket, purpose=purpose)
        if row is None:
            raise EndCall(explain_missing(mt5, kind, ticket, purpose=purpose, history=history))
        if reason := scope.excludes(mt5, kind, row):
            raise EndCall({
                "success": False, "ticket": ticket, "error_code": "ticket_not_in_scope",
                "error": f"{noun.capitalize()} {ticket} {reason}.",
                "remediation": "Leave out what does not fit, or correct the ticket.",
            })
        return [row]
    found = read_open(mt5, kind, purpose=f"choose {noun}s")
    rows = [row for row in found if not scope.excludes(mt5, kind, row)]
    if not rows and scope.symbol is not None and (unknown := validation._validate_trading_symbol(mt5, scope.symbol)):
        raise EndCall(unknown)
    tickets = [validation._safe_int_ticket(getattr(row, "ticket", None)) for row in rows]
    if None in tickets or len(set(tickets)) < len(tickets):
        raise EndCall({
            "success": False, "error_code": "invalid_target_tickets",
            "error": "The broker snapshot contains missing, invalid, or duplicate target tickets.",
        })
    return _sort_close_positions(rows, priority, mt5) if kind == "positions" else rows


# --- the rules that preview and live run share


class Quote(NamedTuple):
    price: Optional[float] = None  # on the side that closes the position
    both: Dict[str, float] = {}  # bid and ask, if there are both
    warning: Optional[str] = None
    problem: Optional[Dict[str, Any]] = None


def quote_to_close(mt5: Any, symbol: str, side: Optional[str], info: Any) -> Quote:
    """The price at which a position could be closed now, or why it cannot be closed.

    A close must not be held to the rules for opening. It needs only its own side of the quote, however old that is, and
    with market or exchange execution not even that, because the broker fills at its own price.
    """
    for wait in (0.0, 0.1, 0.1):
        if wait:
            _stdlib_time.sleep(wait)
        reason = ""
        try:
            tick = mt5.symbol_info_tick(symbol)
        except Exception as exc:  # For example, because the time of the quote makes no sense.
            tick, reason = None, f" {exc}"
        bid, ask = (positive_quote_value(tick_value(tick, name)) for name in ("bid", "ask"))
        crossed = bid is not None and ask is not None and ask < bid
        if not crossed:
            break
    price = bid if side == "BUY" else ask
    if (price is None or crossed) and validation._safe_int_attr(info, "trade_exemode", -1) not in (2, 3):
        return Quote(problem={
            "error": (
                f"The quote of {symbol} is crossed: the ask {ask} lies below the bid {bid}." if crossed
                else f"There is no {'bid' if side == 'BUY' else 'ask'} price of {symbol} at the moment.{reason}"
            ),
            "error_code": "invalid_market_quote" if crossed else "quote_unavailable",
            "remediation": "Try again in a moment. trade_session_context says when the market opens.",
        })
    warning = quote_age_warning(validation._tick_age_seconds(tick), symbol=symbol) if price else None
    return Quote(price, {"bid": bid, "ask": ask} if bid and ask else {}, warning)


def lots_to_close(position: Any, volume: Optional[float], info: Any) -> tuple[float, Optional[Dict[str, Any]]]:
    """The volume to close, all of it if none is given, and what is wrong with it.

    The largest volume of an order does not count here, because a larger one is closed in parts. The smallest one counts for
    a part, but not for all of a position, nor for what stays open: brokers allow both (tried on a demo account).
    """
    held = positive_quote_value(getattr(position, "volume", None))
    if held is None:
        return 0.0, _invalid_volume(f"Position {position.ticket} has no valid volume.")
    if volume is None or abs(volume - held) < _TINY:
        return held, None
    lots, problem = validation._validate_volume(volume, info, one_order=False)
    if problem:
        return 0.0, _invalid_volume(f"{problem[0].upper()}{problem[1:]}.")
    if lots > held:
        return 0.0, _invalid_volume(f"Position {position.ticket} has only {held:g} lots, not {lots:g}.")
    return lots, None


def small_rest_warning(ticket: int, rest: float, info: Any) -> Optional[str]:
    """What to say if so little of a position stays open that no part of it can be closed."""
    least = positive_quote_value(getattr(info, "volume_min", None))
    if least is None or not _TINY < rest < least - _TINY:
        return None
    return (
        f"{rest:g} lots of position {ticket} stay open. That is less than the smallest volume of an order, {least:g}, so they "
        "can only be closed all at once."
    )


def _invalid_volume(text: str) -> Dict[str, Any]:
    return {
        "error": text, "error_code": "invalid_volume",
        "remediation": "symbols_describe shows smallest volume and step. Leave out --volume to close all of it.",
    }


def next_part(lots: float, info: Any) -> float:
    """What the next order closes. A position can be larger than the largest order that the broker takes."""
    most = positive_quote_value(getattr(info, "volume_max", None))
    if most is None or lots <= most + _TINY:
        return lots
    least = positive_quote_value(getattr(info, "volume_min", None)) or 0.0
    if 0 < lots - most < least - _TINY:  # Leave enough for one more order.
        most = lots - least
    step = positive_quote_value(getattr(info, "volume_step", None)) or 0.01
    part = round(math.floor(most / step + 1e-6) * step, 8)
    return part if part > 0 else lots  # Limits that make no sense are left to the broker.


def parts(lots: float, info: Any) -> int:
    """How many orders it takes to close this volume."""
    count = 0
    while lots > _TINY:
        lots, count = round(lots - next_part(lots, info), 8), count + 1
    return count


def comment_to_send(comment: Optional[str], position: Any, lots: float) -> str:
    """The comment of an order that closes ``lots`` of a position. Without one from the user, what stays open keeps its own."""
    if lots < validation._safe_float_attr(position, "volume") - _TINY and not str(comment or "").strip():
        return comments.fit_comment(str(getattr(position, "comment", None) or ""))
    return comments._normalize_trade_comment(comment, default="mtdata close")


def new_comment_warning(ticket: int, old: str, new: str) -> str:
    return (
        f"What stays open of position {ticket} gets the comment '{new}' instead of '{old}', because MetaTrader gives it that "
        "of the closing order."
    )


def closed_market_problem(symbol: str) -> Optional[Dict[str, Any]]:
    """Only previews are blocked while the market is closed. The broker knows its hours best, so live closes go out."""
    closure = time.market_closure(symbol, broker_now())
    if not closure:
        return None
    code, text, remedy = prepare._why_quote_is_unusable(symbol, closure)
    return {"error": text, "error_code": code, "remediation": remedy}


# --- the requests


@dataclass
class Target:
    """A position or pending order that shall go, and what became of it."""

    row: Any  # as the terminal showed it before the first request
    info: Any = None  # what the broker says about the symbol
    held: float = 0.0  # lots of the position before the first request
    wanted: float = 0.0  # lots to close
    checked: bool = False  # whether this volume fits the position
    closed: float = 0.0  # lots that the broker says it has closed
    fills: List[tuple[float, Optional[float]]] = field(default_factory=list)  # volume and price of each reply
    orders: List[int] = field(default_factory=list)  # numbers of the closing orders and deals in the replies
    deal_numbers: List[int] = field(default_factory=list)
    deals: List[Any] = field(default_factory=list)
    quoted: Optional[float] = None  # price before the first request
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    tries: int = 0
    sent_at: Optional[float] = None  # None if nothing has left the computer
    unclear: Optional[str] = None  # "queued" or "unknown": it may be carried out although nobody has confirmed it
    problem: Dict[str, Any] = field(default_factory=dict)
    skipped: Optional[str] = None  # why it does not belong to the scope any more
    gone: bool = False  # Something else has closed, filled or cancelled it.
    left: Optional[float] = None  # lots, or 1 for an order, that the last look has found. None if it could not look.
    result: str = ""
    warnings: List[Dict[str, str]] = field(default_factory=list)

    @property
    def done(self) -> bool:
        """Whether what was asked for is the case. Whoever wants to keep a part open is not served if all is gone."""
        gone = () if self.wanted < self.held - _TINY else ("already_closed", "already_gone")
        return self.result in ("closed", "reduced", "cancelled", *gone)

    def slippage(self, mt5: Any, price: Optional[float]) -> Optional[float]:
        """How many points the fill was worse than the first quote. Below zero it was better."""
        side = prepare._OPPOSITE[validation._resolve_position_side(self.row, mt5)]
        plan = prepare.OrderPlan(self.row.symbol, side, 0.0, info=self.info)
        return _slippage(plan, self.quoted, price) if self.quoted else None

    def warn(self, code: str, text: str) -> None:
        if not any(warning["code"] == code for warning in self.warnings):
            self.warnings.append({"code": code, "message": text})

    def take_reply(self, mt5: Any, reply: Any, last_error: Any, purpose: str) -> Optional[int]:
        """Note what a reply says, apart from fills. Return its code if it is a clear one."""
        try:
            code = exact_integer(getattr(reply, "retcode", None))
        except ValueError:
            code = None
        text = getattr(reply, "comment", None)
        if reply is not None and code == ORDER_NOT_SENT:
            self.problem = {
                "error": f"The request to {purpose} did not leave this computer. MetaTrader says: {text}.",
                "error_code": "order_not_sent",
                "remediation": "Correct what MetaTrader names, or check that the terminal is running, and try again.",
            }
            return code
        self.sent_at = self.sent_at or broker_now_epoch()
        for name, numbers in (("order", self.orders), ("deal", self.deal_numbers)):
            if number := validation._safe_int_ticket(getattr(reply, name, None)):
                numbers.append(number)
        logger.info(
            "event=broker_reply purpose=%r retcode=%s order=%s deal=%s volume=%s price=%s", purpose, code,
            *(getattr(reply, name, None) for name in ("order", "deal", "volume", "price")),
        )
        status = validation._trade_execution_status(mt5, code)
        if reply is None or validation._ambiguous_trade_retcode(mt5, code):
            self.unclear = "unknown"
            if not validation._is_success_last_error(last_error):
                self.problem = {"last_error": last_error}
        elif status == "queued":
            self.unclear = "queued"
        elif status == "rejected":
            self.gone = code == _CLOSED_ALREADY
            refused = explain_refusal(code, text, purpose)
            self.problem = {key: refused[key] for key in ("error", "error_code", "remediation", "retryable")}
        if code is not None and status != "complete":
            self.problem.update(retcode=code, retcode_name=mt5.retcode_name(code))
        return code


class Run:
    """What the requests of one call share: whether it makes sense to go on.

    With ``may_stop``, the call ends when its client cancels it, and leaves the rest as it is.
    """

    def __init__(self, *, may_stop: bool = False) -> None:
        self.may_stop = may_stop
        self.ended: Optional[Dict[str, Any]] = None  # what to say about each target that is not tried any more

    def visit(self, targets: List[Target], send: Callable[[Target], Optional[int]]) -> None:
        """Act on one target after the other. What the broker refuses only for the moment gets another turn at the end."""
        waiting, refused_in_a_row, patience = deque(targets), 0, _PATIENCE
        while waiting:
            target = waiting.popleft()
            if self.may_stop and cancelled_after_first_order():
                self.ended = {
                    "error": "The client cancelled the call before that.", "error_code": "cancelled_by_client",
                    "remediation": "Send the request again if you still want the rest of it.",
                }
            if self.ended:
                target.problem = dict(self.ended)
                continue
            target.tries += 1
            target.problem = {}
            try:
                with watch_sent_requests() as sent:
                    code = send(target)
            except Exception as exc:  # One strange position must not keep the others open.
                logger.exception("event=close_failed ticket=%s", target.row.ticket)
                code = None
                target.problem = {
                    "error": f"{target.row.ticket} failed inside mtdata: {exc}",
                    "error_code": "internal_execution_error",
                }
                if any(sent):
                    target.sent_at, target.unclear = target.sent_at or broker_now_epoch(), "unknown"
            if code in _HOPELESS:
                self.ended = {**target.problem, "error": f"Not tried after this answer: {target.problem['error']}"}
            if code not in _BUSY or target.tries >= _MOST_TRIES or patience <= 0:
                refused_in_a_row = 0
                continue
            pause = min(0.25 * 2 ** refused_in_a_row, 2.0, patience)
            refused_in_a_row += 1
            patience -= pause
            _stdlib_time.sleep(pause)
            waiting.append(target)


def close_positions(
    mt5: Any, rows: List[Any], scope: Scope, run: Run, *, volume: Optional[float] = None,
    deviation: Optional[int] = None, comment: Optional[str] = None,
) -> List[Target]:
    """Close positions, or ``volume`` lots of one, and find out what became of them."""
    held = [validation._safe_float_attr(row, "volume") for row in rows]
    targets = [Target(row, held=lots, wanted=lots if volume is None else volume) for row, lots in zip(rows, held)]
    run.visit(targets, lambda target: _close(mt5, target, scope, volume, deviation, comment))
    _look_at_positions(mt5, targets)
    return targets


def _close(
    mt5: Any, target: Target, scope: Scope, volume: Optional[float], deviation: Optional[int], comment: Optional[str],
) -> Optional[int]:
    """Send what closes a position, in several orders if it is larger than the largest one.

    It is read again before each order. The first refusal, partial fill or unclear reply ends it. But if something else has
    just closed a part, a full close goes on with what is left, and a partial one leaves the decision to the user.
    """
    ticket, side, code = target.row.ticket, validation._resolve_position_side(target.row, mt5), None
    with suppress(Exception):  # The broker knows its rules, so a close goes out without them.
        target.info = mt5.symbol_info(target.row.symbol)
    while True:
        try:
            position = find_open(mt5, "positions", ticket, purpose=f"close position {ticket}")
        except BookUnavailable as stop:
            target.problem = stop.answer
            return None
        if position is None:
            target.gone = not target.closed
            return None
        if side is None:
            target.problem = unknown_side("positions", ticket)
            return None
        reason = scope.excludes(mt5, "positions", position)
        if validation._resolve_position_side(position, mt5) != side:
            reason = f"is no {side} position any more"
        if reason and not target.closed:
            target.skipped = reason
            return None
        there, expected = validation._safe_float_attr(position, "volume"), round(target.held - target.closed, 8)
        if not target.checked:
            target.held = there
            lots, problem = lots_to_close(position, volume, target.info)
            if problem:
                target.problem = problem
                return None
            target.wanted, target.checked = lots, True
        elif 0 < there < expected - _TINY:
            if volume is not None:
                target.problem = {"error_code": "position_changed", "error": (
                    f"Position {ticket} has only {there:g} lots now, not {expected:g}, because something else has closed a "
                    "part of it."
                ), "remediation": "Look at trade_get_open, and send the close again if you still want it."}
                return None
            target.held = target.wanted = round(target.closed + there, 8)
            target.problem = {}
        elif code in _LOOK_AGAIN:
            return code
        before, part = target.closed, next_part(round(target.wanted - target.closed, 8), target.info)
        code = _send_close(mt5, target, position, side, part, deviation, comment)
        if code not in _LOOK_AGAIN and (
            target.closed - before < part - _TINY or target.closed > target.wanted - _TINY
        ):
            return code


def _send_close(
    mt5: Any, target: Target, position: Any, side: str, lots: float, deviation: Optional[int], comment: Optional[str],
) -> Optional[int]:
    info = target.info
    quote = quote_to_close(mt5, position.symbol, side, info)
    if quote.problem:
        target.problem = quote.problem
        return None
    plan = prepare.OrderPlan(position.symbol, prepare._OPPOSITE[side], lots, info=info)
    target.quoted = target.quoted or quote.price
    stopped: Dict[str, Any] = {}

    def allowed_points(price: Optional[float], both: Dict[str, float]) -> Optional[int]:
        """The deviation for the next request, or None if the price has moved too far already.

        One that the user has set counts from the first quote, so that several tries do not add up. Without one, getting
        out counts more than the price, and each try starts from the newest quote.
        """
        points = prepare._allowed_slippage(plan, deviation, both)
        if deviation is None or not target.quoted or plan.shown["deviation_enforced"] is False:
            return points
        worse = max(0.0, _slippage(plan, target.quoted, price) or 0.0)
        if worse <= points + 1e-6:
            return int(points - worse)
        stopped.update(error_code="price_moved_beyond_deviation", error=(
            f"The price moved from {target.quoted} to {price} before the broker closed position {position.ticket}. "
            f"That is more than the {deviation} points that deviation allows."
        ), remediation="Leave out --deviation, or allow more.")
        return None

    points = allowed_points(quote.price, quote.both)
    if points is None:
        target.problem = stopped
        return None
    request = {
        "action": mt5.TRADE_ACTION_DEAL, "position": position.ticket, "symbol": position.symbol, "volume": lots,
        "type": validation._safe_int_attr(mt5, f"ORDER_TYPE_{plan.side}", 0 if plan.side == "BUY" else 1),
        "deviation": points,
        "comment": comment_to_send(comment, position, lots),
        "type_time": mt5.ORDER_TIME_GTC, "type_filling": validation._candidate_fill_modes(mt5, info)[0],
    }
    if quote.price is not None:
        request["price"] = quote.price
    magic = validation._safe_int_magic(getattr(position, "magic", None))
    if magic is not None:
        request["magic"] = magic

    def look_again(request: Dict[str, Any], refusal: Any) -> bool:
        """Before another try: is all of the position still there, and what is its price now?"""
        now = find_open(mt5, "positions", position.ticket, purpose=f"close position {position.ticket}")
        if now is None or now.volume < position.volume - _TINY:
            return False  # _close looks at it, too, and decides.
        new = quote_to_close(mt5, position.symbol, side, info)
        if new.problem:
            stopped.update(new.problem)
            return False
        price = new.price
        if price == request.get("price"):  # The terminal does not show the new price yet, but the refusal names it.
            price = positive_quote_value(getattr(refusal, "bid" if side == "BUY" else "ask", None)) or price
        if price is not None:
            request["price"] = price
        request["deviation"] = allowed_points(price, new.both)
        return request["deviation"] is not None

    reply, last_error, attempts, sent = _send_order_with_fill_mode_retry(
        mt5, request, symbol_info=info, price_refresh=look_again,
    )
    target.attempts += attempts
    if len(attempts) > 1:  # The broker has refused the ones before, whatever became of the last one.
        target.sent_at = target.sent_at or broker_now_epoch()
    code = target.take_reply(mt5, reply, last_error, f"close position {position.ticket}")
    if quote.warning:
        target.warn("quote_stale", quote.warning)
    for warning in plan.warnings:
        target.warn(warning["code"], warning["message"])
    if validation._trade_execution_status(mt5, code) in ("complete", "partial"):
        fill = validation._market_fill_observation(mt5, reply, lots)
        if fill["filled_volume"] is None:
            target.unclear = "unknown"
        else:
            target.closed = round(target.closed + fill["filled_volume"], 8)
            target.fills.append((fill["filled_volume"], fill["price"]))
            if fill["unfilled_volume"] and sent["type_filling"] == validation._safe_int_attr(mt5, "ORDER_FILLING_RETURN", 2):
                target.unclear = "queued"  # With this way of filling, the rest stays in the market.
    elif stopped:
        target.problem.update(stopped)
    return code


def cancel_orders(mt5: Any, rows: List[Any], run: Run) -> List[Target]:
    """Cancel pending orders, and find out what became of them."""
    targets = [Target(row) for row in rows]

    def cancel(target: Target) -> Optional[int]:
        ticket = target.row.ticket
        purpose = f"cancel pending order {ticket}"
        try:
            if target.tries > 1 and find_open(mt5, "orders", ticket, purpose=purpose) is None:
                target.gone = True
                return None
        except BookUnavailable as stop:
            target.problem = stop.answer
            return None
        reply, last_error = send_order_once(mt5, {"action": mt5.TRADE_ACTION_REMOVE, "order": ticket})
        code = target.take_reply(mt5, reply, last_error, purpose)
        target.attempts.append({"retcode": code, "comment": getattr(reply, "comment", None)})
        target.closed = 1.0 if validation._trade_execution_status(mt5, code) == "complete" else 0.0
        return code

    run.visit(targets, cancel)
    _look_at_orders(mt5, targets)
    return targets


# --- what became of them


def _look_at_positions(mt5: Any, targets: List[Target]) -> None:
    """Find out how much of each position is left, and what the closes have brought."""
    sent, listed = [target for target in targets if target.sent_at is not None], None
    for wait in _LOOKS if sent else ():
        if wait:
            _stdlib_time.sleep(wait)
        try:
            listed = {row.ticket: row for row in read_open(mt5, "positions", purpose="tell what is still open")}
        except BookUnavailable:
            listed = None
        numbered = any(target.orders or target.deal_numbers for target in sent)
        deals = recent_deals(mt5, min(target.sent_at for target in sent)) if numbered else []
        for target in sent:
            rest = (listed or {}).get(target.row.ticket)
            target.left = None if listed is None else round(rest.volume, 8) if rest else 0.0
            target.deals = [deal for deal in deals if deal.order in target.orders or deal.ticket in target.deal_numbers]
        if all(_is_settled(target) for target in sent):
            break
    for target in targets:
        rest = (listed or {}).get(target.row.ticket)
        if target.sent_at is None and listed is not None and rest is None:
            target.gone = True
        _judge_position(target)
        if rest and target.closed and rest.comment != target.row.comment:
            text = new_comment_warning(target.row.ticket, target.row.comment, rest.comment)
            target.warn("position_comment_changed", text)
        if target.closed and (text := small_rest_warning(target.row.ticket, target.left or 0.0, target.info)):
            target.warn("rest_below_smallest_volume", text)


def _dealt(target: Target) -> float:
    return round(sum(validation._safe_float_attr(deal, "volume") for deal in target.deals), 8)


def _is_settled(target: Target) -> bool:
    """Whether the lists show what the replies have promised."""
    closed = target.wanted if target.unclear else target.closed
    left = 0.0 if target.gone else target.held - closed
    return (
        target.left is not None and target.left <= left + _TINY
        and (not target.orders or _dealt(target) >= closed - _TINY)
    )


def _judge_position(target: Target) -> None:
    """Say in one word what became of a position. An unclear reply never becomes a clear refusal."""
    if target.skipped or target.sent_at is None:
        target.result = "already_closed" if target.gone else "skipped" if target.skipped else "not_closed"
        target.left = 0.0 if target.gone else target.held
        return
    if target.unclear:  # Nobody has said how much was closed, so the lists do.
        less = 0.0 if target.left is None else target.held - target.left
        target.closed = round(max(target.closed, min(target.wanted, max(_dealt(target), less))), 8)
        if target.closed > target.wanted - _TINY:
            target.unclear = None
    promised = 0.0 if target.gone else round(target.held - target.closed, 8)
    more = 0.0 if target.left is None else round(target.left - promised, 8)
    if more > 0 and target.closed and _dealt(target) > target.closed - _TINY:
        # The terminal knows the closing deals, so its list is up to date: somebody has added to the position.
        if target.wanted > target.held - _TINY:
            target.wanted = round(target.wanted + more, 8)
        target.held = round(target.held + more, 8)
    elif target.left is None or more > 0 and (target.closed or target.gone):
        if target.left is not None:
            target.warn("still_listed", (
                f"The terminal still lists {target.left:g} lots of position {target.row.ticket}. According to the broker, "
                f"{promised:g} are left."
            ))
        target.left = None if target.unclear else promised
    if target.closed > target.wanted - _TINY:
        target.result = "reduced" if target.left else "closed"
    elif target.left == 0:
        target.result = "already_closed"  # Nothing is left, but by none of these requests.
    elif target.unclear:
        target.result = target.unclear
    else:
        target.result = "partly_closed" if target.closed else "not_closed"
    if target.result in ("closed", "reduced", "already_closed"):
        target.problem = {}


def _look_at_orders(mt5: Any, targets: List[Target]) -> None:
    """Find out which orders are gone, and whether one was filled before it could be cancelled."""
    sent = [target for target in targets if target.sent_at is not None]
    for wait in _LOOKS if sent else ():
        if wait:
            _stdlib_time.sleep(wait)
        try:
            listed = {row.ticket for row in read_open(mt5, "orders", purpose="tell what is still waiting")}
        except BookUnavailable:
            listed = None
        for target in sent:
            target.left = None if listed is None else float(target.row.ticket in listed)
        if all(target.left == 0 or not (target.closed or target.unclear) for target in sent if target.left is not None):
            break
    vanished = [target for target in targets if target.gone or target.left == 0 and not target.closed]
    deals = recent_deals(mt5, min(target.sent_at or broker_now_epoch() for target in vanished)) if vanished else []
    for target in targets:
        ticket = target.row.ticket
        if target.closed:
            target.result = "cancelled"
            if target.left == 1:
                target.warn("still_listed", f"The broker has cancelled order {ticket}, but the terminal still lists it.")
        elif target in vanished:
            position = _position_of_order(mt5, ticket, deals)
            target.result = "filled" if position or any(deal.order == ticket for deal in deals) else (
                "cancelled" if target.unclear else "already_gone"
            )
            target.problem = {} if target.result != "filled" else {
                "error_code": "order_already_filled", "error": (
                    f"Pending order {ticket} was filled before it could be cancelled"
                    + (f", and {in_words(mt5, 'positions', position)} is open." if position else ".")
                ), "remediation": "trade_get_open shows its stop and target. trade_close closes it.",
            }
        else:
            target.result = target.unclear if target.sent_at is not None and target.unclear else "not_cancelled"


def _position_of_order(mt5: Any, ticket: int, deals: List[Any]) -> Any:
    """The open position that an order has opened or, on a netting account, added to."""
    numbers = {ticket, *(deal.position_id for deal in deals if deal.order == ticket)}
    try:
        rows = read_open(mt5, "positions", purpose="tell whether the order was filled")
    except BookUnavailable:
        return None
    return next((row for row in rows if {row.ticket, getattr(row, "identifier", None)} & numbers), None)


def money(target: Target) -> Dict[str, Optional[float]]:
    """What the closing deals have brought, and the average price. The values are None as long as a deal is missing."""
    filled = [(volume, price) for volume, price in target.fills if price]
    if target.closed and abs(_dealt(target) - target.closed) < _TINY:
        rows = [_trade_row_to_dict(deal) for deal in target.deals]
        filled = [(row["volume"], row["price"]) for row in rows]
        nets = [deal_net_pnl(row, require_profit=True) for row in rows]
        sums = {name: _total(row.get(name) for row in rows) for name in DEAL_MONEY_FIELDS}
        sums["net_pnl"] = _total(nets)
    else:
        sums = dict.fromkeys((*DEAL_MONEY_FIELDS, "net_pnl"))
    lots = sum(volume for volume, _price in filled)
    price = float(f"{sum(volume * price for volume, price in filled) / lots:.12g}") if lots else None
    return {"price": price, **sums}


def _total(values: Any) -> Optional[float]:
    numbers = [validation.coerce_finite_float(value) for value in values]
    return None if None in numbers else round(math.fsum(numbers), 2)


def unclear_problem(target: Target) -> Dict[str, Any]:
    """Error and code for a request whose outcome nobody knows."""
    code, text = _UNCLEAR[target.unclear]
    if target.closed:
        text = f"Only {target.closed:g} of {target.wanted:g} lots are closed so far. {text}"
    return {"error": text, "error_code": code}
