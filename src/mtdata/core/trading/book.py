"""Reading what is open and waiting. A list that could not be read must never pass for an empty one."""

from __future__ import annotations

import time as _stdlib_time
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from ...bootstrap.settings import mt5_config
from . import validation

_DAY_SECONDS = 86_400


class PastTicket(NamedTuple):
    """What the history says about a ticket."""

    state: str  # closed, filled, gone or seen
    text: str  # a sentence about it
    facts: Dict[str, Any] = {}  # what closed a position, at which price, when and with which result


# Looks up a ticket of the "positions" or "orders". None if the history says nothing. It raises BookUnavailable if the
# history cannot be read.
HistoryLookup = Callable[[int, str], Optional[PastTicket]]


class EndCall(Exception):
    """Ends a trading call before anything is sent. ``answer`` says why."""

    def __init__(self, answer: Dict[str, Any]) -> None:
        super().__init__(answer.get("error") or answer.get("message"))
        self.answer = answer


class BookUnavailable(EndCall):
    """The terminal did not hand out its positions, orders or history."""


def read_open(mt5: Any, kind: str, *, purpose: str, **filters: Any) -> List[Any]:
    """Read the ``positions`` or the pending ``orders``. ``purpose`` completes "mtdata cannot safely ...".

    A read that fails is repeated twice, because a terminal that is busy for a moment is no reason to give up.
    """
    reason = None
    for wait in (0.0, 0.1, 0.1):
        if wait:
            _stdlib_time.sleep(wait)
        try:
            rows = (mt5.positions_get if kind == "positions" else mt5.orders_get)(**filters)
        except Exception as exc:
            rows, reason = None, str(exc)
        if rows is not None:
            return list(rows)
    raise BookUnavailable(validation.snapshot_unavailable_error(mt5, snapshot=kind, context=purpose, reason=reason))


def find_open(mt5: Any, kind: str, ticket: int, *, purpose: str, by_identifier: bool = False) -> Any:
    """The position or pending order with this ticket, or None.

    A position gets another ticket when it is reversed on a netting account, or opened again by the broker to charge
    swaps. Only its identifier stays. ``by_identifier`` accepts that, too.
    """
    names = ("ticket", "identifier") if by_identifier else ("ticket",)
    for filters in ({"ticket": ticket}, {}):
        rows = read_open(mt5, kind, purpose=purpose, **filters)
        for name in names:
            found = [row for row in rows if validation._safe_int_ticket(getattr(row, name, None)) == ticket]
            if len(found) > 1:
                raise BookUnavailable(validation.snapshot_unavailable_error(
                    mt5, snapshot=kind, context=purpose, reason=f"The terminal lists {ticket} twice.",
                ))
            if found:
                return found[0]
    return None


def order_end(kind: Any, stored: float) -> float:
    """When a pending order ends, in UTC seconds, from its ``type_time`` and ``time_expiration``. Zero stays zero.

    For orders that end with a day (ORDER_TIME_DAY is 1, ORDER_TIME_SPECIFIED_DAY 3), MetaTrader stores the start of this
    day on the broker's clock. The day has 23 or 25 hours if that clock changes to or from summer time.
    """
    if kind not in (1, 3) or not stored:
        return stored
    begins, ends = (
        mt5_config.get_time_offset_seconds(datetime.fromtimestamp(at, timezone.utc)) for at in (stored, stored + _DAY_SECONDS)
    )
    return stored + _DAY_SECONDS + begins - ends


def in_words(mt5: Any, kind: str, row: Any) -> str:
    """For example: position 50001 (BUY 0.3 EURUSD), or pending order 50002 (BUY_LIMIT 0.3 EURUSD at 1.09)."""
    if kind == "positions":
        return f"position {row.ticket} ({validation._resolve_position_side(row, mt5)} {row.volume:g} {row.symbol})"
    name = validation.order_type_name(getattr(row, "type", None))
    return f"pending order {row.ticket} ({name} {row.volume_current:g} {row.symbol} at {row.price_open})"


def unknown_side(kind: str, ticket: int) -> Dict[str, Any]:
    if kind == "positions":
        return {
            "error": f"Position {ticket} does not say whether it is long or short.", "error_code": "unknown_position_side",
        }
    return {
        "error": f"The type of pending order {ticket} is not known.", "error_code": "unsupported_pending_order_type",
    }


def explain_missing(
    mt5: Any, kind: str, ticket: int, *, purpose: str, history: Optional[HistoryLookup] = None,
) -> Dict[str, Any]:
    """The answer if there is no position ("positions") or pending order ("orders") with this ticket.

    It says what has become of the ticket, as far as the terminal knows. Nothing is ever done to another one instead:
    after a reversal, for example, the position that is left has the other direction.
    """
    checked, past = ["positions", "pending_orders"], None
    position = find_open(mt5, "positions", ticket, purpose=purpose, by_identifier=True)
    if position is not None and kind == "positions":
        return _not_this_one(
            ticket, "ticket_changed",
            f"There is no position {ticket} any more. It is now {in_words(mt5, kind, position)}.",
            f"Use --ticket {position.ticket} if you mean this position.",
        )
    if position is not None:
        return _not_this_one(
            ticket, "order_already_filled", f"Order {ticket} was filled, and {in_words(mt5, 'positions', position)} is open.",
            "trade_get_open shows its stop and target. trade_close without --target closes it.",
        )
    if kind == "positions":
        try:
            order = find_open(mt5, "orders", ticket, purpose=purpose)
        except BookUnavailable:
            order, checked = None, ["positions"]
        if order is not None:
            return _not_this_one(
                ticket, "ticket_is_pending_order", f"{ticket} is no position, but {in_words(mt5, 'orders', order)}.",
                "Use --target pending to cancel it.",
            )
    if history:
        with suppress(BookUnavailable):
            past = history(ticket, kind)
            checked.append("history")
    state, text, facts = past or PastTicket("unknown", "")
    if state == ("closed" if kind == "positions" else "gone"):
        return {
            "success": True, "result": "already_closed" if kind == "positions" else "already_gone", "no_action": True,
            "ticket": ticket, "message": f"{text} Nothing was sent.", **facts,
        }
    if state in ("filled", "gone"):
        code = "order_already_filled" if state == "filled" else "order_gone"
        return _not_this_one(ticket, code, text, "trade_get_open and trade_get_pending show what there is now.")
    return validation.ticket_not_found_error(ticket, checked_scopes=checked, note=text or None)


def _not_this_one(ticket: int, code: str, text: str, remedy: str) -> Dict[str, Any]:
    return {"success": False, "error": text, "error_code": code, "ticket": ticket, "remediation": remedy}
