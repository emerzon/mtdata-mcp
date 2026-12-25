"""The position that an order has opened: which one it is, and whether it has its stop loss and target."""

from __future__ import annotations

import logging
import math
import time as _stdlib_time
from typing import Any, Dict, Optional, Tuple

from ...utils.mt5_enums import deal_entry_action, trade_direction
from . import validation
from .gateway import send_order_once
from .outcome import deals_of, recent_deals
from .refusals import refusal_reason

logger = logging.getLogger(__name__)

# The terminal's lists follow the broker with a delay: wait this long for a new position, and for changed levels.
_POSITION_WAITS = (0.0, 0.15, 0.3, 0.6, 1.2, 2.4)
_LEVEL_WAITS = (0.0, 0.1, 0.3, 0.6, 1.0)
_EXIT_REASONS = {4: "its stop loss", 5: "its target", 6: "a stop-out of the account"}  # DEAL_REASON_SL, _TP and _SO


def find_fill(
    mt5: Any, *, order: Optional[int], deal: Optional[int], symbol: str, side: str, magic: Optional[int], since: float,
    volume: Optional[float], netting: bool = False,
) -> tuple[Any, Optional[int], Dict[str, Any]]:
    """Find the position of a fill, with its ticket and how it was identified.

    ``volume`` is what a netting position has to have by now, see there. On a hedging account the number of the order names
    the position for certain. It can be smaller than the fill, because another program can close a part at once.
    """
    if netting:
        return _netting_position(mt5, symbol, side, volume)
    if order is None and deal is None:
        return None, None, {"matched": False, "rejected_reason": "missing_execution_identity"}
    try:
        position_id = _position_id(mt5, order=order, deal=deal, symbol=symbol, side=side, since=since)
    except ValueError as exc:
        return None, None, {"matched": False, "rejected_reason": str(exc)}
    # MT5 normally uses the opening order number as position identifier. A deal
    # number can only match an explicit deal field, never a position ticket.
    position, ticket, how = _resolve_fill_identity(
        mt5, position_id=position_id, order=order, deal=deal, symbol=symbol, side=side, magic=magic,
    )
    if position is not None:
        how["position_volume"] = validation._safe_float_attr(position, "volume")
    return position, ticket, {**how, "matched": position is not None and ticket is not None}


_MT5_TICKET_FIELDS = (
    "ticket",
    "identifier",
    "position_id",
    "position",
    "order",
    "deal",
)


def _ticket_fields(obj: Any) -> Dict[str, int]:
    """Return valid values from the standard MT5 ticket fields."""
    out: Dict[str, int] = {}
    for field in _MT5_TICKET_FIELDS:
        ticket = validation._safe_int_ticket(getattr(obj, field, None))
        if ticket is not None:
            out[field] = ticket
    return out


def _resolve_fill_identity(
    mt5: Any, *, position_id: Optional[int], order: Optional[int], deal: Optional[int],
    symbol: str, side: str, magic: Optional[int],
) -> Tuple[Optional[Any], Optional[int], Dict[str, Any]]:
    """Require one open position consistent with the fill, even on a symbol-wide lookup."""
    candidate = position_id or order
    diag = {"method": "fill_identity", "position_id": position_id, "magic_filter": magic}

    def matches(row: Any) -> bool:
        fields = _ticket_fields(row)
        if "ticket" not in fields or getattr(row, "symbol", None) != symbol:
            return False
        if validation._resolve_position_side(row, mt5) != side:
            return False
        if magic is not None and validation._safe_int_magic(getattr(row, "magic", None)) != magic:
            return False
        if any(
            supplied is not None and name in fields and fields[name] != supplied
            for name, supplied in (("order", order), ("deal", deal))
        ):
            return False
        identifiers = {fields[k] for k in ("identifier", "position_id", "position") if k in fields}
        if position_id is not None:
            return identifiers == {position_id} if identifiers else fields["ticket"] == position_id
        if deal is not None and fields.get("deal") == deal:
            return True
        return order is not None and (fields.get("order") == order or (
            identifiers == {order} if identifiers else fields["ticket"] == order
        ))

    queries = [{"ticket": candidate}] if candidate else []
    queries.append({"symbol": symbol})
    for query in queries:
        try:
            rows = mt5.positions_get(**query)
        except Exception:
            continue
        selected = [row for row in rows if matches(row)] if isinstance(rows, (list, tuple)) else []
        if len(selected) > 1:
            return None, None, {**diag, "rejected_reason": "ambiguous_fill_position"}
        if selected:
            return selected[0], validation._safe_int_ticket(selected[0].ticket), diag
    return None, None, diag


def _netting_position(
    mt5: Any, symbol: str, side: str, volume: Optional[float],
) -> tuple[Any, Optional[int], Dict[str, Any]]:
    """Symbol and side identify the position, because a netting account has only one per symbol.

    It matches if it has the volume that the fill leaves. Otherwise the list is from before the fill, or somebody else has
    traded the symbol, too. If that is known already, ``volume`` is None, and the position counts as it is.
    """
    for row in mt5.positions_get(symbol=symbol) or ():
        if getattr(row, "symbol", None) == symbol and validation._resolve_position_side(row, mt5) == side:
            ticket, held = validation._safe_int_ticket(row.ticket), validation._safe_float_attr(row, "volume")
            matched = ticket is not None and (volume is None or math.isclose(held, volume, abs_tol=1e-8))
            return row, ticket, {"method": "netting_position", "position_volume": held, "matched": matched}
    return None, None, {"method": "netting_position", "matched": not volume}


def _position_id(
    mt5: Any, *, order: Optional[int], deal: Optional[int], symbol: str, side: str, since: float,
) -> Optional[int]:
    """Return the originating position ID, or reject conflicting execution evidence."""
    position_ids: set[int] = set()
    for row in deals_of(recent_deals(mt5, since), order=order, deal=deal):
        if (
            (order is not None and hasattr(row, "order") and validation._safe_int_ticket(row.order) != order)
            or getattr(row, "symbol", symbol) != symbol
            or (hasattr(row, "entry") and deal_entry_action(row.entry) != "open")
            or (hasattr(row, "type") and trade_direction(row.type) != side)
        ):
            raise ValueError("conflicting_fill_history")
        for field in ("position_id", "position"):
            raw = getattr(row, field, None)
            if raw is not None:
                position_id = validation._safe_int_ticket(raw)
                if position_id is None:
                    raise ValueError("invalid_fill_position_id")
                position_ids.add(position_id)
    if len(position_ids) > 1:
        raise ValueError("conflicting_fill_position_ids")
    return next(iter(position_ids), None)


def protect_fill(
    mt5: Any, *, stop_loss: Optional[float], take_profit: Optional[float], symbol_info: Any, order: Optional[int],
    deal: Optional[int], since: float, volume: Optional[float], netting: bool = False, **fill: Any,
) -> Dict[str, Any]:
    """Find the position of a fill, and make sure that it has the levels of its order.

    Brokers normally set them with the fill. If they are missing, they are set in a request of their own. The status is
    applied, failed, unverified, not_requested for an order without levels, or closed if the position has already ended.
    ``volume`` is what the position has right after the fill.
    """
    wanted = {name: level for name, level in (("sl", stop_loss), ("tp", take_profit)) if level is not None}
    result: Dict[str, Any] = {"status": "unverified" if wanted else "not_requested", "requested": wanted}
    out: Dict[str, Any] = {"position_ticket": None, "sl_tp_result": result}
    position, how = None, {}
    for attempt, wait in enumerate(_POSITION_WAITS, 1):
        if wait:
            _stdlib_time.sleep(wait)
        position, out["position_ticket"], how = find_fill(
            mt5, order=order, deal=deal, since=since, volume=volume, netting=netting, **fill,
        )
        how["attempts"] = attempt
        out["position_ticket_resolution"] = how
        if how["matched"] or how.get("rejected_reason"):
            break
        if _note_exit(mt5, out, order, deal, since, volume):
            return out
    if position is None:
        if wanted:
            result["error"] = "The position of this order could not be found, so its levels are not verified."
        return _finish(out)
    ticket = out["position_ticket"]
    if _compare(result, position, symbol_info):
        return _finish(out)

    current = dict(zip(("sl", "tp"), validation._position_protection_levels(position)))
    request = {
        "action": mt5.TRADE_ACTION_SLTP, "symbol": position.symbol, "position": ticket,
        **{name: float(wanted.get(name) or current[name] or 0.0) for name in ("sl", "tp")},
    }
    magic = validation._safe_int_magic(getattr(position, "magic", None))
    if magic is not None:
        request["magic"] = magic
    reply, error = _set_levels(mt5, request, result)
    retcode = getattr(reply, "retcode", None)
    done = validation._trade_execution_status(mt5, retcode) == "complete" or retcode == validation._safe_int_attr(
        mt5, "TRADE_RETCODE_NO_CHANGES", 10025,
    )
    refused = reply is not None and not done and not (
        validation._ambiguous_trade_retcode(mt5, retcode) or validation._retcode_is_accepted(mt5, retcode)
    )

    # The broker has the request, or may have it. The levels decide, not the reply. After a refusal, one look tells
    # whether the position is still there.
    for wait in _LEVEL_WAITS[:1] if refused else _LEVEL_WAITS:
        if wait:
            _stdlib_time.sleep(wait)
        try:
            position = validation._exact_ticket_row(mt5.positions_get(ticket=ticket), ticket)
        except Exception as exc:
            logger.warning("SL/TP verification failed for ticket %s: %s", ticket, exc)
            position = None
        if position is None:
            if _note_exit(mt5, out, order, deal, since, volume):
                return out
            continue
        if not netting:
            how["position_volume"] = validation._safe_float_attr(position, "volume")
        if _compare(result, position, symbol_info):
            return _finish(out)
    if refused:
        reason = refusal_reason(retcode, getattr(reply, "comment", None))
        result.update(status="failed", error=f"The broker refused the levels: {reason}.")
    elif position is None:
        result.update(
            status="unverified", verification_failed=True, error="The position could not be read after its levels were set.",
        )
    else:
        said = "accepted the levels, but" if done else f"did not confirm the levels{f' ({error})' if error else ''}, and"
        result.update(status="failed", error=f"The broker {said} the position does not show them.")
    return _finish(out)


def _set_levels(mt5: Any, request: Dict[str, Any], result: Dict[str, Any]) -> tuple[Any, Any]:
    again = {
        validation._safe_int_attr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
        validation._safe_int_attr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
    }
    reply = error = None
    for attempt in range(1, 6):
        if attempt > 1:
            _stdlib_time.sleep(0.35)
        reply, error = send_order_once(mt5, request)
        result.update(attempts=attempt, last_retcode=getattr(reply, "retcode", None))
        if getattr(reply, "retcode", None) not in again:
            break
    return reply, error


def _compare(result: Dict[str, Any], position: Any, symbol_info: Any) -> bool:
    """Note the levels that the position has. A broker may adjust them a little, but must not leave one out."""
    has = dict(zip(("sl", "tp"), validation._position_protection_levels(position)))
    applied = {name: level for name, level in has.items() if level is not None}
    result["applied"] = applied
    if not result["requested"].keys() <= applied.keys():
        return False
    tolerance = validation._protection_level_tolerance(point=validation._safe_float_attr(symbol_info, "point") or 0.0)
    adjusted = {
        name: {"requested": level, "applied": applied[name]}
        for name, level in result["requested"].items() if abs(level - applied[name]) > tolerance
    }
    if result["requested"]:
        result["status"] = "applied"
    if adjusted:
        result.update(broker_adjusted=True, adjustment=adjusted)
    return True


def _note_exit(
    mt5: Any, out: Dict[str, Any], order: Optional[int], deal: Optional[int], since: float, volume: Optional[float],
) -> bool:
    """A stop can be hit right after the fill. Then the position is gone, and nothing is wrong.

    It is gone only if the later deals have closed all of its ``volume``. Another program may have closed a part.
    """
    rows = recent_deals(mt5, since)
    own = next((getattr(row, "position_id", None) for row in deals_of(rows, order=order, deal=deal)), None)
    number = validation._safe_int_ticket(own) or order
    exits = [
        row for row in rows
        if number is not None
        and validation._safe_int_ticket(getattr(row, "position_id", None)) == number
        and deal_entry_action(getattr(row, "entry", None)) in ("close", "close_by")
        and (validation._safe_int_ticket(getattr(row, "ticket", None)) or 0) > (deal or 0)
    ]
    closed = round(math.fsum(validation._safe_float_attr(row, "volume") for row in exits), 8)
    if not closed or closed < (volume or 0.0) - 1e-8:
        return False
    last = exits[-1]
    out["sl_tp_result"]["status"] = "closed"
    out["protection_status"] = "position_closed_already"
    out["exit"] = {
        "price": round(math.fsum(row.price * row.volume for row in exits) / closed, 10), "deal": last.ticket,
        "profit": round(math.fsum(validation._safe_float_attr(row, "profit") for row in exits), 8),
        "reason": _EXIT_REASONS.get(getattr(last, "reason", None), "another request"),
    }
    return True


def _finish(out: Dict[str, Any]) -> Dict[str, Any]:
    out["sl_tp_result"] = {name: value for name, value in out["sl_tp_result"].items() if value not in (None, {})}
    status = {
        "applied": "protected", "failed": "unprotected_position", "unverified": "protection_unverified",
    }.get(out["sl_tp_result"]["status"])
    if status:
        out["protection_status"] = status
    return out
