"""What became of an order that got no clear answer. This only reads; nothing is ever sent again."""

from __future__ import annotations

import time as _stdlib_time
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from ...utils.mt5 import broker_now
from ...utils.mt5_enums import trade_direction
from ...utils.utils import _utc_epoch_seconds
from . import validation

# Deals and positions usually follow within a second. After about 4 seconds, whoever sent the order has to look.
_WAITS = (0.0, 0.25, 0.5, 1.0, 2.0)
_CLOCK_TOLERANCE_SECONDS = 2.0


def look_up_order(
    mt5: Any, request: Dict[str, Any], *, sent_at: float, order: Optional[int] = None, tagged: bool = False,
) -> tuple[Any, Optional[str]]:
    """Find an order in the deals, positions and pending orders. Return it like a reply of the broker, and how it was found.

    With the number of the order, or mtdata's own mark in the comment, the match is certain. Otherwise symbol, side,
    magic number, comment and time have to agree.
    """
    how = (
        "its order number" if order else "its mark in the comment" if tagged
        else "symbol, side, magic number, comment and time"
    )
    for wait in _WAITS:
        if wait:
            _stdlib_time.sleep(wait)
        found = _find_deals(mt5, request, sent_at, order) or _find_position(mt5, request, sent_at, order)
        if found is None and request["action"] == mt5.TRADE_ACTION_PENDING:
            found = _find_waiting(mt5, request, sent_at, order)
        if found is not None:
            return found, how
    return None, None


def recent_deals(mt5: Any, since: float) -> List[Any]:
    now = broker_now()
    start = min(since, _utc_epoch_seconds(now)) - 30
    try:
        rows = mt5.history_deals_get(start, _utc_epoch_seconds(now + timedelta(seconds=5)))
    except Exception:
        rows = None
    return list(rows) if isinstance(rows, (list, tuple)) else []


def _is_from_request(row: Any, request: Dict[str, Any], sent_at: float, time_fields: tuple[str, ...]) -> bool:
    return (
        getattr(row, "symbol", None) == request["symbol"]
        and validation._safe_int_magic(getattr(row, "magic", None)) == request["magic"]
        and str(getattr(row, "comment", "") or "") == request["comment"]
        and validation._time_sort_key(row, time_fields) >= sent_at - _CLOCK_TOLERANCE_SECONDS
    )


def _find_deals(mt5: Any, request: Dict[str, Any], sent_at: float, order: Optional[int]) -> Any:
    """An order can be filled in several deals."""
    side = "SELL" if request["type"] % 2 else "BUY"
    deals = [
        row for row in recent_deals(mt5, sent_at) if trade_direction(getattr(row, "type", None)) == side and (
            validation._safe_int_ticket(getattr(row, "order", None)) == order if order
            else _is_from_request(row, request, sent_at, ("time_msc", "time"))
        )
    ]
    volume = round(sum(validation._safe_float_attr(row, "volume") for row in deals), 8)
    if not volume:
        return None
    price = sum(row.price * row.volume for row in deals) / volume
    return _reply(
        mt5, order=deals[-1].order, deal=deals[-1].ticket, volume=volume, price=round(price, 10),
        requested=request["volume"],
    )


def _find_position(mt5: Any, request: Dict[str, Any], sent_at: float, order: Optional[int]) -> Any:
    side = "SELL" if request["type"] % 2 else "BUY"
    for row in mt5.positions_get(symbol=request["symbol"]) or ():
        same = (
            validation._safe_int_ticket(getattr(row, "identifier", None)) == order if order
            else _is_from_request(row, request, sent_at, ("time_msc", "time"))
        )
        if same and validation._resolve_position_side(row, mt5) == side:
            return _reply(
                mt5, order=order or row.ticket, volume=row.volume, price=row.price_open, requested=request["volume"],
            )
    return None


def _find_waiting(mt5: Any, request: Dict[str, Any], sent_at: float, order: Optional[int]) -> Any:
    for row in mt5.orders_get(symbol=request["symbol"]) or ():
        if row.ticket == order if order else (
            row.type == request["type"] and _is_from_request(row, request, sent_at, ("time_setup_msc", "time_setup"))
        ):
            return _reply(mt5, order=row.ticket, volume=request["volume"], requested=request["volume"])
    return None


def _reply(mt5: Any, *, order: Any, volume: float, requested: float, deal: int = 0, price: float = 0.0) -> Any:
    partial = volume + 1e-9 < requested
    return SimpleNamespace(
        retcode=mt5.TRADE_RETCODE_DONE_PARTIAL if partial else mt5.TRADE_RETCODE_DONE, order=order, deal=deal,
        volume=volume, price=price, bid=0.0, ask=0.0, comment="", request_id=0,
    )
