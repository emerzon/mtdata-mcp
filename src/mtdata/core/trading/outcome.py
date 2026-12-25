"""What became of an order that got no clear answer. This only reads; nothing is ever sent again."""

from __future__ import annotations

import time as _stdlib_time
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Collection, Dict, List, Optional

from ...utils.mt5 import broker_now, broker_now_epoch
from ...utils.mt5_enums import trade_direction
from ...utils.utils import _utc_epoch_seconds
from . import validation

# Deals and positions usually follow within a second. After about 4 seconds, whoever sent the order has to look.
_WAITS = (0.0, 0.25, 0.5, 1.0, 2.0)


def order_numbers(mt5: Any, symbol: str) -> set[Optional[int]]:
    """The numbers of the orders behind the deals of the last seconds, the positions and the pending orders of a symbol."""
    return {
        _order_number(row) for row in (
            *recent_deals(mt5, broker_now_epoch()), *(mt5.positions_get(symbol=symbol) or ()),
            *(mt5.orders_get(symbol=symbol) or ()),
        )
    }


def look_up_order(
    mt5: Any, request: Dict[str, Any], *, sent_at: float, order: Optional[int] = None,
    known: Optional[Collection[Optional[int]]] = None,
) -> tuple[Any, Optional[str]]:
    """Find an order in the deals, positions and pending orders. Return it like a reply of the broker, and how it was found.

    With the number of the order, or mtdata's own mark in the comment, the match is certain. Without a mark it has to be an
    order that is not among the ``known`` ones from before, and symbol, side, magic number and comment have to agree.
    """
    how = (
        "its order number" if order else "its mark in the comment" if known is None
        else "symbol, side, magic number and comment"
    )
    found = None
    for wait in _WAITS:
        if wait:
            _stdlib_time.sleep(wait)
        found = _find(mt5, request, sent_at, order, known or ()) or found
        if found is not None and found.retcode == mt5.TRADE_RETCODE_DONE:
            break  # As long as only a part is filled, the rest can follow in another deal.
    return found, how if found is not None else None


def recent_deals(mt5: Any, since: float) -> List[Any]:
    now = broker_now()
    start = min(since, _utc_epoch_seconds(now)) - 30
    try:
        rows = mt5.history_deals_get(start, _utc_epoch_seconds(now + timedelta(seconds=5)))
    except Exception:
        rows = None
    return list(rows) if isinstance(rows, (list, tuple)) else []


def deals_of(rows: List[Any], *, order: Optional[int], deal: Optional[int]) -> List[Any]:
    """The deal with this number, or all deals of an order if the reply of the broker has named no deal."""
    name, number = ("order", order) if deal is None else ("ticket", deal)
    return [row for row in rows if number and validation._safe_int_ticket(getattr(row, name, None)) == number]


def _order_number(row: Any) -> Optional[int]:
    """The order that a deal belongs to, that has opened a position, or that is waiting."""
    fields = ("order", "identifier", "ticket")
    return validation._safe_int_ticket(next((getattr(row, name) for name in fields if hasattr(row, name)), None))


def _find(
    mt5: Any, request: Dict[str, Any], sent_at: float, order: Optional[int], known: Collection[Optional[int]],
) -> Any:
    side = "SELL" if request["type"] % 2 else "BUY"

    def is_from_request(row: Any) -> bool:
        number = _order_number(row)
        if order:
            return number == order
        return (
            number not in known
            and getattr(row, "symbol", None) == request["symbol"]
            and validation._safe_int_magic(getattr(row, "magic", None)) == request["magic"]
            and str(getattr(row, "comment", "") or "") == request["comment"]
        )

    if request["action"] == mt5.TRADE_ACTION_PENDING:
        for row in mt5.orders_get(symbol=request["symbol"]) or ():
            if row.type == request["type"] and is_from_request(row):
                return _reply(mt5, request, order=row.ticket, volume=request["volume"])
    deals = [
        row for row in recent_deals(mt5, sent_at)
        if trade_direction(getattr(row, "type", None)) == side and is_from_request(row)
    ]
    volume = round(sum(validation._safe_float_attr(row, "volume") for row in deals), 8)
    if volume:
        price = round(sum(row.price * row.volume for row in deals) / volume, 10)
        return _reply(mt5, request, order=deals[-1].order, deal=deals[-1].ticket, volume=volume, price=price, filled=True)
    for row in mt5.positions_get(symbol=request["symbol"]) or ():
        if validation._resolve_position_side(row, mt5) == side and is_from_request(row):
            return _reply(mt5, request, order=order or row.ticket, volume=row.volume, price=row.price_open, filled=True)
    return None


def _reply(
    mt5: Any, request: Dict[str, Any], *, order: Any, volume: float, deal: int = 0, price: float = 0.0, filled: bool = False,
) -> Any:
    partial = volume + 1e-9 < request["volume"]
    return SimpleNamespace(
        retcode=mt5.TRADE_RETCODE_DONE_PARTIAL if partial else mt5.TRADE_RETCODE_DONE, order=order, deal=deal,
        volume=volume, price=price, bid=0.0, ask=0.0, comment="", request_id=0, filled=filled,
    )
