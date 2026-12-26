"""What became of an order that got no clear answer. This only reads; nothing is ever sent again."""

from __future__ import annotations

import math
import time as _stdlib_time
from datetime import timedelta
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, Collection, Dict, List, Optional

from ...utils.mt5 import broker_now, broker_now_epoch
from ...utils.mt5_enums import deal_entry_action, trade_direction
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
    mt5: Any, request: Dict[str, Any], *, sent_at: float, netting: bool, order: Optional[int] = None,
    known: Optional[Collection[Optional[int]]] = None, not_before: Optional[float] = None, seconds: float = math.inf,
    own_levels: Optional[Dict[str, float]] = None,
) -> tuple[Any, Optional[str]]:
    """Find an order in the deals, positions and pending orders. Return it like a reply of the broker, and how it was found.

    It looks for up to 4 seconds, or for so many ``seconds``. With 0, one look has to do.

    With the number of the order, or mtdata's own mark in the comment, the match is certain. Without a mark it has to be the
    only order that is not among the ``known`` ones from before, or was not placed before a time, and all that was asked for
    has to agree. Another copy of the same program can use the same comment and magic number. An order that closes a part of
    a position even has to carry the comment of that. Only if the account is not ``netting``, its deal tells it apart.

    ``own_levels`` are the stop and target that the order asks for itself, if ``request`` has been made again later. It has
    those of the netting position of today then, which an order takes over if it adds to one, but not if it has opened it.
    """
    how = (
        "its order number" if order else "its mark in the comment" if known is None
        else "its symbol, side, magic number, comment, volume and prices"
    )
    found = None
    for wait, waited in zip(_WAITS, accumulate(_WAITS)):
        if waited > seconds:
            break
        if wait:
            _stdlib_time.sleep(wait)
        found = _find(mt5, request, sent_at, netting, order, known, not_before, own_levels) or found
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


def deal_of_fill(mt5: Any, *, order: Optional[int], deal: Optional[int], since: float) -> Any:
    """The deal of an order that the broker has filled. The history can show it a little later than the reply."""
    for wait in _WAITS:
        if wait:
            _stdlib_time.sleep(wait)
        if found := deals_of(recent_deals(mt5, since), order=order, deal=deal):
            return found[0]
    return None


def _order_number(row: Any) -> Optional[int]:
    """The order that a deal belongs to, that has opened a position, or that is waiting."""
    fields = ("order", "identifier", "ticket")
    return validation._safe_int_ticket(next((getattr(row, name) for name in fields if hasattr(row, name)), None))


def _find(
    mt5: Any, request: Dict[str, Any], sent_at: float, netting: bool, order: Optional[int],
    known: Optional[Collection[Optional[int]]], not_before: Optional[float], own_levels: Optional[Dict[str, float]],
) -> Any:
    side = "SELL" if request["type"] % 2 else "BUY"
    not_its_own = () if netting else ("close", "close_by")  # On a hedging account, each order opens a position.

    def is_from_request(row: Any) -> bool:
        number = _order_number(row)
        if order:
            return number == order
        return (
            number not in (known or ())
            and getattr(row, "symbol", None) == request["symbol"]
            and validation._safe_int_magic(getattr(row, "magic", None)) == request["magic"]
            and str(getattr(row, "comment", "") or "") == request["comment"]
            and (known is None or _is_same_order(mt5, request, row, number, not_before, own_levels))
        )

    def from_request(rows: Any) -> List[Any]:
        """The rows of the order. If several orders fit, nobody knows which one it is."""
        fitting = [row for row in rows if is_from_request(row)]
        return fitting if len({_order_number(row) for row in fitting}) == 1 else []

    if request["action"] == mt5.TRADE_ACTION_PENDING:
        for row in from_request(mt5.orders_get(symbol=request["symbol"]) or ()):
            return _reply(mt5, request, order=row.ticket, volume=request["volume"])
    deals = from_request(
        row for row in recent_deals(mt5, sent_at)
        if trade_direction(getattr(row, "type", None)) == side
        and deal_entry_action(getattr(row, "entry", None)) not in not_its_own
    )
    volume = round(sum(validation._safe_float_attr(row, "volume") for row in deals), 8)
    if volume:
        price = round(sum(row.price * row.volume for row in deals) / volume, 10)
        return _reply(
            mt5, request, order=deals[-1].order, deal=deals[-1].ticket, volume=volume, price=price, filled=True,
            position=getattr(deals[-1], "position_id", None),
        )
    held = [
        row for row in mt5.positions_get(symbol=request["symbol"]) or ()
        if validation._resolve_position_side(row, mt5) == side
    ]
    for row in from_request(held):
        return _reply(
            mt5, request, order=order or row.ticket, volume=row.volume, price=row.price_open, filled=True, position=row.ticket,
        )
    return None


def _is_same_order(
    mt5: Any, request: Dict[str, Any], row: Any, number: Optional[int], not_before: Optional[float],
    own_levels: Optional[Dict[str, float]],
) -> bool:
    """Compare volume and prices. A deal and a position do not have those of their order, but the history does."""
    order = row if hasattr(row, "volume_initial") else next(iter(mt5.history_orders_get(ticket=number) or ()), None)
    if order is None or not_before and validation._time_sort_key(order, ("time_setup_msc", "time_setup")) < not_before:
        return False
    has_opened = own_levels is not None and validation._safe_int_ticket(getattr(order, "position_id", None)) == number
    levels = own_levels if has_opened else request
    asked = {"volume_initial": request["volume"], "sl": levels.get("sl"), "tp": levels.get("tp")}
    if request["action"] == mt5.TRADE_ACTION_PENDING:
        # A program that places several orders gives them different prices. Once the trigger of a stop limit order is
        # reached, it is a limit order at its second price.
        entries = {request["type"]: request["price"], request["type"] - 4: request.get("stoplimit")}
        asked["price_open"] = entries.get(order.type) or math.nan
    return all(
        math.isclose(validation._safe_float_attr(order, name), value or 0.0, abs_tol=1e-9) for name, value in asked.items()
    )


def _reply(
    mt5: Any, request: Dict[str, Any], *, order: Any, volume: float, deal: int = 0, price: float = 0.0, filled: bool = False,
    position: Optional[int] = None,
) -> Any:
    partial = volume + 1e-9 < request["volume"]
    return SimpleNamespace(
        retcode=mt5.TRADE_RETCODE_DONE_PARTIAL if partial else mt5.TRADE_RETCODE_DONE, order=order, deal=deal,
        volume=volume, price=price, bid=0.0, ask=0.0, comment="", request_id=0, filled=filled, position=position,
    )
