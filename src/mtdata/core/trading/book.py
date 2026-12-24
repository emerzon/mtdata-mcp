"""Reading what is open and waiting. A list that could not be read must never pass for an empty one."""

from __future__ import annotations

import time as _stdlib_time
from typing import Any, Dict, List

from . import validation


class BookUnavailable(RuntimeError):
    """The terminal did not hand out its positions or orders. ``answer`` is what the tool answers then."""

    def __init__(self, answer: Dict[str, Any]) -> None:
        super().__init__(answer["error"])
        self.answer = answer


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
            for row in rows:
                if validation._safe_int_ticket(getattr(row, name, None)) == ticket:
                    return row
    return None
