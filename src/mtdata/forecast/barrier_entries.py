"""Research entries, kept separate from live reference prices."""

from typing import Any

from .requests import BarrierEntry


def assumed_quotes(entry: dict[str, Any], direction: str) -> tuple[float, float]:
    order = BarrierEntry.model_validate(entry)
    exit_price = order.price + (-order.spread if direction == "long" else order.spread)
    if exit_price <= 0:
        raise ValueError("Spread exceeds assumed entry.")
    return order.price, exit_price
