"""Deal P&L and volume-weighted costs for chronological trading history."""

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable

from .coercion import coerce_finite_float
from .mt5_enums import mt5_enum_code

DEAL_MONEY_FIELDS = ("profit", "commission", "swap", "fee")
# MetaTrader's numbers for deals that are no trades, but a part of what trading costs or brings. Deposits, credits,
# corrections, and bonuses are none.
_CHARGES = {
    4: "charge", **dict.fromkeys(range(7, 12), "commission"), 12: "interest", 15: "dividend", 16: "dividend", 17: "tax",
}


def normalize_deal_money(row: dict[str, Any]) -> None:
    """Record malformed observations before pandas merges NaN and absent fields."""
    invalid = []
    for field in DEAL_MONEY_FIELDS:
        raw = row.get(field)
        if raw is None:
            continue
        value = None if isinstance(raw, bool) else coerce_finite_float(raw)
        row[field] = value
        if value is None:
            invalid.append(field)
    if invalid:
        row["invalid_money_fields"] = invalid


def deal_net_pnl(row: dict[str, Any], *, require_profit: bool) -> float | None:
    """Account for reported costs without manufacturing profit for an exit."""
    if row.get("invalid_money_fields") or (require_profit and row.get("profit") is None):
        return None
    values = []
    for field in DEAL_MONEY_FIELDS:
        raw = row.get(field)
        if raw is None:
            continue
        value = None if isinstance(raw, bool) else coerce_finite_float(raw)
        if value is None:
            return None
        values.append(value)
    try:
        return math.fsum(values) if values else None
    except OverflowError:
        return None


def brought(deals: list[dict[str, Any]]) -> dict[str, float | None]:
    """The average price of closing deals, and what they have brought together. None for what a deal does not say."""
    def total(values: Iterable[Any]) -> float | None:
        numbers = [coerce_finite_float(value) for value in values]
        return None if None in numbers else round(math.fsum(numbers), 2)

    return {
        "price": average_price((deal.get("volume") or 0.0, deal["price"]) for deal in deals if deal.get("price")),
        **{name: total(deal.get(name) for deal in deals) for name in DEAL_MONEY_FIELDS},
        "net_pnl": total(deal_net_pnl(deal, require_profit=True) for deal in deals),
    }


def average_price(fills: Iterable[tuple[float, float]]) -> float | None:
    """The price of several fills, each with its volume."""
    fills = list(fills)
    lots = sum(volume for volume, _price in fills)
    return float(f"{sum(volume * price for volume, price in fills) / lots:.12g}") if lots else None


def account_charges(deals: Iterable[Any], *, digits: int) -> dict[str, float]:
    """What the broker booked for the whole account in deals of their own, by kind."""
    charges: dict[str, float] = {}
    for deal in deals:
        kind = _CHARGES.get(mt5_enum_code(getattr(deal, "type", None)))
        if kind:
            money = {name: getattr(deal, name, None) for name in DEAL_MONEY_FIELDS}
            charges[kind] = charges.get(kind, 0.0) + (deal_net_pnl(money, require_profit=False) or 0.0)
    return {kind: round(amount, digits) for kind, amount in charges.items()}


@dataclass
class EntryCostPool:
    """Keep only the open quantity and its unallocated commission and fees. ``digits`` are those of the account's money."""

    digits: int = 2
    volume: Decimal = Decimal(0)
    commission: Decimal = Decimal(0)
    fee: Decimal = Decimal(0)
    complete: bool = True

    def add(self, volume: Any, commission: Any, fee: Any) -> None:
        size = coerce_finite_float(volume)
        charge = coerce_finite_float(commission)
        expense = coerce_finite_float(fee)
        if (
            size is None or size <= 0
            or (charge is None and expense is None)
            or (commission is not None and charge is None)
            or (fee is not None and expense is None)
        ):
            self.complete = False
            return
        self.volume += Decimal(str(size))
        self.commission += Decimal(str(charge or 0))
        self.fee += Decimal(str(expense or 0))

    def take(self, volume: Any) -> tuple[float, float] | None:
        size = coerce_finite_float(volume)
        if not self.complete or size is None or size <= 0 or Decimal(str(size)) > self.volume:
            self.complete = False
            return None
        quantity = Decimal(str(size))
        ratio = quantity / self.volume
        commission = round(self.commission * ratio, self.digits)
        fee = round(self.fee * ratio, self.digits)
        self.volume -= quantity
        self.commission -= commission
        self.fee -= fee
        return float(commission), float(fee)
