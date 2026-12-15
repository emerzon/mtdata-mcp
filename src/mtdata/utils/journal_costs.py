"""Volume-weighted entry costs for a position's chronological deal history."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .coercion import coerce_finite_float


@dataclass
class EntryCostPool:
    """Keep only the open quantity and its unallocated commission and fees."""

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
        commission = round(self.commission * ratio, 2)
        fee = round(self.fee * ratio, 2)
        self.volume -= quantity
        self.commission -= commission
        self.fee -= fee
        return float(commission), float(fee)
