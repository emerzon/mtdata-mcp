"""Shared completed-bar signal and next-open execution rules."""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


class MissingFillPrice(ValueError):
    """A required historical fill cannot be priced."""

    def __init__(self, field: str, index: int):
        super().__init__(f"Missing or invalid {field} price for execution at bar {index}.")
        self.field = field
        self.index = index


@dataclass(frozen=True)
class ReversalTrade:
    direction: int
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    exit_reason: str


def reversal_trades(
    signals: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    *,
    start_signal_idx: int = 0,
    max_hold_bars: Optional[int] = None,
) -> list[ReversalTrade]:
    """Execute state changes at the next open and liquidate at the final close."""
    trades = []
    direction = blocked = 0
    entry_idx = 0
    entry_price = 0.0
    for idx in range(start_signal_idx + 1, len(closes)):
        signal = signals[idx - 1]
        desired = int(np.sign(signal)) if math.isfinite(signal) else 0
        if blocked and desired == blocked:
            continue
        blocked = 0
        if desired == direction:
            if not direction or max_hold_bars is None or idx - entry_idx < max_hold_bars:
                continue
            # A timed exit cannot reopen until the signal changes.
            blocked = direction
            desired = 0

        price = float(opens[idx])
        if not math.isfinite(price) or price <= 0:
            raise MissingFillPrice("open", idx)
        if direction:
            reason = "max_hold" if blocked else "signal_reversal" if desired else "signal_flat"
            trades.append(ReversalTrade(direction, entry_idx, idx, entry_price, price, reason))
        direction = desired
        entry_idx, entry_price = idx, price

    if direction:
        price = float(closes[-1])
        if not math.isfinite(price) or price <= 0:
            raise MissingFillPrice("close", len(closes) - 1)
        trades.append(ReversalTrade(direction, entry_idx, len(closes) - 1, entry_price, price, "end_of_data"))
    return trades
