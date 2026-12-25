"""What MetaTrader says has changed with a tick."""

from __future__ import annotations

from enum import IntFlag
from typing import Any

from .coercion import exact_integer


class TickFlag(IntFlag):
    BID = 2
    ASK = 4
    LAST = 8
    VOLUME = 16
    BUY = 32
    SELL = 64


QUOTE_FLAGS = int(TickFlag.BID | TickFlag.ASK)
# A quote repeats the price and the volume of the last trade. These flags tell that there was a new one.
TRADE_FLAGS = int(TickFlag.LAST | TickFlag.VOLUME | TickFlag.BUY | TickFlag.SELL)


def tick_flag_bits(flags: Any) -> int:
    """Read the MqlTick unsigned 32-bit mask; malformed fields prove no update."""
    try:
        value = exact_integer(flags)
    except ValueError:
        return 0
    return value if 0 <= value < 2**32 else 0


def tick_flag_names(flags: int) -> list[str]:
    """Name the flags of a tick, such as bid and ask. A later version of MetaTrader may send others."""
    names = [flag.name.lower() for flag in TickFlag if flags & flag]
    unknown = flags & ~(QUOTE_FLAGS | TRADE_FLAGS)
    return names + [f"unknown_{1 << bit}" for bit in range(unknown.bit_length()) if unknown >> bit & 1]
