"""MT5 history gateway for candles and ticks."""

from .candles import (
    NoHistory,
    fetch_candles,
    fetch_history_frame,
    history_with_warmup,
    too_many_bars,
)
from .ticks import fetch_first_quotes, fetch_tick_frame, fetch_ticks

__all__ = [
    "NoHistory",
    "fetch_candles",
    "fetch_first_quotes",
    "fetch_history_frame",
    "fetch_tick_frame",
    "fetch_ticks",
    "history_with_warmup",
    "too_many_bars",
]
