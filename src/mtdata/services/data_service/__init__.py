"""MT5 history gateway for candles and ticks."""

from .candles import (
    NoHistory,
    RunningBar,
    fetch_candles,
    fetch_history_frame,
    history_with_warmup,
    note_late_start,
    too_many_bars,
)
from .ticks import (
    TicksUnavailable,
    empty_tick_frame,
    fetch_first_quotes,
    fetch_tick_frame,
    fetch_ticks,
    newest_ticks,
    read_ticks,
    tick_array,
    without_repeated_quotes,
)

__all__ = [
    "NoHistory",
    "RunningBar",
    "TicksUnavailable",
    "empty_tick_frame",
    "fetch_candles",
    "fetch_first_quotes",
    "fetch_history_frame",
    "fetch_tick_frame",
    "fetch_ticks",
    "history_with_warmup",
    "note_late_start",
    "newest_ticks",
    "read_ticks",
    "tick_array",
    "too_many_bars",
    "without_repeated_quotes",
]
