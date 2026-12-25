"""Past prices for the made-up broker, and the tools that judge the risk of its positions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Sequence

import numpy as np

from tests._terminal import SECONDS, Terminal, utc

CODES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 16385, "H4": 16388, "D1": 16408}


def index_hours(weekday: int, hour: int) -> bool:
    """Closed for an hour each night and on weekends. Hours are those of the broker, as below."""
    return weekday < 5 and hour >= 1


def stock_hours(weekday: int, hour: int) -> bool:
    """A US stock, on the clock of a broker that follows New York."""
    return weekday < 5 and 16 <= hour < 23


def forex_hours(weekday: int, _hour: int) -> bool:
    return weekday < 5


def all_hours(_weekday: int, _hour: int) -> bool:
    return True


def add_prices(
    terminal: Terminal, name: str, timeframe: str, first: str, until: str, trades: Callable[[int, int], bool] = all_hours,
    *, moves: Callable[[np.ndarray], Sequence[float]] | None = None, seed: int = 1, sigma: float = 0.001,
) -> np.ndarray:
    """Give a symbol the bars of a period, the last of which closes at its price. Returns when they opened, in UTC.

    ``moves`` gets the seconds since the bar before each one and returns by how much each one moves. Without it, they are
    random.
    """
    epochs = np.arange(utc(first), utc(until), min(SECONDS[CODES[timeframe]], 3600.0))
    on_clock = [datetime.fromtimestamp(terminal.raw(epoch), timezone.utc) for epoch in epochs]
    quoted = [epoch for epoch, at in zip(epochs, on_clock) if trades(at.weekday(), at.hour)]
    terminal.add_bars(name, CODES[timeframe], quoted)
    rows = terminal.bars[name, CODES[timeframe]]
    pauses = np.diff(rows["time"], prepend=rows["time"][0])
    sizes = moves(pauses) if moves else np.random.default_rng(seed).normal(0.0, sigma, len(rows))
    walk = np.cumsum(sizes)
    closes = terminal.symbols[name].price * np.exp(walk - walk[-1])
    rows["close"], rows["open"] = closes, closes
    rows["high"], rows["low"] = closes, closes
    return rows["time"]


def by_pause(*, usual: float, night: float, weekend: float | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """Moves that depend on the pause before them, up and down in turn."""
    def _moves(pauses: np.ndarray) -> np.ndarray:
        size = np.select([pauses <= np.median(pauses), pauses <= 86_400], [usual, night], night if weekend is None else weekend)
        return size * np.where(np.arange(len(pauses)) % 2, 1, -1)
    return _moves


def value_at_risk(**request: Any) -> dict[str, Any]:
    """The answer of trade_var_cvar_calculate before it is shaped for a client."""
    from mtdata.core.trading import trade_var_cvar_calculate
    from mtdata.core.trading.requests import TradeVarCvarRequest

    return trade_var_cvar_calculate(request=TradeVarCvarRequest(**request), __cli_raw=True)
