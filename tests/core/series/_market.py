"""Markets with known effects, on the made-up terminal of the candle tests.

Prices are random walks in steps of five minutes through the trading hours of a pair, an index, a stock or a coin. A
test chooses what happens on top of that, and when: a move, a larger size, or a wider spread. As at a real broker, bars
are cut on the broker's clock and hold bid prices.
"""

from __future__ import annotations

from typing import Any, Callable, Union

import numpy as np
import pandas as pd

from tests._terminal import DAY, RATES, SECONDS
from tests.services.candles import _market
from tests.services.candles._market import CODES, NOW, SYMBOLS, quoted

Effect = Union[float, Callable[[pd.DatetimeIndex], Any]]


class Market(_market.Market):
    """``trade`` gives a symbol its bars, and ``reads`` lists what the terminal had to load."""

    def __init__(self, now: str = NOW):
        super().__init__(now)

    def trade(
        self, symbol: str, *timeframes: str, days: float, drift: Effect = 0.0, size: Effect = 2e-4,
        spread: Effect = 2, seed: int = 0, like: str = "",
    ) -> None:
        """Let a symbol trade for so many days until now. A new one has the hours and the price of the one it is ``like``.

        ``drift`` and ``size`` are the average and the usual move of five minutes, ``spread`` is in points. Each is a
        number or a function of the time in New York.
        """
        like = like or symbol
        if symbol not in self.symbols:
            self.add(symbol, **SYMBOLS[like])
        info = self.symbols[symbol]
        times = quoted(like, self.now // DAY * DAY - days * DAY, self.now, 5)
        local = pd.DatetimeIndex(pd.to_datetime(times, unit="s", utc=True)).tz_convert("America/New_York")

        def at_all_times(effect: Effect) -> np.ndarray:
            return np.broadcast_to(effect(local) if callable(effect) else effect, len(times)).astype(float)

        noise = np.random.default_rng(seed).standard_normal(len(times))
        middle = SYMBOLS[like]["price"] * np.exp(np.r_[0.0, np.cumsum(at_all_times(drift) + at_all_times(size) * noise)])
        spreads = at_all_times(spread)
        opens, closes = (price - spreads * info.point / 2 for price in (middle[:-1], middle[1:]))
        on_broker_clock = (local.tz_localize(None) + pd.Timedelta(hours=7)).as_unit("s").asi8
        for timeframe in timeframes:
            step = SECONDS[CODES[timeframe]]
            bar = on_broker_clock // step * step
            first = np.flatnonzero(np.diff(bar, prepend=-1))
            rows = np.zeros(len(first), RATES)
            rows["time"], rows["open"], rows["close"] = bar[first], opens[first], closes[np.r_[first[1:], len(bar)] - 1]
            rows["high"] = np.maximum.reduceat(np.maximum(opens, closes), first)
            rows["low"] = np.minimum.reduceat(np.minimum(opens, closes), first)
            rows["spread"], rows["tick_volume"] = np.minimum.reduceat(spreads, first), 100 * np.diff(np.r_[first, len(bar)])
            self.bars[symbol, CODES[timeframe]] = rows
        if times[-1] < self.now - 300:
            info.last_quote = times[-1] + 299.0  # The market is closed.


def noise(seed: int, size: float = 1.0) -> Callable[[pd.DatetimeIndex], np.ndarray]:
    """Random moves that several symbols have in common if they trade at the same times."""
    return lambda local: size * np.random.default_rng(seed).standard_normal(len(local))


def around_the_close(local: pd.DatetimeIndex) -> np.ndarray:
    """The spread of a pair at a real broker: a little wider in the last ten minutes before the forex day ends at 17:00
    in New York, then ten times as wide as that until 18:00."""
    minutes = local.hour * 60 + local.minute
    return np.select([local.hour == 17, minutes // 10 == 101], [150, 15], 2)


def groups(answer: dict, *fields: str) -> dict[str, Any]:
    """The rows of an answer by the name of their group, or one or more fields of them."""
    if not fields:
        return {row["group"]: row for row in answer["groups"]}
    return {
        row["group"]: row.get(fields[0]) if len(fields) == 1 else tuple(row.get(field) for field in fields)
        for row in answer["groups"]
    }
