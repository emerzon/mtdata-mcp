"""Markets whose relations are known: what moves together, who moves first, and which prices return to each other.

They stand on the made-up terminal of the candle tests, so that the real loader reads them, with weekends, nights and a
bar that is still forming.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from mtdata.core.causal import (
    causal_discover_signals,
    cointegration_test,
    correlation_matrix,
    cross_correlation,
)
from tests._terminal import DAY, RATES, SECONDS
from tests.services.candles import _market
from tests.services.candles._market import CODES, NOW, quoted

CODES = {**CODES, "H8": 16392}
STEPS = {**SECONDS, 16392: 28_800}
_OPENS: dict[tuple, np.ndarray] = {}


class Market(_market.Market):
    """``draw`` gives symbols their moves, and ``reads`` lists what the terminal had to load."""

    def __init__(self, now: str = NOW):
        super().__init__(now)
        self.symbols.clear()

    def draw(
        self, moves: Mapping[str, Any], timeframe: str = "H1", *, like: str = "EURUSD", path: str = "Forex\\Majors",
        prices: bool = False, start: float = 100.0,
    ) -> "Market":
        """Give symbols these moves, in units of 0.1%, up to the last closed bar. They trade when another one does.

        With ``prices``, the numbers are the prices themselves. The bar that is still forming repeats the last one.
        """
        for symbol, values in moves.items():
            values = np.asarray(values, dtype=float)
            closes = values if prices else start * np.exp(1e-3 * np.r_[0.0, np.cumsum(values)])
            if symbol not in self.symbols:
                self.add(symbol, price=float(closes[-1]), path=path)
            rows = np.zeros(len(closes) + 1, RATES)
            rows["time"] = self._opens(like, timeframe, len(rows))
            for field in ("open", "high", "low", "close"):
                rows[field] = np.r_[closes, closes[-1]]
            rows["tick_volume"], rows["spread"] = 100, 2
            self.bars[symbol, CODES[timeframe]] = rows
        return self

    def _opens(self, like: str, timeframe: str, count: int) -> np.ndarray:
        """When the newest bars opened, on the clock of the terminal."""
        step = STEPS[CODES[timeframe]]
        key = like, timeframe, count, self.now // step
        if key not in _OPENS:
            days, found = 3 + count * step / DAY, ()
            while len(found) < count:
                times = quoted(like, self.now // DAY * DAY - days * DAY, self.now, min(30, step // 60))
                times, days = times[-count * max(1, step // 900):], 2 * days
                found = np.unique([self.raw(at) // step * step for at in times])
            _OPENS[key] = found[-count:]
        return _OPENS[key]


def answer(tool, *symbols: str, **request: Any) -> dict[str, Any]:
    return tool(symbols=",".join(symbols), json=True, **request) if symbols else tool(json=True, **request)


def correlations(*symbols: str, **request: Any) -> dict[str, Any]:
    return answer(correlation_matrix, *symbols, **request)


def lead(*symbols: str, **request: Any) -> dict[str, Any]:
    return answer(cross_correlation, *symbols, **request)


def links(*symbols: str, **request: Any) -> dict[str, Any]:
    return answer(causal_discover_signals, *symbols, **request)


def cointegration(*symbols: str, **request: Any) -> dict[str, Any]:
    return answer(cointegration_test, *symbols, **request)


def messages(answer: Mapping[str, Any]) -> str:
    return " ".join(warning["message"] for warning in answer.get("warnings", ()))


def returning(noise: np.ndarray, keeps: float) -> np.ndarray:
    """A series that returns to zero and keeps this part of its distance in each step."""
    out = np.zeros_like(noise)
    for at in range(1, len(noise)):
        out[at] = keeps * out[at - 1] + noise[at]
    return out


def waves(rng: np.random.Generator, count: int, symbols: int, *, together: float = 0.0) -> np.ndarray:
    """Moves with fat tails, whose volatility comes in waves that all symbols share. One row for each symbol."""
    own, common = rng.standard_t(5, (count + 50, symbols)), rng.standard_t(5, (count + 50, 1))
    shocks = np.sqrt(together) * common + np.sqrt(1 - together) * own
    moves, variance = np.zeros_like(shocks), 1.0
    for at, shock in enumerate(shocks):
        moves[at] = np.sqrt(variance) * shock
        variance = 0.02 + 0.9 * variance + 0.08 * np.mean(moves[at] ** 2) * 3 / 5
    return moves[50:].T
