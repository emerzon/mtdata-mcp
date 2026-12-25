"""The scan tools on the made-up market of the candle tests: forex pairs, an index, a stock and a coin.

Every symbol is quoted at the close of its newest bar. ``complete`` hands out the finished bars, so that a test can
write the prices it needs into them, and ``quote`` sets the bid and the spread.
"""

from __future__ import annotations

import numpy as np

from mtdata.bootstrap.settings import NEW_YORK_PLUS_7
from mtdata.core.radar import MarketRadarRequest, market_radar
from mtdata.core.symbols import market_scan, symbols_top_markets
from mtdata.core.tool_calling import call_tool_sync_structured
from tests.services.candles._market import CODES, SYMBOLS, Market

__all__ = ["CODES", "SYMBOLS", "ScanMarket"]

ALL = ",".join(SYMBOLS)
DAYS = {"M1": 3, "M5": 5, "M15": 12, "H1": 40, "H4": 90, "D1": 400, "W1": 2_000}


class ScanMarket(Market):
    def __init__(self, now: str, timeframe: str = "H1", days: float | None = None):
        super().__init__(now)
        for name in SYMBOLS:
            self.load(name, timeframe, days or DAYS[timeframe])
            self.quote(name, float(self.known(name, timeframe)["close"][-1]))

    def install(self, monkeypatch, **settings) -> "ScanMarket":
        return super().install(monkeypatch, **{"server_tz": NEW_YORK_PLUS_7, **settings})

    def known(self, name: str, timeframe: str) -> np.ndarray:
        """All bars that have begun. Writing into them changes the market."""
        rows = self.bars[name, CODES[timeframe]]
        return rows[:np.searchsorted(rows["time"], self.raw(self.now), side="right")]

    def complete(self, name: str, timeframe: str) -> np.ndarray:
        rows = self.known(name, timeframe)
        step = int(np.diff(self.bars[name, CODES[timeframe]]["time"]).min())
        return rows[:-1] if self.raw(self.now) < rows["time"][-1] + step else rows

    def closes(self, name: str, timeframe: str, *prices: float) -> None:
        """Let the last complete bars close at these prices."""
        rows = self.complete(name, timeframe)[-len(prices):]
        rows["close"], rows["open"] = prices, np.r_[prices[:1], prices[:-1]]
        rows["high"], rows["low"] = np.maximum(rows["open"], rows["close"]), np.minimum(rows["open"], rows["close"])

    def quote(self, name: str, bid: float, *, points: float = 10, last: float = 0.0) -> None:
        vars(self.symbols[name]).update(price=bid, spread_in_points=points, last_price=last)

    def _ticks(self, name, epochs) -> np.ndarray:
        rows, info = super()._ticks(name, epochs), vars(self.symbols[name])
        rows["ask"] = rows["bid"] + info.get("spread_in_points", 10) * info["point"]
        rows["last"] = info.get("last_price", 0.0)
        return rows

    def scan(self, **arguments) -> dict:
        return call_tool_sync_structured(market_scan, **arguments)

    def leaders(self, **arguments) -> dict:
        return call_tool_sync_structured(symbols_top_markets, **arguments)

    def radar(self, **arguments) -> dict:
        return call_tool_sync_structured(market_radar, request=MarketRadarRequest(**arguments))


def slow(here, seconds):
    """Let each read of bars take so long."""
    read = here.copy_rates_from

    def copy_rates_from(*args):
        here.wait(seconds)
        return read(*args)

    here.copy_rates_from = copy_rates_from


def rows(answer: dict) -> list[dict]:
    return answer.get("data", answer.get("rows"))


def names(answer: dict) -> list[str]:
    return [row["symbol"] for row in rows(answer)]


def codes(answer: dict) -> list[str]:
    return [warning["code"] for warning in answer.get("warnings", []) if isinstance(warning, dict)]
