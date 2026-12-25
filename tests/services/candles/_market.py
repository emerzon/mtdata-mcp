"""A made-up market for the candle tools: a forex pair, an index, a stock and a coin on a made-up terminal.

Its bars have what evenly spaced ones lack: weekends, nights, the daily pause of an index, weeks that start on Sunday,
days that begin at 17:00 in New York, and spreads of zero. The clock moves, and the terminal can lag behind it.
"""

import time
from zlib import crc32

import numpy as np
import pandas as pd

from mtdata.core.data import data_fetch_candles
from tests._terminal import DAY, Terminal, utc

NOW = "2026-12-22 15:30:20"  # a Tuesday
CODES = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 16385, "H4": 16388, "H8": 16392, "D1": 16408, "W1": 32769,
}
MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30}
CENTS = {"digits": 2, "point": 0.01, "trade_tick_size": 0.01}
SYMBOLS = {
    "EURUSD": {"path": "Forex\\Majors", "price": 1.07},
    "US500": {"path": "Indices", "price": 7300.0, **CENTS},
    "TSLA.NAS": {"path": "Stocks\\Nasdaq", "price": 390.0, **CENTS},
    "BTCUSD": {"path": "Crypto", "price": 45_000.0, **CENTS},
}


def quoted(symbol: str, first: float, last: float, minutes: int) -> np.ndarray:
    """The times at which a symbol is quoted, every few minutes of its trading hours."""
    times = pd.date_range(*pd.to_datetime([first, last], unit="s", utc=True), freq=f"{minutes}min")
    local = times.tz_convert("America/New_York").tz_localize(None)
    if symbol == "BTCUSD":
        is_open = np.ones(len(times), dtype=bool)
    elif symbol == "TSLA.NAS":
        clock = local.hour * 60 + local.minute
        is_open = (local.weekday < 5) & (clock >= 9 * 60 + 30) & (clock < 16 * 60)
    else:
        is_open = (local + pd.Timedelta(hours=7)).weekday < 5
        if symbol == "US500":
            is_open &= local.hour != 17
    return times[is_open].as_unit("s").asi8


class Market(Terminal):
    """Loads the bars that a test asks for and hands out what the public tool answers."""

    fails_before_history = False

    def __init__(self, now: str = NOW):
        super().__init__(now)
        for name, info in SYMBOLS.items():
            self.add(name, **info)
        self.reads: list[tuple[str, int]] = []
        self.lagging = 0
        self.local_history_ends = 0.0

    def install(self, monkeypatch, **settings) -> "Market":
        super().install(monkeypatch, **settings)
        monkeypatch.setattr(time, "time", self._passing_time)
        return self

    def _passing_time(self) -> float:
        """Whoever looks at the clock twice sees two times. With a clock that stands still, "now" is never over."""
        self.wait(1e-4)
        return self.now + self.pc_error

    def load(self, symbol: str, timeframe: str, days: float) -> np.ndarray:
        """Give a symbol a random walk of so many days until tomorrow."""
        minutes = MINUTES.get(timeframe, 30 if symbol == "TSLA.NAS" else 60)  # The stock opens at half past nine.
        self.add_bars(symbol, CODES[timeframe], list(
            quoted(symbol, self.now // DAY * DAY - days * DAY, self.now + DAY, minutes)
        ))
        rows = self.bars[symbol, CODES[timeframe]]
        rng = np.random.default_rng(crc32(f"{symbol}{timeframe}".encode()))
        closes = SYMBOLS[symbol]["price"] * np.exp(rng.normal(0, 1e-3, len(rows)).cumsum())
        rows["close"], rows["open"] = closes, np.r_[closes[:1], closes[:-1]]
        reach = np.abs(rng.normal(0, 5e-4, (2, len(rows)))) * closes
        rows["high"] = np.maximum(rows["open"], rows["close"]) + reach[0]
        rows["low"] = np.minimum(rows["open"], rows["close"]) - reach[1]
        for field in ("open", "high", "low", "close"):
            rows[field] = np.round(rows[field], self.symbols[symbol].digits)
        rows["tick_volume"], rows["spread"] = rng.integers(50, 500, len(rows)), rng.integers(0, 3, len(rows))
        minutes = quoted(symbol, self.now - 5 * DAY, self.now, 1)
        if minutes[-1] < self.now - 60:
            self.symbols[symbol].last_quote = minutes[-1] + 59.0  # The market is closed.
        return rows

    def lag(self, reads: int, until: str) -> None:
        """Answer the next reads from the local history, which ends some time ago, like a terminal that is loading."""
        self.lagging, self.local_history_ends = reads, self.raw(utc(until))

    def ask(self, symbol: str = "EURUSD", timeframe: str = "H1", **request) -> dict:
        return data_fetch_candles(symbol=symbol, timeframe=timeframe, json=True, **request)

    def last_error(self):
        return (-1, "Terminal: Call failed")  # Asked after an error only.

    def _known_bars(self, name, timeframe):
        rows = super()._known_bars(name, timeframe)
        return rows[rows["time"] < self.local_history_ends] if self.lagging else rows

    def _answer(self, rows: np.ndarray, kind: str, name: str, timeframe: int, until) -> np.ndarray | None:
        self.lagging = max(0, self.lagging - 1)
        self.reads.append((kind, len(rows)))
        known = self.bars.get((name, timeframe), ())
        # "If the whole interval of requested data is out of the available data on the server, the function returns -1",
        # says the documentation. A real terminal returned its oldest bar instead, as the base class does.
        return None if self.fails_before_history and len(known) and until.timestamp() < known["time"][0] else rows

    def copy_rates_from(self, name, timeframe, until, count):
        return self._answer(super().copy_rates_from(name, timeframe, until, count), "from", name, timeframe, until)

    def copy_rates_range(self, name, timeframe, start, end):
        return self._answer(super().copy_rates_range(name, timeframe, start, end), "range", name, timeframe, end)


def times(answer: dict) -> list[str]:
    return [row["time"] for row in answer["data"]]


def codes(answer: dict) -> list[str]:
    return [warning["code"] for warning in answer.get("warnings", []) if "code" in warning]


def texts(answer: dict) -> str:
    """All warnings of an answer in one text."""
    return " ".join(warning["message"] for warning in answer.get("warnings", []))
