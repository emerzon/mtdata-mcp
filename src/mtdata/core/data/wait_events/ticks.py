"""The ticks of a symbol that a wait needs, and what can be read from them."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from mtdata.core.data.requests import WAIT_EVENT_MAX_TICKS
from mtdata.services.data_service import (
    newest_ticks,
    read_ticks,
    tick_array,
    without_repeated_quotes,
)
from mtdata.utils.freshness import TIMESTAMP_FUTURE_TOLERANCE_SECONDS

HISTORY_SECONDS = 60.0  # A crossing of the last minute counts if accept_preexisting is set.
_LONGEST_SEARCH_MS = 30 * 86_400_000


class TooManyTicks(ValueError):
    """A wait would have to keep more ticks of a symbol than the memory should hold."""


class SymbolTicks:
    """Follows the ticks of a symbol until the wait ends, and keeps as many as the watchers need."""

    def __init__(
        self, gateway: Any, symbol: str, *, seconds: float, count: int, started: float, now: float, ago: float = 0.0,
        until: Optional[float] = None,
    ) -> None:
        """The wait began ``ago`` seconds before this first look, at the time ``started`` if the clocks are right."""
        self.symbol, self.seconds, self.count = symbol, max(seconds, HISTORY_SECONDS), count
        self._gateway, self._until = gateway, math.inf if until is None else until
        self._first = _millis(now - self.seconds)
        rows, begins = newest_ticks(gateway, symbol, self._last(now), WAIT_EVENT_MAX_TICKS + 1, self._first)
        if begins > self._first and len(rows) <= WAIT_EVENT_MAX_TICKS:
            raise LookupError(
                f"MetaTrader takes too long to find the ticks of {symbol} of the last {self.seconds / 60:.0f} minutes. "
                "A shorter window or baseline_window needs fewer of them."
            )
        # The price in force when the first window begins can be days old. A jump at the opening is measured from it.
        older, _ = newest_ticks(
            gateway, symbol, self._first - 1, max(1, count - len(rows)), self._first - _LONGEST_SEARCH_MS,
        )
        quote = self._quote(now)
        self.rows = without_repeated_quotes(np.concatenate([older, rows])) if len(older) or len(rows) else quote
        self.live = self._unless_known(quote)
        # What has come since the start is new. The last quote corrects the clocks: it is not later than the present.
        self.started = _millis(started)
        for quoted in self.last()["time_msc"].tolist():
            self.started = min(max(self.started, quoted - _millis(ago)), quoted)
        self._seen = int(np.searchsorted(self.rows["time_msc"], self.started, side="right"))
        self._check()

    def read(self, now: float) -> None:
        """Fetch what is new. That is one call while the last quote is the newest tick that is known."""
        quote = self._quote(now)
        self.live = self._unless_known(quote)
        if len(quote) and len(self.rows) and self._is_newest(quote):
            return
        # The history is read again from the last second on, in case not all of it had arrived.
        begin = int(self.rows["time_msc"][-1]) // 1000 * 1000 if len(self.rows) else self._first
        fresh = read_ticks(self._gateway, self.symbol, begin, self._last(now))
        known = self.rows[:np.searchsorted(self.rows["time_msc"], begin)]
        self.rows = np.concatenate([known, without_repeated_quotes(fresh)])
        self.live = self._unless_known(quote)

    def _last(self, now: float) -> int:
        return _millis(min(now + TIMESTAMP_FUTURE_TOLERANCE_SECONDS, self._until))

    def _quote(self, now: float) -> np.ndarray:
        quote = self._gateway.symbol_info_tick(self.symbol)
        if quote is None:
            raise LookupError(f"MetaTrader did not return the quote of {self.symbol}.")
        quote = tick_array([quote])
        return quote[quote["time_msc"] <= self._last(now)]

    def _is_newest(self, quote: np.ndarray) -> bool:
        newest = self.rows[np.searchsorted(self.rows["time_msc"], self.rows["time_msc"][-1]):]
        same = [newest[name] == quote[name] for name in ("time_msc", "bid", "ask", "last")]
        return bool(np.logical_and.reduce(same).any())

    def _unless_known(self, quote: np.ndarray) -> np.ndarray:
        """Return the last quote if the history lags behind it. MetaTrader keeps the two apart."""
        if not len(quote) or not len(self.rows):
            return quote
        return quote[:0] if quote["time_msc"][0] < self.rows["time_msc"][-1] or self._is_newest(quote) else quote

    def news(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the ticks that are new since the last call, and the last quote if the history lags behind it."""
        fresh, self._seen = self.rows[self._seen:], len(self.rows)
        # The history can tell late what came before the wait.
        return fresh[fresh["time_msc"] > self.started], self.live[self.live["time_msc"] > self.started]

    def before(self) -> np.ndarray:
        """Return the ticks from before the wait. Call it before ``news``."""
        return np.concatenate([self.rows[:self._seen], self.live[self.live["time_msc"] <= self.started]])

    def last(self) -> np.ndarray:
        """Return the newest tick, or none if the symbol has never been quoted."""
        return self.live if len(self.live) else self.rows[-1:]

    def trim(self, now: float) -> None:
        """Forget what no window needs any more, but keep the price that is in force when the first window begins."""
        keep = int(np.searchsorted(self.rows["time_msc"], _millis(now - self.seconds))) - 1
        keep = max(0, min(keep, len(self.rows) - self.count))
        self.rows, self._seen = self.rows[keep:], self._seen - keep
        self._check()

    def _check(self) -> None:
        if len(self.rows) > WAIT_EVENT_MAX_TICKS:
            minutes = f"{self.seconds / 60:.0f} minutes"
            raise TooManyTicks(
                f"{self.symbol} has had more than {WAIT_EVENT_MAX_TICKS:,} ticks in the last {minutes}, and a wait keeps no "
                "more. Use a shorter window or baseline_window."
            )


def _millis(epoch: float) -> int:
    return round(epoch * 1000)


def prices(ticks: np.ndarray, source: str) -> np.ndarray:
    """Return the price of each tick, NaN where it has none.

    A spread of zero is an everyday state of accounts with raw spreads. Only an ask below the bid is no quote.
    """
    bid, ask, last = (np.where(ticks[name] > 0, ticks[name], np.nan) for name in ("bid", "ask", "last"))
    crossed = ask < bid
    bid[crossed] = ask[crossed] = np.nan
    if source in ("bid", "ask", "last"):
        return {"bid": bid, "ask": ask, "last": last}[source]
    middle = bid + (ask - bid) / 2
    if source == "auto":  # A feed of trades alone has no middle.
        for other in (last, bid, ask):
            middle = np.where(np.isnan(middle), other, middle)
    return middle
