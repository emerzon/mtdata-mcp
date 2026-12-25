"""A made-up terminal with a tape of quotes, and fills of the past that happened on it."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from tests._terminal import TICKS, _epoch, utc
from tests.trading._broker import BUY, SELL, Broker

START = "2026-12-22 10:00:00"
MANUAL, SL, TP, SO = 0, 4, 5, 6  # reasons of a deal


class Desk(Broker):
    """Tests give times as seconds after ``START``. Every fill leaves a deal, and an order unless ``sent`` is None."""

    def __init__(self) -> None:
        super().__init__("2026-12-22 14:00")
        self.tape: dict[str, list[tuple[float, float, float]]] = {}
        self.read_seconds = 0.0  # how long the terminal takes to answer a request for ticks
        self.tick_requests: list[tuple[str, float, float]] = []

    @staticmethod
    def moment(seconds: float) -> float:
        return utc(START) + seconds

    def quote_at(self, seconds: float, bid: float, ask: Optional[float] = None, *, name: str = "EURUSD") -> "Desk":
        self.tape.setdefault(name, []).append((self.moment(seconds), bid, bid + 0.0001 if ask is None else ask))
        return self

    def quote_every(
        self, step: float, until: float, bid: float = 1.1, ask: float = 1.1001, *, name: str = "EURUSD",
    ) -> "Desk":
        for seconds in np.arange(0.0, until, step):
            self.quote_at(float(seconds), bid, ask, name=name)
        return self

    def fill_at(
        self, seconds: float, price: float, side: int = BUY, *, sent: Optional[float] = 0.0, asked: float = 0.0,
        kind: Optional[int] = None, volume: float = 0.1, left: float = 0.0, name: str = "EURUSD", entry: int = 0,
        position: Optional[int] = None, reason: int = MANUAL, comment: str = "", magic: int = 0, commission: Any = 0.0,
        fee: Any = 0.0,
    ) -> int:
        """A deal, and the order behind it that reached the broker ``sent`` seconds earlier. Returns the position."""
        at, order, deal = self.moment(seconds), self._next(), self._next()
        self.deals.append(self.row(
            "TradeDeal", ticket=deal, order=order, time=at, type=side, entry=entry, magic=magic, reason=reason,
            position_id=position or order, volume=volume, price=price, commission=commission, swap=0.0, profit=0.0,
            fee=fee, symbol=name, comment=comment, external_id="",
        ))
        if sent is not None:
            self.old_orders.append(self.row(
                "HistoryOrder", ticket=order, time=at, time_setup=at - sent, time_done=at, state=4, reason=reason,
                type=side if kind is None else kind, volume_initial=volume + left, volume_current=left, price_open=asked,
                symbol=name, magic=magic, position_id=position or order, comment=comment,
            ))
        return position or order

    def history_deals_get(self, *window, group=None, **selector):
        """The package takes a group of symbols, too. The code checks the symbol of each deal again."""
        return super().history_deals_get(*window, **selector)

    def copy_ticks_range(self, name, start, end, _flags):
        first, last = (_epoch(bound) - self.offset(self.now) for bound in (start, end))
        self.tick_requests.append((name, first, last))
        self.wait(self.read_seconds)
        found = [row for row in sorted(self.tape.get(name, ())) if first <= row[0] <= last]
        rows = np.zeros(len(found), TICKS)
        for place, (at, bid, ask) in enumerate(found):
            raw = self.raw(at)
            rows[place] = (raw // 1, bid, ask, 0.0, 0, round(raw * 1000), 6, 0.0)
        return rows


def report(**request: Any) -> dict[str, Any]:
    """The answer of trade_execution_quality before it is shaped for a client."""
    from mtdata.analytics.requests import TradeExecutionQualityRequest
    from mtdata.core.analytics import trade_execution_quality

    return trade_execution_quality(request=TradeExecutionQualityRequest(**request), __cli_raw=True)


def rows_of(answer: dict[str, Any], table: str, name: str) -> dict[Any, dict[str, Any]]:
    """The rows of a table by the value of one column."""
    return {row[name]: row for row in answer[table]}


__all__ = ["BUY", "SELL", "SL", "SO", "TP", "Desk", "report", "rows_of"]
