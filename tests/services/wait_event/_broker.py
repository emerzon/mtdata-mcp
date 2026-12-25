"""A made-up broker for waits: scripted quotes, orders and positions that change, and news that arrive late.

Tests give all times in seconds after the moment at which the broker was made, which is when a wait starts. The real
adapter and gateway run on top of it, so requests are filtered by time and answers come on the broker's clock.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from mtdata.core.data import data_fetch_ticks, wait_event
from tests._terminal import DAY, RATES, SECONDS, TICKS, Terminal, _epoch

READS = (
    "account_info", "copy_rates_from", "copy_rates_from_pos", "copy_rates_range", "copy_ticks_from", "copy_ticks_range",
    "history_deals_get", "history_orders_get", "orders_get", "positions_get", "symbol_info", "symbol_info_tick",
    "symbol_select", "symbols_get", "terminal_info",
)


class Broker(Terminal):
    """``delay`` is the time that news of orders and positions take to the terminal, ``bars_lag`` that of new bars.

    The broker needs ``carries_out`` seconds for a market order, also for that of a stop. A busy computer sleeps
    ``oversleep`` seconds longer than it was told to.
    """

    def __init__(self, now: str = "2026-03-18 12:00:00", **settings):  # a Wednesday
        super().__init__(now, **settings)
        self.start = self.now
        self.delay = self.bars_lag = self.oversleep = 0.0
        self.carries_out = 0.3
        self.error = (self.RES_S_OK, "Success")
        self.tapes: dict[str, np.ndarray] = {}
        self.plans: list[tuple[float, Callable[[], None]]] = []
        self.reads: Counter[str] = Counter()
        self.tickets = iter(range(9_001, 10_000))

    def install(self, monkeypatch, **settings) -> "Broker":
        settings.setdefault("server_tz", "America/New_York+7")
        super().install(monkeypatch, **settings)
        for name in READS:
            monkeypatch.setattr(self, name, self._counted(name, getattr(self, name)))
        return self

    def _counted(self, name: str, read: Callable[..., Any]) -> Callable[..., Any]:
        def counted(*args, **kwargs):
            self.reads[name] += 1
            self.error = (self.RES_S_OK, "Success")
            return read(*args, **kwargs)
        return counted

    def fail(self, name: str, times: int = 1, *, after: float = 0.0) -> None:
        """Let some reads of this kind return None, as MetaTrader does on an error."""
        read, left = getattr(self, name), [times]

        def failing(*args, **kwargs):
            if left[0] and self.now >= self.start + after:
                left[0] -= 1
                return None
            return read(*args, **kwargs)

        setattr(self, name, failing)

    # --- what tests set up

    def happen(self, seconds: float, change: Callable[[], None]) -> None:
        """Change something at the broker. The terminal learns of it ``delay`` seconds later."""
        self.plans.append((self.start + seconds + self.delay, change))
        self.plans.sort(key=lambda plan: plan[0])

    def wait(self, seconds: float) -> None:
        super().wait(seconds + self.oversleep)
        while self.plans and self.plans[0][0] <= self.now + 1e-6:
            self.plans.pop(0)[1]()

    def tape(self, symbol: str, seconds, bids, *, spread=1e-4, **fields) -> None:
        """Quote a symbol at these seconds, and at no others."""
        if symbol not in self.symbols:
            self.add(symbol)
        rows = np.zeros(len(seconds), TICKS)
        rows["time_msc"] = np.round((self.start + np.asarray(seconds, dtype=float)) * 1000)
        rows["time"] = rows["time_msc"] // 1000
        rows["bid"] = np.round(bids, 8)
        rows["ask"] = np.round(rows["bid"] + spread, 8)
        rows["flags"] = self.TICK_FLAG_BID | self.TICK_FLAG_ASK
        for name, values in fields.items():
            rows[name] = values
        self.tapes[symbol] = rows

    def path(self, symbol: str, prices: dict[float, float], *, first=-600.0, last=900.0, every=1.0, **fields) -> None:
        """Quote a symbol every second. ``prices`` holds the bid from so many seconds on."""
        seconds = np.arange(first, last, every)
        turns = np.array(sorted(prices))
        values = np.array([prices[turn] for turn in turns])
        self.tape(symbol, seconds, values[np.maximum(np.searchsorted(turns, seconds, side="right") - 1, 0)], **fields)

    def position(self, ticket=600, *, side="buy", volume=1.0, symbol="EURUSD", opened=-3600.0, identifier=None, **fields):
        """Have a position open, from now on or since a while."""
        at = self.start + opened
        row = self.row(
            "TradePosition", ticket=ticket, time=at, time_update=at, type=int(side == "sell"), magic=0,
            identifier=identifier or ticket, reason=0, volume=volume, price_open=1.1, sl=0.0, tp=0.0, price_current=1.1,
            swap=0.0, profit=0.0, symbol=symbol, comment="", external_id="",
        )
        self.positions.append(row._replace(**fields))

    def order(self, ticket=700, kind="BUY_LIMIT", *, volume=1.0, price=1.09, symbol="EURUSD", placed=-600.0, **fields):
        """Have an order pending."""
        self.orders.append(self._order(ticket, kind, volume, price, symbol, placed)._replace(**fields))

    def _order(self, ticket, kind, volume, price, symbol, placed):
        return self.row(
            "TradeOrder", ticket=ticket, time_setup=self.start + placed, time_done=0.0, time_expiration=0,
            type=getattr(self, f"ORDER_TYPE_{kind}"), type_time=0, type_filling=2, state=self.ORDER_STATE_PLACED,
            magic=0, position_id=0, position_by_id=0, reason=0, volume_initial=volume, volume_current=volume,
            price_open=price, sl=0.0, tp=0.0, price_current=1.1, price_stoplimit=0.0, symbol=symbol, comment="",
            external_id="",
        )

    def deal(self, at, order, *, side, entry, volume, position, symbol="EURUSD", reason="CLIENT", price=1.1, **fields):
        """Add a deal that was made so many seconds after the start."""
        row = self.row(
            "TradeDeal", ticket=next(self.tickets), order=order, time=self.start + at,
            type=getattr(self, f"DEAL_TYPE_{side.upper()}"), entry=getattr(self, f"DEAL_ENTRY_{entry}"), magic=0,
            position_id=position, reason=getattr(self, f"DEAL_REASON_{reason}"), volume=volume, price=price,
            commission=0.0, swap=0.0, profit=0.0, fee=0.0, symbol=symbol, comment="", external_id="",
        )
        self.deals.append(row._replace(**fields))

    def finish(self, ticket=700, after=5.0, state="CANCELED") -> None:
        """End a pending order."""
        self.happen(after, lambda: self._end(ticket, after, state))

    def _end(self, ticket, at, state) -> None:
        row = next(row for row in self.orders if row.ticket == ticket)
        self.orders.remove(row)
        done = self.start + at
        if state == "EXPIRED":
            row = row._replace(comment=f"expired [{datetime.fromtimestamp(self.raw(done), timezone.utc):%Y.%m.%d %H:%M}]")
        self.old_orders.append(row._replace(
            time_done=done, time_done_msc=int(done * 1000), state=getattr(self, f"ORDER_STATE_{state}"),
        ))

    def fill(self, ticket=700, after=5.0, volume=None, *, entry="IN", position=None) -> None:
        """Fill an order, or a part of it. Without ``position`` it opens one with the number of the order."""
        def change():
            row = next(row for row in self.orders if row.ticket == ticket)
            filled = row.volume_current if volume is None else volume
            side = "sell" if row.type % 2 else "buy"
            self.deal(
                after, ticket, side=side, entry=entry, volume=filled, position=position or ticket, symbol=row.symbol,
                price=row.price_open or 1.1, magic=row.magic,
            )
            left = round(row.volume_current - filled, 8)
            self.orders[self.orders.index(row)] = row._replace(volume_current=left, position_id=position or ticket)
            if not left:
                self._end(ticket, after, "FILLED")
            if entry == "IN" and not any(held.identifier == ticket for held in self.positions):
                levels = {name: getattr(row, name) for name in ("sl", "tp", "magic")}
                self.position(
                    ticket, side=side, volume=filled, symbol=row.symbol, opened=after, price_open=row.price_open or 1.1, **levels,
                )
        self.happen(after, change)

    def trade(self, ticket=700, after=5.0, *, side="BUY", **fields) -> None:
        """Open a position with a market order. The terminal lists it until the broker has carried it out."""
        given = {"price": 0.0, "placed": after - self.carries_out, "state": self.ORDER_STATE_STARTED, **fields}
        self.happen(given["placed"], lambda: self.order(ticket, side, **given))
        self.fill(ticket, after)

    def close(self, ticket=600, after=5.0, volume=None, *, reason="CLIENT", **deal) -> None:
        """Close a position, or a part of it, with a market order. Stop and target do the same."""
        number, given = next(self.tickets), after - self.carries_out

        def held():
            return next(row for row in self.positions if row.ticket == ticket)

        def begin():
            row, level = held(), {"SL": "sl", "TP": "tp"}.get(reason)
            price = getattr(row, level) if level else 0.0
            self.order(
                number, "BUY" if row.type else "SELL", volume=volume or row.volume, price=price, symbol=row.symbol, placed=given,
                state=self.ORDER_STATE_STARTED, reason=getattr(self, f"ORDER_REASON_{reason}"), position_id=row.identifier,
                magic=row.magic, comment=f"[{level} {price:.5f}]" if level else "",
            )

        def change():
            row = held()
            closed = row.volume if volume is None else volume
            self.deal(
                after, number, side="buy" if row.type else "sell", entry="OUT", volume=closed, position=row.identifier,
                symbol=row.symbol, reason=reason, magic=row.magic, **deal,
            )
            self._end(number, after, "FILLED")
            left = round(row.volume - closed, 8)
            place = self.positions.index(row)
            self.positions[place:place + 1] = [row._replace(volume=left)] if left else []

        self.happen(given, begin)
        self.happen(after, change)

    def close_by(self, ticket, other, after=5.0, *, profit=0.0) -> None:
        """Close two opposite positions of the same size with each other. All of the profit goes to the first."""
        def change():
            rows = [next(row for row in self.positions if row.ticket == number) for number in (ticket, other)]
            number = next(self.tickets)
            for row, against, gain in ((*rows, profit), (*rows[::-1], 0.0)):
                self.deal(
                    after, number, side="buy" if row.type else "sell", entry="OUT_BY", volume=row.volume,
                    position=row.identifier, price=against.price_open, profit=gain, comment=f"#{ticket} by #{other}",
                )
                self.positions.remove(row)
            self.order(number, "CLOSE_BY", volume=rows[0].volume, price=0.0, placed=after, position_id=ticket, position_by_id=other)
            self._end(number, after, "FILLED")
        self.happen(after, change)

    # --- what tests ask for

    def ask(self, symbol: str | None = "EURUSD", **request) -> dict[str, Any]:
        """Call the public tool as a program does."""
        return wait_event(symbol=symbol, json=True, **request)

    def watch(self, *events: str | dict[str, Any], seconds: float = 30.0, **request) -> dict[str, Any]:
        """Wait for one of these events."""
        return self.ask(
            max_wait_seconds=seconds, watch_for=[{"type": event} if isinstance(event, str) else event for event in events],
            **request,
        )

    def ticks(self, symbol: str = "EURUSD", **request) -> dict[str, Any]:
        return data_fetch_ticks(symbol=symbol, json=True, **request)

    @property
    def passed(self) -> float:
        """Seconds since the start."""
        return round(self.now - self.start, 3)

    def time(self, seconds: float, timespec: str = "seconds") -> str:
        moment = datetime.fromtimestamp(self.start + seconds, timezone.utc)
        return moment.isoformat(timespec=timespec).replace("+00:00", "Z")

    # --- the MetaTrader5 package

    def _told(self, name: str, until: float) -> np.ndarray:
        """The scripted ticks up to a time, on the broker's clock."""
        tape = self.tapes[name]
        rows = tape[:np.searchsorted(tape["time_msc"], round(until * 1000), side="right")].copy()
        ahead = int(self.offset(self.now))
        rows["time"] += ahead
        rows["time_msc"] += ahead * 1000
        return rows

    def _info(self, name):
        if self.symbols[name].visible:
            return super()._info(name)
        return SimpleNamespace(**{**vars(self.symbols[name]), "time": 0, "bid": 0.0, "ask": 0.0})

    def symbol_info_tick(self, name):
        if name in self.symbols and not self.symbols[name].visible:
            return None  # MetaTrader has quotes of the symbols in Market Watch only.
        if name not in self.tapes or not self.answers:
            return super().symbol_info_tick(name)
        rows = self._told(name, self.now)
        return self.row("Tick", **dict(zip(TICKS.names, (rows[-1] if len(rows) else np.zeros(1, TICKS)[0]).tolist())))

    def copy_ticks_range(self, name, start, end, flags):
        if name not in self.tapes:
            return super().copy_ticks_range(name, start, end, flags)
        rows = self._told(name, self.now)
        return rows[(rows["time_msc"] >= _epoch(start) * 1000) & (rows["time_msc"] <= _epoch(end) * 1000)]

    def copy_ticks_from(self, name, start, count, _flags):
        rows = self._told(name, self.now)
        return rows[rows["time_msc"] >= _epoch(start) * 1000][:count]

    def _known_bars(self, name, timeframe):
        """Bars made of the scripted ticks, the last of them unfinished."""
        if name not in self.tapes or (name, timeframe) in self.bars:
            return super()._known_bars(name, timeframe)
        ticks = self._told(name, self.now - self.bars_lag)
        step = SECONDS[timeframe]
        first = 3 * DAY if step > DAY else 0
        opens, starts, counts = np.unique(
            (ticks["time"] - first) // step * step + first, return_index=True, return_counts=True,
        )
        bars = np.zeros(len(opens), RATES)
        if len(opens):
            bars["time"], bars["tick_volume"], bars["open"] = opens, counts, ticks["bid"][starts]
            bars["high"] = np.maximum.reduceat(ticks["bid"], starts)
            bars["low"] = np.minimum.reduceat(ticks["bid"], starts)
            bars["close"] = ticks["bid"][np.r_[starts[1:], len(ticks)] - 1]
            spreads = np.minimum.reduceat(ticks["ask"] - ticks["bid"], starts)
            bars["spread"] = np.round(spreads / self.symbols[name].point)
        return bars

    def _found(self, rows):
        """An unknown number is an error for MetaTrader, but not an unknown position."""
        if not rows:
            self.error = (self.RES_E_INVALID_PARAMS, "Terminal: Invalid params")
        return rows or None

    def history_deals_get(self, *window, position=None, ticket=None):
        """The documentation of the package says that ``ticket`` is that of an order, but it is that of the deal."""
        if ticket is None:
            return super().history_deals_get(*window, position=position)
        return self._found(tuple(row for row in self._served(self.deals) if row.ticket == ticket))

    def history_orders_get(self, *window, position=None, ticket=None):
        """A period selects orders by their end."""
        if window:
            start, end = map(_epoch, window)
            return tuple(row for row in self._served(self.old_orders) if start <= row.time_done <= end)
        rows = super().history_orders_get(position=position, ticket=ticket)
        return rows if ticket is None else self._found(rows)

    def last_error(self):
        return self.error
