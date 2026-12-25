"""A made-up MetaTrader 5 terminal that keeps broker time. Tests move its time and the PC clock.

It stands in for the MetaTrader5 package itself, so tests run through the real adapter and gateway.
Tests give all times in UTC. The terminal answers with the numbers of its own clock, like a real one.
"""

from __future__ import annotations

import ast
import sys
import time
from collections import namedtuple
from datetime import datetime, timezone
from functools import lru_cache
from importlib.machinery import PathFinder
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np

HOUR = 3600.0
DAY = 24 * HOUR
NEW_YORK = ZoneInfo("America/New_York")
SECONDS = {1: 60, 5: 300, 15: 900, 30: 1800, 16385: 3600, 16388: 14_400, 16408: 86_400, 32769: 604_800}

RATES = np.dtype([
    ("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
    ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8"),
])
TICKS = np.dtype([
    ("time", "<i8"), ("bid", "<f8"), ("ask", "<f8"), ("last", "<f8"), ("volume", "<u8"),
    ("time_msc", "<i8"), ("flags", "<u4"), ("volume_real", "<f8"),
])


def utc(text: str) -> float:
    """Epoch seconds of a UTC time such as 2026-12-22 10:00."""
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def new_york_plus_7(epoch: float) -> float:
    """Offset of most forex brokers: their day ends at 17:00 in New York."""
    return datetime.fromtimestamp(epoch, NEW_YORK).utcoffset().total_seconds() + 7 * HOUR


@lru_cache(maxsize=1)
def mt5_constants() -> dict[str, int]:
    """MetaTrader's own numbers, read from the text of the installed package without loading it."""
    tree = ast.parse(Path(PathFinder.find_spec("MetaTrader5").origin).read_text(encoding="utf-8"))
    return {
        node.targets[0].id: eval(compile(ast.Expression(node.value), "MetaTrader5", "eval"), {})
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id.isupper()
    }


class MT5Constants:
    """Base of made-up gateways, so that they have MetaTrader's own numbers."""


for _name, _value in mt5_constants().items():
    setattr(MT5Constants, _name, _value)


def calculated_profit(action: int, volume: float, opened: float, closed: float, contract_size: float) -> float:
    """Profit from MT5's calculator: in cents, and with volumes that start from zero again above 2^64 units of 1e-8 lots."""
    lots = round(volume * 1e8) % 2**64 / 1e8
    return round((closed - opened) * (1 if action % 2 == 0 else -1) * lots * contract_size, 2)


def _epoch(value) -> float:
    return value.timestamp() if hasattr(value, "timestamp") else float(value)


class Terminal(ModuleType):
    """``offset`` gives the broker's clock minus UTC, ``pc_error`` what the PC clock shows minus the truth."""

    def __init__(self, now: str, *, offset=new_york_plus_7, pc_error: float = 0.0):
        super().__init__("MetaTrader5")
        vars(self).update(mt5_constants())
        self.now, self.offset, self.pc_error = utc(now), offset, pc_error
        self.connected = True
        self.answers = True  # False is a process that has just started: nothing is known before initialize().
        self.account = SimpleNamespace(login=1, server="Made-Up", currency="USD", trade_mode=0, margin_mode=2)
        self.symbols: dict[str, SimpleNamespace] = {}
        self.bars: dict[tuple[str, int], np.ndarray] = {}
        self.deals, self.old_orders, self.positions, self.orders = [], [], [], []
        self.sent: list[dict] = []
        self.calls: list[str] = []
        self.lookups: list[int | None] = []  # reads of the history: the ticket that was asked for, or None for a period
        self.error = (1, "Success")

    # --- what tests set up

    def raw(self, epoch: float) -> float:
        return epoch + self.offset(epoch)

    def add(self, name: str, *, price: float = 1.1, last_quote: str | None = None, every: float = 1.0, **info):
        """Add a symbol that is quoted every ``every`` seconds, until ``last_quote`` if that is given."""
        self.symbols[name] = SimpleNamespace(**{
            "name": name, "path": "Forex\\Majors", "description": "", "exchange": "", "visible": True,
            "select": True, "digits": 5, "point": 1e-5, "trade_mode": 4, "chart_mode": 0, "trade_calc_mode": 0,
            "trade_tick_size": 1e-5, "trade_tick_value": 1.0, "trade_contract_size": 100_000.0,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01, "currency_base": name[:3],
            "currency_profit": "USD", "currency_margin": "USD",
            "price": price, "last_quote": utc(last_quote) if last_quote else None, "every": every, **info,
        })
        return self

    def add_bars(self, name: str, timeframe: int, quoted: list[float]) -> None:
        """Store the bars that hold these UTC times. The terminal cuts them on its own clock."""
        step = SECONDS[timeframe]
        first = 3 * DAY if step > DAY else 0  # Weeks start on Sunday. The first one of 1970 was 4 January.
        opens = np.unique([(self.raw(epoch) - first) // step * step + first for epoch in quoted])
        rows = np.zeros(len(opens), RATES)
        rows["time"] = opens
        price = self.symbols[name].price * (1 + 1e-4 * np.sin(np.arange(len(opens))))
        for field in ("open", "high", "low", "close"):
            rows[field] = price
        rows["tick_volume"], rows["spread"] = 100, 2
        self.bars[name, timeframe] = rows

    @staticmethod
    def row(kind: str = "Deal", **fields) -> tuple:
        """A deal, order or position with times in UTC."""
        for field in [name for name in fields if name.startswith("time") and not name.endswith("_msc")]:
            fields.setdefault(f"{field}_msc", int(fields[field] * 1000))
        return namedtuple(kind, fields)(**fields)

    def wait(self, seconds: float) -> None:
        self.now += seconds

    def install(self, monkeypatch, *, server_tz: str | None = None, offset_minutes: int = 0) -> "Terminal":
        """Put this terminal and its time in place of the real ones."""
        from mtdata.bootstrap.settings import mt5_config
        from mtdata.utils import mt5

        monkeypatch.setitem(sys.modules, "MetaTrader5", self)
        monkeypatch.setattr(time, "time", lambda: self.now + self.pc_error)
        monkeypatch.setattr(time, "monotonic", lambda: self.now)
        monkeypatch.setattr(time, "sleep", self.wait)
        monkeypatch.setattr(mt5_config, "server_tz_name", server_tz)
        monkeypatch.setattr(mt5_config, "time_offset_minutes", offset_minutes)
        monkeypatch.setattr(mt5_config, "client_tz_name", "UTC")
        monkeypatch.setattr(mt5, "mt5_connection", mt5.MT5Connection())
        monkeypatch.setattr(mt5.mt5_service, "connection", mt5.mt5_connection)
        monkeypatch.setattr(mt5, "_mt5_last_read_ts", 0.0)
        monkeypatch.setattr(mt5, "_QUOTE_WATCH_SECONDS", 3.0)
        mt5.clear_mt5_timestamp_mode_cache()
        mt5.clear_symbol_info_cache()
        return self

    # --- the MetaTrader5 package

    def initialize(self, *_args, **_kwargs):
        self.calls.append("initialize")
        self.answers = True
        return True

    def shutdown(self):
        return None

    def last_error(self):
        return self.error

    def terminal_info(self):
        return SimpleNamespace(connected=self.connected, trade_allowed=True, tradeapi_disabled=False)

    def account_info(self):
        return self.account

    def _quoted(self, name: str) -> float:
        """UTC time of the newest quote."""
        info = self.symbols[name]
        end = self.now if info.last_quote is None else min(self.now, info.last_quote)
        return end // info.every * info.every

    def symbols_get(self, *_args, **_kwargs):
        self.calls.append("symbols_get")
        return tuple(self._info(name) for name in self.symbols) if self.answers else None

    def symbol_info(self, name):
        return self._info(name) if self.answers and name in self.symbols else None

    def _info(self, name):
        tick = self.symbol_info_tick(name)
        return SimpleNamespace(**{**vars(self.symbols[name]), "time": tick.time, "bid": tick.bid, "ask": tick.ask})

    def symbol_select(self, name, enable=True):
        if name in self.symbols:
            self.symbols[name].visible = bool(enable)
        return name in self.symbols

    def symbol_info_tick(self, name):
        if name not in self.symbols or not self.answers:
            return None
        ticks = self._ticks(name, [self._quoted(name)])
        return namedtuple("Tick", TICKS.names)(*ticks[0].tolist())

    def _ticks(self, name, epochs) -> np.ndarray:
        info = self.symbols[name]
        rows = np.zeros(len(epochs), TICKS)
        raw = np.array([self.raw(epoch) for epoch in epochs])
        rows["time"], rows["time_msc"] = raw // 1, np.round(raw * 1000)
        rows["bid"], rows["ask"] = info.price, info.price + 10 * info.point
        rows["flags"] = self.TICK_FLAG_BID | self.TICK_FLAG_ASK
        return rows

    def copy_ticks_range(self, name, start, end, _flags):
        step, newest = self.symbols[name].every, self._quoted(name)
        first, last = (_epoch(bound) - self.offset(self.now) for bound in (start, end))
        epochs = np.arange(np.ceil(first / step) * step, min(last, newest) + 1e-6, step)
        return self._ticks(name, epochs)

    def copy_ticks_from(self, name, start, count, _flags):
        step, newest = self.symbols[name].every, self._quoted(name)
        first = np.ceil((_epoch(start) - self.offset(self.now)) / step) * step
        return self._ticks(name, first + step * np.arange(max(0, min(count, (newest + 1e-6 - first) // step + 1))))

    def _known_bars(self, name, timeframe):
        rows = self.bars.get((name, timeframe), np.zeros(0, RATES))
        return rows[rows["time"] <= self.raw(self.now)]

    def copy_rates_from_pos(self, name, timeframe, start, count):
        rows = self._known_bars(name, timeframe)
        end = len(rows) - start
        return rows[max(0, end - count):max(0, end)].copy()

    def copy_rates_from(self, name, timeframe, until, count):
        rows = self._known_bars(name, timeframe)
        return rows[rows["time"] <= _epoch(until)][-count:].copy()

    def copy_rates_range(self, name, timeframe, start, end):
        rows = self._known_bars(name, timeframe)
        return rows[(rows["time"] >= _epoch(start)) & (rows["time"] <= _epoch(end))].copy()

    def _served(self, rows):
        """The rows with times on the terminal's clock, as far as they have happened."""
        served = []
        for row in rows:
            times = {
                field: int(self.raw(value / 1000) * 1000) if field.endswith("_msc") else int(self.raw(value))
                for field, value in row._asdict().items() if field.startswith("time") and value
            }
            if getattr(row, "time", getattr(row, "time_setup", 0)) <= self.now:
                served.append(row._replace(**times))
        return tuple(served)

    def positions_get(self, **filters):
        return self._filtered(self.positions, filters)

    def orders_get(self, **filters):
        return self._filtered(self.orders, filters)

    def _filtered(self, rows, filters):
        return tuple(row for row in self._served(rows) if all(getattr(row, key) == value for key, value in filters.items()))

    def _past(self, rows, window, position, ticket, order_field):
        """MetaTrader looks up a position, or an order by its ticket, without dates.

        It answers None if it knows no such order among those that have ended.
        """
        self.error = (1, "Success")
        self.lookups.append(position or ticket)
        served = self._served(rows)
        if position is not None:
            return tuple(row for row in served if row.position_id == position)
        if ticket is not None:
            found = tuple(row for row in served if getattr(row, order_field) == ticket)
            if found or any(order.ticket == ticket for order in self.old_orders):
                return found
            self.error = (-2, "Terminal: Invalid params")
            return None
        start, end = map(_epoch, window)
        return tuple(row for row in served if start <= row.time <= end)

    def history_deals_get(self, *window, position=None, ticket=None):
        return self._past(self.deals, window, position, ticket, "order")

    def history_orders_get(self, *window, position=None, ticket=None):
        return self._past(self.old_orders, window, position, ticket, "ticket")

    def order_send(self, request):
        self.sent.append(dict(request))
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=1, deal=1, price=request.get("price", 0.0))
