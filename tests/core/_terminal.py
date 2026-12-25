"""A made-up MetaTrader 5 terminal, and the public tools on it.

Three markets that never close, and an account that trades them. A test file names its terminal ``_mt5_stub`` and
connects to it in every test.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import namedtuple
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from mtdata.core._mcp_tools import get_tool_functions
from mtdata.shared.constants import TIMEFRAME_MAP, TIMEFRAME_SECONDS
from mtdata.utils import mt5
from tests._terminal import calculated_profit

BARS = 2_500
# Last price, digits and contract size.
MARKETS = {"BTCUSD": (64_123.45, 2, 1.0), "ETHUSD": (3_104.27, 2, 1.0), "XRPUSD": (1.06998, 5, 100_000.0)}
STEPS = {code: TIMEFRAME_SECONDS[name] for name, code in TIMEFRAME_MAP.items()}
TICKS_PER_MINUTE = 12

# Named and numbered as in the MetaTrader5 package.
CONSTANTS = {f"{group}_{name}": number for group, names in {
    "DEAL_TYPE": {"BUY": 0, "SELL": 1, "BALANCE": 2},
    "DEAL_ENTRY": {"IN": 0, "OUT": 1, "INOUT": 2, "OUT_BY": 3},
    "DEAL_REASON": {"CLIENT": 0, "EXPERT": 3, "SL": 4, "TP": 5, "SO": 6},
    "ORDER_TYPE": {
        "BUY": 0, "SELL": 1, "BUY_LIMIT": 2, "SELL_LIMIT": 3, "BUY_STOP": 4, "SELL_STOP": 5,
        "BUY_STOP_LIMIT": 6, "SELL_STOP_LIMIT": 7, "CLOSE_BY": 8,
    },
    "ORDER_TIME": {"GTC": 0, "DAY": 1, "SPECIFIED": 2, "SPECIFIED_DAY": 3},
    "ORDER_FILLING": {"FOK": 0, "IOC": 1, "RETURN": 2},
    "ORDER_STATE": {"STARTED": 0, "PLACED": 1, "CANCELED": 2, "PARTIAL": 3, "FILLED": 4, "REJECTED": 5, "EXPIRED": 6},
    "POSITION_TYPE": {"BUY": 0, "SELL": 1},
    "SYMBOL_TRADE_MODE": {"DISABLED": 0, "LONGONLY": 1, "SHORTONLY": 2, "CLOSEONLY": 3, "FULL": 4},
    "SYMBOL_FILLING": {"FOK": 1, "IOC": 2},
    "ACCOUNT_TRADE_MODE": {"DEMO": 0, "CONTEST": 1, "REAL": 2},
    "TRADE_ACTION": {"DEAL": 1, "PENDING": 5, "SLTP": 6, "MODIFY": 7, "REMOVE": 8, "CLOSE_BY": 10},
    "TRADE_RETCODE": {
        "REQUOTE": 10004, "REJECT": 10006, "PLACED": 10008, "DONE": 10009, "DONE_PARTIAL": 10010, "TIMEOUT": 10012,
        "PRICE_CHANGED": 10020, "NO_CHANGES": 10025, "INVALID_FILL": 10030,
    },
    "COPY_TICKS": {"ALL": -1, "INFO": 1, "TRADE": 2},
    "TICK_FLAG": {"BID": 2, "ASK": 4},
    "TIMEFRAME": TIMEFRAME_MAP,
}.items() for name, number in names.items()}

Position = namedtuple("TradePosition", (
    "ticket time time_msc time_update time_update_msc type magic identifier reason volume price_open sl tp "
    "price_current swap profit symbol comment external_id"
))
Order = namedtuple("TradeOrder", (
    "ticket time_setup time_setup_msc time_done time_done_msc time_expiration type type_time type_filling state magic "
    "position_id position_by_id reason volume_initial volume_current price_open sl tp price_current price_stoplimit "
    "symbol comment external_id"
))
Deal = namedtuple("TradeDeal", (
    "ticket order time time_msc type entry magic position_id reason volume price commission swap profit fee symbol "
    "comment external_id"
))
Tick = namedtuple("Tick", "time bid ask last volume time_msc flags volume_real")
Result = namedtuple(
    "OrderSendResult", "retcode deal order volume price bid ask comment request_id retcode_external request",
)
BAR_TYPE = [(name, "<f8" if name in ("open", "high", "low", "close") else "<i8") for name in (
    "time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume",
)]
TICK_TYPE = [(name, "<f8" if name in ("bid", "ask", "last", "volume_real") else "<i8") for name in Tick._fields]


def _epoch(moment: Any) -> float:
    return moment.timestamp() if hasattr(moment, "timestamp") else float(moment)


class Terminal(ModuleType):
    """Stands in for the MetaTrader5 module. Quotes are ``quote_age`` seconds old, and bars end when it was opened."""

    def __init__(self) -> None:
        super().__init__("MetaTrader5")
        vars(self).update(CONSTANTS)
        self.open()

    def open(self) -> None:
        """Start again with two open positions, two pending orders and twelve closed trades."""
        self.opened = time.time()
        self.connected = True
        self.quote_age = 0.0
        self.reply = None
        self.sent: list[dict[str, Any]] = []
        self._bars: dict[tuple[str, int], np.ndarray] = {}
        self.positions = [
            self._position(70_001, "XRPUSD", 0, 0.2, 1.06875, sl=1.06511, tp=1.07709, magic=7, comment="swing"),
            self._position(70_002, "BTCUSD", 1, 0.05, 64_436.0),
        ]
        self.orders = [
            self._order(71_001, "XRPUSD", 2, 0.1, 1.06542, sl=1.06161, tp=1.07331, magic=7, comment="dip"),
            self._order(71_002, "ETHUSD", 7, 0.5, 3_050.5, stop_limit=3_055.25, sl=3_101.0, tp=2_900.0),
        ]
        self._trade_the_past()

    def _position(self, ticket, symbol, side, volume, price, *, sl=0.0, tp=0.0, magic=0, comment=""):
        at = int(self.opened) - 7_200
        return Position(
            ticket, at, at * 1000, at, at * 1000, side, magic, ticket, 3, volume, price, sl, tp, price, -0.42, 0.0,
            symbol, comment, "",
        )

    def _order(
        self, ticket, symbol, kind, volume, price, *,
        sl=0.0, tp=0.0, stop_limit=0.0, magic=0, comment="", done=0, state=1, position=0,
    ):
        at = done or int(self.opened) - 600
        left = 0.0 if done else volume
        return Order(
            ticket, at, at * 1000, done, done * 1000, 0, kind, 0, 1, state, magic, position, 0, 3, volume, left,
            price, sl, tp, price, stop_limit, symbol, comment, "",
        )

    def _trade_the_past(self) -> None:
        self.deals, self.past_orders = [], []
        draw = np.random.default_rng(5)
        for trade in range(12):
            symbol = list(MARKETS)[trade % 3]
            side = int(draw.integers(0, 2))
            volume = (0.05, 0.1, 0.2)[trade % 3]
            opened, entry = int(self.opened) - (13 - trade) * 3 * 3_600, 0.0
            for leg, at in enumerate((opened, opened + int(draw.integers(300, 9_000)))):
                kind = side if leg == 0 else 1 - side
                quote = self._ticks(symbol, at - 60, at)[-1]
                price = float(quote["ask"] if kind == 0 else quote["bid"])
                profit = self.order_calc_profit(side, symbol, volume, entry, price) if leg else 0.0
                entry = price
                magic, reason = 7 if trade % 4 == 0 else 0, (3, (3, 4, 5)[trade % 3])[leg]
                ticket, order = 80_000 + 2 * trade + leg, 81_000 + 2 * trade + leg
                self.deals.append(Deal(
                    ticket, order, at, at * 1000, kind, leg, magic, 60_000 + trade, reason, volume, price,
                    -3.5 * volume, 0.0, profit, 0.0, symbol, "", "",
                ))
                self.past_orders.append(self._order(
                    order, symbol, kind, volume, price, magic=magic, done=at, state=4, position=60_000 + trade,
                ))

    def initialize(self, *_args, **_kwargs): return True
    def login(self, *_args, **_kwargs): return True
    def shutdown(self): return None
    def last_error(self): return (1, "Success")
    def version(self): return (500, 5000, "1 Jan 2026")

    def terminal_info(self):
        return SimpleNamespace(
            connected=self.connected, trade_allowed=True, tradeapi_disabled=False, maxbars=100_000,
            name="MetaTrader 5", path="", data_path="",
        )

    def account_info(self):
        profit = sum(position.profit for position in self.positions_get())
        margin = sum(self.order_calc_margin(p.type, p.symbol, p.volume, p.price_open) for p in self.positions)
        equity = 10_000.0 + profit
        return SimpleNamespace(
            login=1001, name="Test", server="Fake-Demo", company="Fake Broker", currency="USD", currency_digits=2,
            trade_mode=0, margin_mode=2, leverage=30, limit_orders=200, fifo_close=False,
            trade_allowed=True, trade_expert=True, balance=10_000.0, credit=0.0, profit=profit, equity=equity,
            margin=margin, margin_free=equity - margin, margin_level=equity / margin * 100.0,
            margin_so_mode=0, margin_so_call=90.0, margin_so_so=50.0,
        )

    def symbol_info(self, symbol):
        if symbol not in MARKETS:
            return None
        price, digits, contract = MARKETS[symbol]
        point = 10.0 ** -digits
        day = self._rates(symbol, TIMEFRAME_MAP["D1"])
        return SimpleNamespace(
            name=symbol, path=f"Crypto\\{symbol}", description=symbol, visible=True, select=True, custom=False,
            currency="USD", currency_base=symbol[:3], currency_profit="USD", currency_margin="USD", chart_mode=0,
            digits=digits, point=point, spread=8, spread_float=True,
            trade_mode=4, trade_calc_mode=0, trade_exemode=2, trade_contract_size=contract, trade_tick_size=point,
            trade_tick_value=point * contract, trade_tick_value_profit=point * contract,
            trade_tick_value_loss=point * contract, trade_stops_level=0, trade_freeze_level=0,
            volume_min=0.01, volume_max=200.0, volume_step=0.01, volume_limit=0.0,
            swap_mode=1, swap_long=-6.3, swap_short=2.1, swap_rollover3days=3,
            filling_mode=3, order_mode=127, expiration_mode=15, start_time=0, expiration_time=0,
            margin_initial=0.0, margin_maintenance=0.0, margin_hedged=contract,
            time=int(time.time()), bid=price, ask=round(price + 8 * point, digits), last=0.0, volume=0, volume_real=0.0,
            session_open=float(day["open"][-1]), session_close=float(day["close"][-2]), session_deals=0, ticks_bookdepth=0,
        )

    def symbols_get(self, *_args, **_kwargs): return tuple(map(self.symbol_info, MARKETS))
    def symbols_total(self): return len(MARKETS)
    def symbol_select(self, symbol, _visible=True): return symbol in MARKETS

    def symbol_info_tick(self, symbol):
        info, now = self.symbol_info(symbol), time.time() - self.quote_age
        return info and Tick(int(now), info.bid, info.ask, 0.0, 0, int(now * 1000), 6, 0.0)

    def _rates(self, symbol, timeframe):
        """Prices that wander at random and end at the price of today, on every timeframe."""
        if (symbol, timeframe) not in self._bars:
            price, digits, _contract = MARKETS[symbol]
            step = STEPS[timeframe]
            draw = np.random.default_rng([list(MARKETS).index(symbol), step])
            moves = draw.normal(0.0, 0.0003 * (step / 60) ** 0.5, BARS)
            walk = price * np.exp(np.cumsum(moves) - moves.sum())
            starts = np.concatenate((walk[:1], walk[:-1]))
            wicks = np.abs(draw.normal(0.0, 0.0001 * (step / 60) ** 0.5, (2, BARS))) * price
            bars = np.zeros(BARS, dtype=BAR_TYPE)
            bars["time"] = (int(self.opened) // step - BARS + 1 + np.arange(BARS)) * step
            bars["open"], bars["close"] = starts.round(digits), walk.round(digits)
            bars["high"] = (np.maximum(starts, walk) + wicks[0]).round(digits)
            bars["low"] = (np.minimum(starts, walk) - wicks[1]).round(digits)
            bars["tick_volume"], bars["spread"] = draw.integers(50, 500, BARS), 8
            self._bars[symbol, timeframe] = bars
        return self._bars[symbol, timeframe]

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        if symbol not in MARKETS:
            return None
        end = BARS - start
        return self._rates(symbol, timeframe)[max(0, end - count):max(0, end)].copy()

    def copy_rates_from(self, symbol, timeframe, until, count):
        if symbol not in MARKETS:
            return None
        bars = self._rates(symbol, timeframe)
        return bars[bars["time"] <= _epoch(until)][-count:].copy()

    def copy_rates_range(self, symbol, timeframe, start, end):
        if symbol not in MARKETS:
            return None
        bars = self._rates(symbol, timeframe)
        return bars[(bars["time"] >= _epoch(start)) & (bars["time"] <= _epoch(end))].copy()

    def _ticks(self, symbol, start, end):
        """Twelve quotes a minute between the open and the close of the minute, or of the longer bar before that."""
        minute = np.arange(int(start) // 60, int(end) // 60 + 1)
        bars = self._rates(symbol, 1)
        if minute[0] * 60 < bars["time"][0]:
            bars = self._rates(symbol, TIMEFRAME_MAP["M15"])
        step = int(bars["time"][1] - bars["time"][0])
        at = ((minute[:, None] * TICKS_PER_MINUTE + np.arange(TICKS_PER_MINUTE)) * (60 // TICKS_PER_MINUTE)).ravel()
        row = np.clip((at - bars["time"][0]) // step, 0, BARS - 1)
        share = np.clip((at - bars["time"][row]) / step, 0.0, 1.0)
        digits = MARKETS[symbol][1]
        ticks = np.zeros(len(at), dtype=TICK_TYPE)
        quoted = time.time() - self.quote_age
        newest = at > quoted - 60 // TICKS_PER_MINUTE - 1  # has the prices of the quote
        ticks["bid"] = (bars["open"][row] * (1.0 - share) + bars["close"][row] * share).round(digits)
        ticks["bid"][newest] = MARKETS[symbol][0]
        ticks["ask"] = (ticks["bid"] + np.where(newest, 8, 8 + at // 5 % 4) * 10.0 ** -digits).round(digits)
        ticks["time"], ticks["time_msc"], ticks["flags"] = at, at * 1000 + 137, 6
        return ticks[(ticks["time_msc"] >= start * 1000) & (ticks["time_msc"] <= min(end, quoted) * 1000)]

    def copy_ticks_range(self, symbol, start, end, _flags):
        return self._ticks(symbol, _epoch(start), _epoch(end)) if symbol in MARKETS else None

    def copy_ticks_from(self, symbol, start, count, _flags):
        first = _epoch(start)
        if symbol not in MARKETS:
            return None
        return self._ticks(symbol, first, first + 60 * (2 + count // TICKS_PER_MINUTE))[:count]

    def positions_get(self, symbol=None, ticket=None, group=None):
        rows = []
        for position in self.positions:
            if symbol in (None, position.symbol) and ticket in (None, position.ticket):
                info = self.symbol_info(position.symbol)
                price = info.bid if position.type == 0 else info.ask
                profit = self.order_calc_profit(position.type, position.symbol, position.volume, position.price_open, price)
                rows.append(position._replace(price_current=price, profit=profit))
        return tuple(rows)

    def orders_get(self, symbol=None, ticket=None, group=None):
        return tuple(order for order in self.orders if symbol in (None, order.symbol) and ticket in (None, order.ticket))

    @staticmethod
    def _past(rows, time_name, start, end, ticket, position):
        if position is not None:
            return tuple(row for row in rows if row.position_id == position)
        if ticket is not None:
            return tuple(row for row in rows if ticket in (row.ticket, getattr(row, "order", None)))
        return tuple(row for row in rows if _epoch(start) <= getattr(row, time_name) <= _epoch(end))

    def history_deals_get(self, start=None, end=None, group=None, ticket=None, position=None):
        return self._past(self.deals, "time", start, end, ticket, position)

    def history_orders_get(self, start=None, end=None, group=None, ticket=None, position=None):
        return self._past(self.past_orders, "time_setup", start, end, ticket, position)

    def order_calc_profit(self, side, symbol, volume, opened, closed):
        return calculated_profit(side, volume, opened, closed, MARKETS[symbol][2])

    def order_calc_margin(self, _side, symbol, volume, price):
        return round(volume * MARKETS[symbol][2] * price / 30.0, 2)

    def order_check(self, _request): return None

    def order_send(self, request):
        """Fill market orders at the quote, which closes positions, and accept all others, unless ``reply`` says something else."""
        self.sent.append(request)
        if self.reply is not None:
            return self.reply(request)
        info = self.symbol_info(request["symbol"])
        market = request["action"] == self.TRADE_ACTION_DEAL
        price = (info.ask if request["type"] % 2 == 0 else info.bid) if market else 0.0
        number = 90_000 + 2 * len(self.sent)
        closed = [position for position in self.positions if market and position.ticket == request.get("position")]
        for position in closed:
            self.positions.remove(position)
            self.deals.append(Deal(
                number + 1, number, int(time.time()), int(time.time() * 1000), request["type"], 1, position.magic,
                position.identifier, 3, position.volume, price, 0.0, position.swap, 0.0, 0.0, position.symbol, "", "",
            ))
        return Result(
            10009, number + 1 if market else 0, number, request.get("volume", 0.0), price, info.bid, info.ask,
            "Request executed", 77, 0, request,
        )

    def market_book_add(self, _symbol): return False
    def market_book_get(self, _symbol): return None
    def market_book_release(self, _symbol): return True


def connect(monkeypatch, terminal: Terminal) -> Terminal:
    """Open the terminal again, and forget what is remembered of others."""
    bootstrap_tools()
    vars(mt5.mt5).clear()  # Functions that other tests put there and did not take away again.
    monkeypatch.setattr(mt5.mt5_connection, "connected", False)
    # What mtdata sees after a second of real time: the quotes of this terminal are in UTC.
    clock = mt5._TerminalClock("native_utc", "quotes", settled=True)
    monkeypatch.setattr(mt5, "_look_at_quotes", lambda *_args: clock)
    monkeypatch.setattr(mt5, "_MT5_READ_MIN_SPACING", 0.0)
    for forget in (mt5.clear_symbol_info_cache, mt5.clear_mt5_timestamp_mode_cache, mt5.clear_mt5_time_alignment_cache):
        forget()
    terminal.open()
    return terminal


def text_answer(name: str, server: Any = mcp, /, **arguments: Any) -> str:
    """What the MCP server sends for one call."""
    return "".join(block.text for block in asyncio.run(server.call_tool(name, arguments)).content)


def json_answer(name: str, server: Any = mcp, /, **arguments: Any) -> dict[str, Any]:
    return json.loads(text_answer(name, server, json=True, **arguments))


def raw_answer(name: str, /, **arguments: Any) -> dict[str, Any]:
    """What a tool returns before anything is left out or turned into text."""
    return get_tool_functions()[name](**arguments, __cli_raw=True)
