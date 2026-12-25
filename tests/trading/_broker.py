"""A made-up broker that carries out orders, for tests of everything that sends one.

It is the terminal of tests/_terminal.py with an account, positions, orders and deals. Tests run the public tools
against it and check three things: what reached the broker (``sent``), what is open afterwards (``book``), and what
the answer says. ``replies`` holds what happens to the next requests; without one, a request is carried out.

It answers like the demo account of a real broker with hedging and market execution, on which the same requests were
sent in December 2026. test_made_up_broker.py holds what was seen there. Nobody could try a netting account, so that
follows MetaTrader's help. Nothing takes time unless a test asks for it.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Optional

from tests._terminal import DAY, calculated_profit, utc
from tests.trading._refusals import BUY, SELL, TEXTS, Refusals

LOST = None  # The request may have been carried out, but no reply comes back.


class Broker(Refusals):
    def __init__(self, now: str = "2026-12-22 14:00", *, netting: bool = False, equity: float = 10_000.0, **settings: Any):
        super().__init__(now, **settings)
        self.netting, self.equity, self.leverage, self.margin = netting, equity, 100, 0.0
        self.login, self.server, self.demo = 1, "Made-Up", True
        self.currency, self.currency_digits = "USD", 2
        self.strict = True  # Refuse what the settings of the symbol, the quote and the free margin forbid.
        self.autotrading = True
        self.market_open = True  # False: the server refuses market orders.
        self.cuts_ends = True  # False: the ends of orders are stored as they were sent, and those for a day have none.
        self.replies: list[Any] = []
        self.before_send: Optional[Callable[[dict], None]] = None  # What others do right before a request goes out
        self.on_send: Optional[Callable[[dict], None]] = None  # and right after it was carried out.
        self.takes_time = False  # True: a request takes 0.31 s, a cancel or a refusal by the server 0.06 s.
        self.levels_lag = 0.0  # Seconds until positions show levels that were set in a request of their own.
        self.takes_levels = True  # False: positions are opened without the levels of the order.
        self.commission = 0.0  # USD per lot, for each deal.
        self.depth = float("inf")  # Lots that the market can take at once.
        self.lag = 0.0  # Seconds until the terminal's lists show what the broker has done.
        self.refuses: Callable[[dict], int] = lambda _request: 0  # A standing reason to refuse some requests.
        self._plans: list[tuple[float, Optional[int], Callable[[], None]]] = []
        self._shown: list[tuple[float, dict[str, list]]] = []
        self._number, self._requests = 1000, 0

    # --- what tests set up and look at

    def add(self, name: str = "EURUSD", *, price: float = 1.1, spread: int = 10, **info: Any) -> "Broker":
        super().add(name, price=price, **{
            "spread_points": spread, "volume_limit": 0.0, "trade_stops_level": 0, "trade_freeze_level": 0,
            "trade_exemode": 2, "filling_mode": 3, "expiration_mode": 15, "order_mode": 127,
            "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0, **info,
        })
        return self

    def quote(self, bid: float, ask: float, name: str = "EURUSD") -> None:
        self.symbols[name].price, self.symbols[name].ask = bid, ask

    def open(self, side: int, volume: float, price: float = 1.1, *, sl: float = 0.0, tp: float = 0.0, swap: float = 0.0,
             magic: int = 234000, symbol: str = "EURUSD", comment: str = "", ticket: Optional[int] = None) -> int:
        ticket = ticket or self._next()
        self.positions.append(self.row(
            "TradePosition", ticket=ticket, time=self.now, time_update=self.now, type=side, magic=magic,
            identifier=ticket, reason=3, volume=volume, price_open=price, sl=sl, tp=tp, price_current=price, swap=swap,
            profit=0.0, symbol=symbol, comment=comment, external_id="",
        ))
        return ticket

    @property
    def book(self) -> list[tuple[str, float, float, float]]:
        """Side, volume, stop loss and target of each position."""
        self._catch_up()
        return [("BUY" if row.type == BUY else "SELL", row.volume, row.sl, row.tp) for row in self.positions]

    def reopen(self, ticket: int) -> int:
        """Give a position a new ticket, as brokers do that close and open it again to charge swaps."""
        self._change(ticket, ticket=self._next())
        return self._number

    def lose_reply(self, request: dict) -> None:
        """A reply that gets lost after the broker has carried out the request."""
        self.execute(request)
        return LOST

    def refuse(self, error: tuple[int, str]) -> Callable[[dict], None]:
        """The package itself gives up, and nothing leaves the computer."""
        def _refuse(_request: dict) -> None:
            self.error = error
        return _refuse

    def later(self, seconds: float, change: Callable[[], None], ticket: Optional[int] = None) -> None:
        """Let the server do something in so many seconds. Until then it changes nothing else about ``ticket``."""
        self._plans.append((self.now + seconds, ticket, change))
        self._catch_up()

    # --- what the market does

    def fill(self, ticket: int, price: Optional[float] = None, *, takes: float = 0.0) -> None:
        """The market reaches a waiting order, which is filled at its price or at another one, after so many seconds."""
        order = self._find("orders", ticket)
        assert order.type < 6, "A stop limit order needs its trigger first."
        side, price = order.type % 2, price or order.price_open
        self._move(order.symbol, side, price)

        def filled() -> None:
            held = next((row for row in self.positions if self.netting and row.symbol == order.symbol), None)
            self._end_order(order, self.ORDER_STATE_FILLED, volume_current=0.0, price_current=price,
                            position_id=held.identifier if held else ticket)
            self._trade(ticket, side, order.symbol, order.volume_current, price, held, sl=order.sl, tp=order.tp,
                        magic=order.magic, comment=order.comment)
        self.later(takes, filled, ticket)

    def trigger(self, ticket: int) -> None:
        """The market reaches the trigger of a stop limit order. It goes on as a limit order with the same ticket."""
        order = self._find("orders", ticket)
        self._move(order.symbol, order.type % 2, order.price_open)
        self._change(ticket, type=order.type - 4, price_open=order.price_stoplimit, price_stoplimit=0.0,
                     time_setup=self.now, time_setup_msc=int(self.now * 1000))

    def hit_stop(self, ticket: int, price: Optional[float] = None, *, takes: float = 0.0) -> None:
        """The market reaches the stop loss of a position, which is closed a point beyond it or at another price.

        While that ``takes`` some seconds, the terminal lists the position and the order that closes it.
        """
        self._exit(ticket, "sl", price, takes)

    def hit_target(self, ticket: int, price: Optional[float] = None, *, takes: float = 0.0) -> None:
        """The same for the target."""
        self._exit(ticket, "tp", price, takes)

    def _exit(self, ticket: int, level: str, price: Optional[float], takes: float) -> None:
        held = self._find("positions", ticket)
        info, side, at = self.symbols[held.symbol], 1 - held.type, getattr(held, level)
        assert at, f"Position {ticket} has no {level}."
        beyond = info.point if (side == BUY) == (level == "sl") else -info.point
        price = price or round(at + beyond, info.digits)
        reason = self.DEAL_REASON_SL if level == "sl" else self.DEAL_REASON_TP
        self._move(held.symbol, side, price)
        order = self._order(
            self._next(), side, held.symbol, held.volume, state=self.ORDER_STATE_STARTED, position_id=held.identifier,
            price_open=at, price_current=at, reason=reason, magic=held.magic, comment=f"[{level} {at:.{info.digits}f}]",
        )
        self.orders.append(order)

        def closed() -> None:
            self._end_order(order, self.ORDER_STATE_FILLED, volume_current=0.0)
            self._record_deal(order.ticket, self._next(), side, 1, held.identifier, held.volume, price, held.magic,
                              held.symbol, order.comment, reason, **self._reduce(held, held.volume, price))
        self.later(takes, closed, ticket)

    def _move(self, name: str, side: int, price: float) -> None:
        """Move the market until an order of this side gets this price. The spread stays."""
        bid, ask = self._market(name)
        by, digits = price - (ask if side == BUY else bid), self.symbols[name].digits
        self.quote(round(bid + by, digits), round(ask + by, digits), name)

    def _market(self, name: str) -> tuple[float, float]:
        """Bid and ask at the server, whether the terminal shows the symbol or not."""
        info = self.symbols[name]
        return info.price, getattr(info, "ask", info.price + info.spread_points * info.point)

    def _catch_up(self) -> None:
        """Do what was due by now, one after the other and each at its own time."""
        present = self.now
        while due := [plan for plan in (*self._plans, *self._ends()) if plan[0] <= present + 1e-6]:
            plan = min(due, key=lambda plan: plan[0])
            self._plans = [other for other in self._plans if other is not plan]
            self.now, _ticket, change = plan
            change()
        self.now = present

    def _ends(self) -> list[tuple[float, int, Callable[[], None]]]:
        """When orders expire. One that lasts for a day shows the start of that day, and one that is being filled stays."""
        days, busy = (self.ORDER_TIME_DAY, self.ORDER_TIME_SPECIFIED_DAY), {ticket for _at, ticket, _change in self._plans}
        return [
            (order.time_expiration + DAY * (order.type_time in days), order.ticket, partial(self._expire, order))
            for order in self.orders if order.time_expiration and order.ticket not in busy
        ]

    def _expire(self, order: Any) -> None:
        text = datetime.fromtimestamp(self.raw(self.now), timezone.utc).strftime("expired [%Y.%m.%d %H:%M]")
        self._end_order(order, self.ORDER_STATE_EXPIRED, comment=text)

    # --- the MetaTrader5 package

    def terminal_info(self):
        return self._hand_out(SimpleNamespace(
            connected=self.connected, trade_allowed=self.autotrading, tradeapi_disabled=False,
        )) if self.answers else None

    def account_info(self):
        if not self.answers:
            return None
        return SimpleNamespace(
            login=self.login, server=self.server, trade_mode=0 if self.demo else 2, company="Made Up Ltd",
            currency=self.currency, currency_digits=self.currency_digits, leverage=self.leverage, limit_orders=200,
            trade_allowed=True, trade_expert=True, margin_mode=0 if self.netting else 2, margin_so_call=100.0,
            margin_so_so=50.0, **self._figures(self._margin()),
        )

    def _figures(self, margin: float) -> dict[str, float]:
        return {
            "balance": self.equity, "equity": self.equity, "profit": 0.0, "margin": margin,
            "margin_free": self.equity - margin, "margin_level": self.equity / margin * 100 if margin else 0.0,
        }

    def _info(self, name):
        info = super()._info(name)
        info.spread = round((info.ask - info.bid) / info.point)
        return info

    def _ticks(self, name, epochs):
        rows = super()._ticks(name, epochs)
        rows["ask"] = self._market(name)[1]
        return rows

    def _listed(self, name: str) -> list:
        """What the terminal shows at this moment. With a ``lag`` that is older than what the broker knows."""
        self._catch_up()
        self._shown = [(until, lists) for until, lists in self._shown if until > self.now]
        rows = self._shown[0][1][name] if self._shown else getattr(self, name)
        shown = {"positions": self._valued, "orders": self._at_market}.get(name)
        return [shown(row) for row in rows] if shown else rows

    def _at_market(self, order):
        """A waiting order with the price at which the market would fill it now: the ask for BUY, the bid for SELL."""
        waits = SELL < order.type < self.ORDER_TYPE_CLOSE_BY
        return order._replace(price_current=self._market(order.symbol)[order.type % 2 == BUY]) if waits else order

    def _valued(self, row):
        """A position at the current price: the bid for a long one (0), the ask for a short one (1)."""
        price = self._market(row.symbol)[row.type] or row.price_open
        profit = self.order_calc_profit(row.type, row.symbol, row.volume, row.price_open, price)
        return row._replace(price_current=price, profit=round(profit, 2))

    def order_calc_margin(self, action, name, volume, price):
        if action not in (BUY, SELL):  # Like the package, which knows no margin of pending orders.
            return None
        return volume * self.symbols[name].trade_contract_size * price / self.leverage

    def order_calc_profit(self, action, name, volume, opened, closed):
        return calculated_profit(action, volume, opened, closed, self.symbols[name].trade_contract_size)

    def order_check(self, request):
        """What the terminal expects of a request, without sending it. It does not know that a market is closed."""
        code, trades = self._refusal(request, at_server=False), []
        if request["action"] == self.TRADE_ACTION_DEAL:
            name, side = request["symbol"], request["type"]
            trades.append((name, side, request["volume"], self._market(name)[side == BUY]))
        figures = self._figures(self._margin(*trades))
        if code:
            figures = dict.fromkeys(figures, 0.0)
        return SimpleNamespace(retcode=code, comment=TEXTS.get(code, ""), **figures)

    def order_send(self, request):
        if self.before_send:
            self.before_send(request)
        comment = request.get("comment", "")
        if not 0 <= request.get("deviation", 0) < 2**64:
            raise SystemError("<built-in function order_send> returned a result with an exception set")
        for name, fits in (  # The package checks its arguments itself, and sends nothing if they are wrong.
            ("comment", isinstance(comment, str) and len(comment.encode("utf-16-le")) <= 2 * 29),
            ("price", not isinstance(request.get("price"), int)),
        ):
            if not fits:
                return self._hand_out(None, (-2, f'Invalid "{name}" argument'))
        self.error = (1, "Success")
        self.sent.append(dict(request))
        reply = self.replies.pop(0) if self.replies else self.execute
        if callable(reply):
            reply = reply(request)
        if self.on_send:
            self.on_send(request)
        if isinstance(reply, Exception):
            raise reply
        return self.reply(reply, request) if isinstance(reply, int) else reply

    def reply(self, retcode: int, request: dict, *, volume: float = 0.0, price: float = 0.0, deal: int = 0,
              order: int = 0, by_terminal: bool = False):
        """Only a fill has a price and a quote, all others have zeros there. What the terminal refuses has no number."""
        bid, ask = self._market(request["symbol"]) if price else (0.0, 0.0)
        self._requests += not by_terminal
        return SimpleNamespace(
            retcode=retcode, deal=deal, order=order, volume=volume, price=price, bid=bid, ask=ask,
            comment=TEXTS.get(retcode, ""), request_id=0 if by_terminal else self._requests, retcode_external=0,
        )

    # --- what requests do

    def execute(self, request: dict, *, volume: Optional[float] = None, retcode: Optional[int] = None):
        """Carry out a request, or only ``volume`` lots of it, and answer with ``retcode`` instead of done."""
        self._catch_up()
        if refusal := self._refusal(request, at_server=False):
            return self.reply(refusal, request, by_terminal=True)
        self._spend(0.06)
        if refusal := self._refusal(request, at_server=True):
            return self.reply(refusal, request)
        action, done = request["action"], retcode or self.TRADE_RETCODE_DONE
        if action != self.TRADE_ACTION_REMOVE:
            self._spend(0.25)
            if overtaken := self._named(request, at_server=True)[0]:  # A stop or a fill was faster.
                return self.reply(overtaken, request)
        if self.lag:
            lists = {name: list(getattr(self, name)) for name in ("positions", "orders", "deals", "old_orders")}
            self._shown.append((self.now + self.lag, lists))
        if action == self.TRADE_ACTION_DEAL:
            return self._deal(request, volume, done)
        if action == self.TRADE_ACTION_CLOSE_BY:
            return self._close_by(request, done)
        if action == self.TRADE_ACTION_SLTP:
            levels = {name: request.get(name, 0.0) for name in ("sl", "tp")}
            self.later(self.levels_lag, lambda: self._change(request["position"], **levels))
            return self.reply(done, request)
        if action == self.TRADE_ACTION_REMOVE:
            self._end_order(self._find("orders", request["order"]), self.ORDER_STATE_CANCELED)
            return self.reply(done, request, order=request["order"])
        terms = {
            "price_open": request["price"], "price_stoplimit": request.get("stoplimit", 0.0),
            "sl": request.get("sl", 0.0), "tp": request.get("tp", 0.0), "type_time": request.get("type_time", 0),
            "time_expiration": self._stored_end(request),
        }
        if action == self.TRADE_ACTION_MODIFY:
            self._change(request["order"], **terms)
            return self.reply(done, request, order=request["order"])
        number = self._next()
        self.orders.append(self._order(
            number, request["type"], request["symbol"], request["volume"], magic=request.get("magic", 0),
            comment=request.get("comment", ""), **terms,
        ))
        return self.reply(done, request, volume=request["volume"], order=number)

    def _spend(self, seconds: float) -> None:
        if self.takes_time:
            self.wait(seconds)

    def wait(self, seconds: float) -> None:
        super().wait(seconds)
        self._catch_up()

    def _next(self) -> int:
        self._number += 1
        return self._number

    def _find(self, kind: str, ticket: int) -> Any:
        return next(row for row in getattr(self, kind) if row.ticket == ticket)

    def _change(self, ticket: int, /, **changes: Any) -> None:
        """Change a position or a waiting order. A new volume counts as an update of the position, new levels do not."""
        if "volume" in changes:
            changes.update(time_update=self.now, time_update_msc=int(self.now * 1000))
        for kind in ("positions", "orders"):
            rows = getattr(self, kind)
            setattr(self, kind, [row._replace(**changes) if row.ticket == ticket else row for row in rows])

    def _deal(self, request: dict, volume: Optional[float], done: int):
        """Market execution: neither the price nor the deviation of the request counts."""
        name, side, ticket = request["symbol"], request["type"], request.get("position")
        if volume is None and request["volume"] > self.depth:
            if request["type_filling"] == self.ORDER_FILLING_FOK:
                return self.reply(self.TRADE_RETCODE_REJECT, request)
            volume, done = self.depth, self.TRADE_RETCODE_DONE_PARTIAL
        lots, price, order = volume or request["volume"], self._market(name)[side == BUY], self._next()
        held = next((
            row for row in self.positions if (row.ticket == ticket if ticket else self.netting and row.symbol == name)
        ), None)
        details = {"magic": request.get("magic", 0), "comment": request.get("comment", "")}
        if self.takes_levels:
            details.update(sl=request.get("sl", 0.0), tp=request.get("tp", 0.0))
        self._past_order(order, side, name, lots, price_current=price, position_id=held.identifier if held else order,
                         **details)
        deal = self._trade(order, side, name, lots, price, held, **details)
        return self.reply(done, request, volume=lots, price=price, deal=deal, order=order)

    def _trade(self, order: int, side: int, name: str, lots: float, price: float, held: Any, *, magic: int, comment: str,
               sl: float = 0.0, tp: float = 0.0) -> int:
        """Let an order open, enlarge, reduce or turn a position. Return the number of the deal."""
        entry, number, money = 0, held.identifier if held else order, {}
        if held is None:
            self.open(side, lots, price, sl=sl, tp=tp, magic=magic, symbol=name, comment=comment, ticket=order)
        elif held.type == side:  # Levels follow the latest order, also if it has none (MetaTrader's help).
            total = round(held.volume + lots, 8)
            average = (held.price_open * held.volume + price * lots) / total
            self._change(held.ticket, volume=total, price_open=average, sl=sl, tp=tp)
        else:
            more = round(lots - held.volume, 8)
            entry, money = 2 if more > 0 else 1, self._reduce(held, min(lots, held.volume), price, comment=comment)
            if more > 0:  # The position turns round. It keeps its identifier and gets the ticket of the order.
                self.open(side, more, price, sl=sl, tp=tp, magic=magic, symbol=name, comment=comment, ticket=order)
                self._change(order, identifier=number)
        deal = self._next()
        self._record_deal(order, deal, side, entry, number, lots, price, magic, name, comment, **money)
        return deal

    def _reduce(self, held: Any, lots: float, price: float, **changes: Any) -> dict[str, float]:
        """Take some lots from a position, and return what they have brought. What is left only changes as named."""
        left, swap = round(held.volume - lots, 8), round(held.swap * lots / held.volume, 2)
        if left:
            self._change(held.ticket, volume=left, swap=held.swap - swap, **changes)
        else:
            self.positions = [row for row in self.positions if row.ticket != held.ticket]
        profit = self.order_calc_profit(held.type, held.symbol, lots, held.price_open, price)
        return {"swap": swap, "profit": round(profit, 2)}

    def _close_by(self, request: dict, done: int):
        """Two positions close each other at their opening prices. The first gets the whole result."""
        first, second = (self._find("positions", request[name]) for name in ("position", "position_by"))
        lots, name, magic = min(first.volume, second.volume), first.symbol, request.get("magic", 0)
        comment, order, deals = f"#{first.ticket} by #{second.ticket}", self._next(), []
        self._past_order(order, self.ORDER_TYPE_CLOSE_BY, name, lots, position_id=first.identifier,
                         position_by_id=second.identifier, magic=magic, comment=comment)
        for held, other in ((first, second), (second, first)):
            money = self._reduce(held, lots, other.price_open)
            if held is second:
                money["profit"] = 0.0
            deals.append(self._next())
            self._record_deal(order, deals[-1], 1 - held.type, self.DEAL_ENTRY_OUT_BY, held.identifier, lots,
                              other.price_open, magic, name, comment, **money)
        return self.reply(done, {"symbol": name}, volume=lots, price=second.price_open, deal=deals[0], order=order)

    # --- the past

    def _order(self, ticket: int, kind: int, name: str, volume: float, **fields: Any) -> Any:
        return self.row("TradeOrder", **{
            "ticket": ticket, "time_setup": self.now, "time_done": 0, "time_expiration": 0, "type": kind,
            "type_time": 0, "type_filling": 2, "state": self.ORDER_STATE_PLACED, "magic": 0, "position_id": 0,
            "position_by_id": 0, "reason": 3, "volume_initial": volume, "volume_current": volume, "price_open": 0.0,
            "sl": 0.0, "tp": 0.0, "price_current": 0.0, "price_stoplimit": 0.0, "symbol": name, "comment": "",
            "external_id": "", **fields,
        })

    def _end_order(self, order: Any, state: int, **changes: Any) -> None:
        """Move an order to the past ones."""
        self.orders = [row for row in self.orders if row.ticket != order.ticket]
        ended = {"state": state, "time_done": self.now, "time_done_msc": int(self.now * 1000), **changes}
        self.old_orders.append(self.row("TradeOrder", **{**self._at_market(order)._asdict(), **ended}))

    def _past_order(self, ticket: int, kind: int, name: str, volume: float, **fields: Any) -> None:
        """What a market order leaves behind. Its ``price_open`` is zero, unless a stop or a target has made it."""
        order = self._order(ticket, kind, name, volume, time_setup=self.now - 0.25 * self.takes_time, **fields)
        self._end_order(order, self.ORDER_STATE_FILLED, volume_current=0.0)

    def _record_deal(
        self, order, deal, side, entry, number, volume, price, magic, name, comment, reason=3, **money,
    ) -> None:
        self.deals.append(self.row(
            "TradeDeal", ticket=deal, order=order, time=self.now, type=side, entry=entry, magic=magic,
            position_id=number, reason=reason, volume=volume, price=price,
            commission=-round(self.commission * volume, self.currency_digits),
            **{"swap": 0.0, "profit": 0.0, **money}, fee=0.0, symbol=name, comment=comment, external_id="",
        ))

    def traded(
        self, closed: str, *profits: float, opened: Optional[str] = None, side: int = BUY, volume: Optional[float] = None,
        magic: int = 234000, exit_magic: Optional[int] = None, reason: int = 3, symbol: str = "EURUSD", price: float = 1.1,
        ticket: Optional[int] = None,
    ) -> int:
        """A position of the past, opened at a UTC time or an hour earlier.

        It is closed in as many parts as it has profits, of 0.1 lots each. With more ``volume``, the rest stays open.
        """
        present, ticket = self.now, ticket or self._next()
        volume, exit_magic = volume or round(0.1 * len(profits), 8), magic if exit_magic is None else exit_magic
        self.now = utc(opened) if opened else utc(closed) - 3600
        self._past_order(ticket, side, symbol, volume, price_current=price, position_id=ticket, magic=magic)
        self._record_deal(ticket, self._next(), side, 0, ticket, volume, price, magic, symbol, "")
        level = price if reason in (self.DEAL_REASON_SL, self.DEAL_REASON_TP) else 0.0
        for part, profit in enumerate(profits):
            self.now, order = utc(closed) + part, self._next()
            self._past_order(order, 1 - side, symbol, 0.1, price_current=price, position_id=ticket, magic=exit_magic,
                             reason=reason, price_open=level)
            self._record_deal(
                order, self._next(), 1 - side, 1, ticket, 0.1, price, exit_magic, symbol, "", reason, profit=profit,
            )
        self.now = present
        return ticket

    def booked(self, kind: int, amount: float) -> None:
        """A deal that is no trade: 2 is a deposit, 8 a daily commission, 12 interest, 15 a dividend, 17 a tax."""
        self._record_deal(0, self._next(), kind, 0, 0, 0.0, 0.0, 0, "", "", reason=0, profit=amount)

    def install(self, monkeypatch, *, server_tz: Optional[str] = "America/New_York+7", **settings: Any) -> "Broker":
        super().install(monkeypatch, server_tz=server_tz, **settings)
        monkeypatch.setattr(time, "perf_counter", lambda: self.now)
        return self


def place(symbol: str = "EURUSD", volume: float = 0.1, order_type: str = "BUY", **request: Any) -> dict[str, Any]:
    """The answer of trade_place before it is shaped for a client. Live unless ``dry_run`` is given."""
    from mtdata.core.trading import trade_place
    from mtdata.core.trading.requests import TradePlaceRequest

    request = {"symbol": symbol, "volume": volume, "order_type": order_type, "dry_run": False, **request}
    return trade_place(request=TradePlaceRequest(**request), __cli_raw=True)


def codes(answer: dict[str, Any]) -> list[str]:
    """The codes of the warnings."""
    return [warning["code"] for warning in answer.get("warnings", ()) if isinstance(warning, dict)]


def modify(ticket: int, **request: Any) -> dict[str, Any]:
    from mtdata.core.trading import trade_modify
    from mtdata.core.trading.requests import TradeModifyRequest

    return trade_modify(request=TradeModifyRequest(ticket=ticket, **{"dry_run": False, **request}), __cli_raw=True)


def close(**request: Any) -> dict[str, Any]:
    from mtdata.core.trading import trade_close
    from mtdata.core.trading.requests import TradeCloseRequest

    return trade_close(request=TradeCloseRequest(**{"dry_run": False, **request}), __cli_raw=True)


def preview(symbol: str = "EURUSD", volume: float = 0.1, order_type: str = "BUY", **request: Any) -> dict[str, Any]:
    return place(symbol, volume, order_type, dry_run=True, **request)


def history(**request: Any) -> dict[str, Any]:
    from mtdata.core.trading import trade_history
    from mtdata.core.trading.requests import TradeHistoryRequest

    return trade_history(request=TradeHistoryRequest(**request), __cli_raw=True)


def journal(**request: Any) -> dict[str, Any]:
    from mtdata.core.trading import trade_journal_analyze
    from mtdata.core.trading.requests import TradeJournalAnalyzeRequest

    return trade_journal_analyze(request=TradeJournalAnalyzeRequest(**request), __cli_raw=True)


def session(symbol: str = "EURUSD", detail: str = "compact", **request: Any) -> dict[str, Any]:
    """The answer of trade_session_context as clients get it."""
    from mtdata.core._mcp_tools import shape_public_tool_output
    from mtdata.core.trading import trade_session_context
    from mtdata.core.trading.requests import TradeSessionContextRequest

    request = TradeSessionContextRequest(symbol=symbol, detail=detail, **request)
    raw = trade_session_context(request=request, __cli_raw=True)
    return shape_public_tool_output(raw, tool_name="trade_session_context", detail=detail)
