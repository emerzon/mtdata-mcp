"""A made-up broker that carries out orders, for tests of everything that sends one.

It is the terminal of tests/_terminal.py with an account, positions, orders and deals. Tests run the public tools
against it and check three things: what reached the broker (``sent``), what is open afterwards (``book``), and what
the answer says. ``replies`` holds what happens to the next requests; without one, a request is carried out.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Callable, Optional

from tests._terminal import Terminal, calculated_profit, utc

BUY, SELL = 0, 1
LOST = None  # The request may have been carried out, but no reply comes back.


class Broker(Terminal):
    def __init__(self, now: str = "2026-12-22 14:00", *, netting: bool = False, equity: float = 10_000.0, **settings: Any):
        super().__init__(now, **settings)
        self.netting, self.equity, self.leverage, self.margin = netting, equity, 100, 0.0
        self.login, self.server, self.demo = 1, "Made-Up", True
        self.currency, self.currency_digits = "USD", 2
        self.strict = True  # Refuse what the settings of the symbol and the free margin forbid.
        self.autotrading = True
        self.replies: list[Any] = []
        self.on_send: Optional[Callable[[dict], None]] = None
        self.levels_lag = 0.0  # Seconds until positions show levels that were set in a request of their own.
        self.takes_levels = True  # False: positions are opened without the levels of the order.
        self.commission = 0.0  # USD per lot, for each deal.
        self.depth = float("inf")  # Lots that the market can take at once.
        self.lag = 0.0  # Seconds until the lists of positions, orders and deals show what the broker has done.
        self.refuses: Callable[[dict], int] = lambda _request: 0  # A standing reason to refuse some requests.
        self.first_quote_after = 0.0  # Seconds that a symbol needs after it was switched on.
        self.error = (1, "Success")
        self._selected: dict[str, float] = {}
        self._late: list[tuple[float, int, float, float]] = []
        self._shown: list[tuple[float, dict[str, list]]] = []
        self._number = 1000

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
            "TradePosition", ticket=ticket, time=int(self.now), time_update=int(self.now), type=side, magic=magic,
            identifier=ticket, reason=3, volume=volume, price_open=price, sl=sl, tp=tp, price_current=price, swap=swap,
            profit=0.0, symbol=symbol, comment=comment, external_id="",
        ))
        return ticket

    @property
    def book(self) -> list[tuple[str, float, float, float]]:
        """Side, volume, stop loss and target of each position."""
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

    # --- the MetaTrader5 package

    def last_error(self):
        return self.error if self.answers else (-10004, "No IPC connection")

    def terminal_info(self):
        self.error = (1, "Success")
        return SimpleNamespace(
            connected=self.connected, trade_allowed=self.autotrading, tradeapi_disabled=False,
        ) if self.answers else None

    def account_info(self):
        if not self.answers:
            return None
        margin = self.margin + sum(
            self.order_calc_margin(BUY, row.symbol, row.volume, row.price_open) for row in self.positions
        )
        return SimpleNamespace(
            login=self.login, server=self.server, trade_mode=0 if self.demo else 2, company="Made Up Ltd",
            currency=self.currency, currency_digits=self.currency_digits, leverage=self.leverage, limit_orders=200, trade_allowed=True, trade_expert=True,
            margin_mode=0 if self.netting else 2, balance=self.equity, equity=self.equity, profit=0.0, margin=margin,
            margin_free=self.equity - margin, margin_level=self.equity / margin * 100 if margin else 0.0,
            margin_so_call=100.0, margin_so_so=50.0,
        )

    def symbol_select(self, name, enable=True):
        if enable and name in self.symbols and not self.symbols[name].visible:
            self._selected[name] = self.now
        return super().symbol_select(name, enable)

    def _info(self, name):
        info = super()._info(name)
        info.spread = round((info.ask - info.bid) / info.point)
        return info

    def symbol_info_tick(self, name):
        tick = super().symbol_info_tick(name)
        info = self.symbols.get(name)
        if tick is not None and self.first_quote_after and (
            not info.visible or self.now - self._selected.get(name, 0.0) < self.first_quote_after
        ):
            return tick._replace(time=0, time_msc=0, bid=0.0, ask=0.0)
        return tick

    def _ticks(self, name, epochs):
        info, rows = self.symbols[name], super()._ticks(name, epochs)
        rows["ask"] = getattr(info, "ask", info.price + info.spread_points * info.point)
        return rows

    def positions_get(self, **filters):
        if not self.answers:
            return None
        due = [late for late in self._late if late[0] <= self.now]
        self._late = [late for late in self._late if late[0] > self.now]
        for _at, ticket, sl, tp in due:
            self._change(ticket, sl=sl, tp=tp)
        return tuple(self._valued(row) for row in self._filtered(self._listed("positions"), filters))

    def orders_get(self, **filters):
        return self._filtered(self._listed("orders"), filters) if self.answers else None

    def history_deals_get(self, *window, **selector):
        actual, self.deals = self.deals, self._listed("deals")
        try:
            return super().history_deals_get(*window, **selector)
        finally:
            self.deals = actual

    def _listed(self, name: str) -> list:
        """What the terminal shows at this moment. With a ``lag`` that is older than what the broker knows."""
        self._shown = [(until, lists) for until, lists in self._shown if until > self.now]
        return self._shown[0][1][name] if self._shown else getattr(self, name)

    def _valued(self, row):
        """A position at the current price."""
        tick = self.symbol_info_tick(row.symbol)
        price = (tick.bid if row.type == BUY else tick.ask) or row.price_open
        profit = self.order_calc_profit(row.type, row.symbol, row.volume, row.price_open, price)
        return row._replace(price_current=price, profit=round(profit, 2))

    def order_calc_margin(self, action, name, volume, price):
        if action not in (BUY, SELL):  # Like the package, which knows no margin of pending orders.
            return None
        return volume * self.symbols[name].trade_contract_size * price / self.leverage

    def order_calc_profit(self, action, name, volume, opened, closed):
        return calculated_profit(action, volume, opened, closed, self.symbols[name].trade_contract_size)

    def order_send(self, request):
        self.error = (1, "Success")
        if len(request.get("comment", "")) > 29:  # The package checks this itself and sends nothing.
            self.error = (-2, 'Invalid "comment" argument')
            return None
        self.sent.append(dict(request))
        reply = self.replies.pop(0) if self.replies else self.execute
        if callable(reply):
            reply = reply(request)
        if self.on_send:
            self.on_send(request)
        if isinstance(reply, Exception):
            raise reply
        return self.reply(reply, request) if isinstance(reply, int) else reply

    # --- the server

    def reply(self, retcode: int, request: dict, *, volume: float = 0.0, price: float = 0.0, deal: int = 0, order: int = 0):
        tick = self.symbol_info_tick(request.get("symbol"))
        return SimpleNamespace(
            retcode=retcode, deal=deal, order=order, volume=volume, price=price,
            bid=getattr(tick, "bid", 0.0), ask=getattr(tick, "ask", 0.0),
            comment="Request executed" if retcode == self.TRADE_RETCODE_DONE else "", request_id=7,
        )

    def execute(self, request: dict, *, volume: Optional[float] = None, retcode: Optional[int] = None):
        """Carry out a request, or only ``volume`` lots of it, and answer with ``retcode`` instead of done."""
        done = retcode or self.TRADE_RETCODE_DONE
        refusal = self.refuses(request) or self.strict and self._refusal(request)
        if refusal:
            return self.reply(refusal, request)
        if self.lag:
            lists = {name: list(getattr(self, name)) for name in ("positions", "orders", "deals")}
            self._shown.append((self.now + self.lag, lists))
        action = request["action"]
        if action == self.TRADE_ACTION_DEAL:
            if volume is None and request["volume"] > self.depth:
                if request["type_filling"] == self.ORDER_FILLING_FOK:
                    return self.reply(self.TRADE_RETCODE_REJECT, request)
                volume, done = self.depth, self.TRADE_RETCODE_DONE_PARTIAL
            return self._deal(request, volume or request["volume"], done)
        if action == self.TRADE_ACTION_PENDING:
            number = self._next()
            self.orders.append(self.row(
                "TradeOrder", ticket=number, time_setup=int(self.now), type=request["type"],
                type_time=request["type_time"], time_expiration=int(self._to_utc(request.get("expiration", 0))), state=1,
                magic=request["magic"], volume_initial=request["volume"], volume_current=request["volume"],
                price_open=request["price"], sl=request.get("sl", 0.0),
                tp=request.get("tp", 0.0), price_stoplimit=request.get("stoplimit", 0.0), symbol=request["symbol"],
                comment=request.get("comment", ""), price_current=request["price"], position_id=0,
            ))
            return self.reply(done, request, volume=request["volume"], order=number)
        if action == self.TRADE_ACTION_SLTP:
            if not any(row.ticket == request["position"] for row in self.positions):
                return self.reply(self.TRADE_RETCODE_POSITION_CLOSED, request)
            levels = request.get("sl", 0.0), request.get("tp", 0.0)
            if self.levels_lag:
                self._late.append((self.now + self.levels_lag, request["position"], *levels))
            else:
                self._change(request["position"], sl=levels[0], tp=levels[1])
            return self.reply(done, request)
        if action in (self.TRADE_ACTION_MODIFY, self.TRADE_ACTION_REMOVE):
            waiting = next((row for row in self.orders if row.ticket == request["order"]), None)
            if waiting is None:
                return self.reply(self.TRADE_RETCODE_INVALID_ORDER, request)
            self.orders = [row for row in self.orders if row.ticket != waiting.ticket]
            if action == self.TRADE_ACTION_REMOVE:
                self._end_order(waiting, 2)
            if action == self.TRADE_ACTION_MODIFY:
                self.orders.append(waiting._replace(
                    price_open=request["price"], sl=request.get("sl", 0.0), tp=request.get("tp", 0.0),
                    price_stoplimit=request.get("stoplimit", 0.0), type_time=request["type_time"],
                    time_expiration=int(self._to_utc(request.get("expiration", 0))),
                ))
            return self.reply(done, request, order=waiting.ticket)
        return self.reply(self.TRADE_RETCODE_INVALID, request)

    def _to_utc(self, raw: float) -> float:
        return raw and raw - self.offset(raw - self.offset(self.now))

    def _next(self) -> int:
        self._number += 1
        return self._number

    def _change(self, ticket: int, /, **changes: Any) -> None:
        self.positions = [row._replace(**changes) if row.ticket == ticket else row for row in self.positions]

    def _refusal(self, request: dict) -> int:
        """What MetaTrader's return codes say about requests that the settings of a symbol do not allow."""
        action, kind = request["action"], request.get("type")
        if action not in (self.TRADE_ACTION_DEAL, self.TRADE_ACTION_PENDING):
            return 0
        info = self.symbols[request["symbol"]]
        side = SELL if kind in (1, 3, 5, 7) else BUY
        if request["volume"] > info.volume_max:
            return self.TRADE_RETCODE_INVALID_VOLUME
        own = [row for row in self.positions if row.symbol == info.name]
        opposite = sum(row.volume for row in own if row.type != side)
        reduces = bool(request.get("position")) or (
            self.netting and action == self.TRADE_ACTION_DEAL and request["volume"] <= opposite + 1e-9
        )
        if info.trade_mode == self.SYMBOL_TRADE_MODE_DISABLED:
            return self.TRADE_RETCODE_TRADE_DISABLED
        if not reduces:
            refused = {
                self.SYMBOL_TRADE_MODE_CLOSEONLY: self.TRADE_RETCODE_CLOSE_ONLY,
                self.SYMBOL_TRADE_MODE_LONGONLY: self.TRADE_RETCODE_LONG_ONLY if side == SELL else 0,
                self.SYMBOL_TRADE_MODE_SHORTONLY: self.TRADE_RETCODE_SHORT_ONLY if side == BUY else 0,
            }.get(info.trade_mode)
            if refused:
                return refused
            held = sum(row.volume for row in own if row.type == side)
            held += sum(row.volume_current for row in self.orders if row.symbol == info.name and row.type % 2 == side)
            if info.volume_limit and held + request["volume"] > info.volume_limit + 1e-9:
                return self.TRADE_RETCODE_LIMIT_VOLUME
            tick = self.symbol_info_tick(info.name)
            extra, price = max(0.0, request["volume"] - opposite), tick.ask or info.price
            free = self.account_info().margin_free
            if self.netting:  # An opposite position is closed first, which frees its margin.
                free += self.order_calc_margin(side, info.name, opposite, price)
            if self.order_calc_margin(side, info.name, extra, price) > free:
                return self.TRADE_RETCODE_NO_MONEY
        if action == self.TRADE_ACTION_DEAL:
            if not info.filling_mode & {0: 1, 1: 2}.get(request["type_filling"], 0):
                return self.TRADE_RETCODE_INVALID_FILL
        else:
            if not info.order_mode & {2: 2, 3: 2, 4: 4, 5: 4, 6: 8, 7: 8}[kind]:
                return self.TRADE_RETCODE_INVALID_ORDER
            if not info.expiration_mode & 1 << request["type_time"]:
                return self.TRADE_RETCODE_INVALID_EXPIRATION
        return self.TRADE_RETCODE_INVALID_STOPS if self._bad_levels(request, info, side) else 0

    def _bad_levels(self, request: dict, info: Any, side: int) -> bool:
        """Stop and target must lie on their side of the price, and at least ``trade_stops_level`` points away from it."""
        tick, sign, least = self.symbol_info_tick(info.name), 1 if side == BUY else -1, info.trade_stops_level * info.point - 1e-9
        if request["action"] == self.TRADE_ACTION_PENDING:
            price = request.get("stoplimit") or request["price"]
        else:
            price = tick.bid if side == BUY else tick.ask
        sl, tp = request.get("sl"), request.get("tp")
        return bool(sl and sign * (price - sl) < least or tp and sign * (tp - price) < least)

    def _deal(self, request: dict, volume: float, done: int):
        name, side = request["symbol"], request["type"]
        tick = self.symbol_info_tick(name)
        price = tick.ask if side == BUY else tick.bid
        order, deal = self._next(), self._next()
        profit = swap = 0.0
        sl, tp = (request.get("sl", 0.0), request.get("tp", 0.0)) if self.takes_levels else (0.0, 0.0)
        entry, number = 0, order
        held = next((row for row in self.positions if (
            row.ticket == request["position"] if request.get("position") else self.netting and row.symbol == name
        )), None)
        if held is None and request.get("position"):
            return self.reply(self.TRADE_RETCODE_POSITION_CLOSED, request)
        if held is None:
            self.open(side, volume, price, sl=sl, tp=tp, magic=request["magic"], symbol=name,
                      comment=request.get("comment", ""), ticket=order)
        else:
            number, left = held.identifier, round(held.volume - volume, 8)
            if held.type != side:
                share = min(volume, held.volume) / held.volume
                swap = round(held.swap * share, 2)
                profit = round(self.order_calc_profit(held.type, name, held.volume * share, held.price_open, price), 2)
            if held.type == side:  # Levels follow the latest order, also if it has none (MetaTrader's help).
                total = round(held.volume + volume, 8)
                average = (held.price_open * held.volume + price * volume) / total
                self._change(held.ticket, volume=total, price_open=average, sl=sl, tp=tp)
            elif left > 0:
                entry = 1
                changed = {"time_update": int(self.now), "time_update_msc": int(self.now * 1000)}
                self._change(held.ticket, volume=left, swap=held.swap - swap, **changed)
            else:
                entry = 2 if left else 1
                self.positions = [row for row in self.positions if row.ticket != held.ticket]
                if left:  # The position turns round. It keeps its identifier and gets the ticket of the order.
                    self.open(side, -left, price, sl=sl, tp=tp, magic=request["magic"], symbol=name, ticket=order)
                    self._change(order, identifier=number)
        self._record_deal(
            order, deal, side, entry, number, volume, price, request.get("magic", 0), name, request.get("comment", ""),
            profit=profit, swap=swap,
        )
        return self.reply(done, request, volume=volume, price=price, deal=deal, order=order)

    def _record_deal(self, order, deal, side, entry, number, volume, price, magic, name, comment, reason=3, **money) -> None:
        self.deals.append(self.row(
            "TradeDeal", ticket=deal, order=order, time=int(self.now), type=side, entry=entry, magic=magic,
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
        volume = volume or round(0.1 * len(profits), 8)
        self.now = utc(opened) if opened else utc(closed) - 3600
        self._record_deal(ticket, self._next(), side, 0, ticket, volume, price, magic, symbol, "")
        for part, profit in enumerate(profits):
            self.now = utc(closed) + part
            self._record_deal(
                self._next(), self._next(), 1 - side, 1, ticket, 0.1, price,
                magic if exit_magic is None else exit_magic, symbol, "", reason=reason, profit=profit,
            )
        self.now = present
        return ticket

    def booked(self, kind: int, amount: float) -> None:
        """A deal that is no trade: 2 is a deposit, 8 a daily commission, 12 interest, 15 a dividend, 17 a tax."""
        self._record_deal(0, self._next(), kind, 0, 0, 0.0, 0.0, 0, "", "", reason=0, profit=amount)

    def _end_order(self, order: Any, state: int) -> None:
        """Move a pending order to the history: 2 is cancelled, 4 filled."""
        self.old_orders.append(self.row("HistoryOrder", **{
            **order._asdict(), "state": state, "time": order.time_setup, "time_done": int(self.now),
        }))

    def fill(self, ticket: int) -> None:
        """Carry out a waiting order at its price, as the market does when it gets there."""
        order = next(row for row in self.orders if row.ticket == ticket)
        self.orders = [row for row in self.orders if row.ticket != ticket]
        self._end_order(order, 4)
        side = SELL if order.type in (3, 5, 7) else BUY
        held = next((row for row in self.positions if self.netting and row.symbol == order.symbol), None)
        if held:
            self._change(held.ticket, volume=round(held.volume + order.volume_current, 8))
        else:
            self.open(side, order.volume_current, order.price_open, sl=order.sl, tp=order.tp, magic=order.magic,
                      symbol=order.symbol, comment=order.comment, ticket=ticket)
        self._record_deal(ticket, self._next(), side, 0, held.identifier if held else ticket, order.volume_current,
                          order.price_open, order.magic, order.symbol, order.comment)

    def hit_stop(self, ticket: int) -> None:
        """Close a position at its stop loss."""
        held = next(row for row in self.positions if row.ticket == ticket)
        self.positions.remove(held)
        self._record_deal(
            self._next(), self._next(), 1 - held.type, 1, held.identifier, held.volume, held.sl, held.magic, held.symbol,
            f"[sl {held.sl}]", reason=self.DEAL_REASON_SL,
        )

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
