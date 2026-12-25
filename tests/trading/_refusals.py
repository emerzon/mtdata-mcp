"""What the made-up broker refuses, with the codes and texts of MetaTrader, and what margin it asks for.

The terminal judges a request first, and the server again when it gets there. Both look at tickets, volumes, prices,
levels and the margin. Only the server knows what it is just carrying out, whether the market is open, and which ends of
orders it takes.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any

from tests._terminal import DAY, Terminal

BUY, SELL = 0, 1
TINY = 1e-9
# The texts that the demo account gave with its codes. Those of other codes were not seen, so they are empty here.
TEXTS = {
    0: "Done", 10009: "Request executed", 10013: "Invalid request", 10014: "Invalid volume", 10015: "Invalid price",
    10016: "Invalid stops", 10017: "Trade disabled", 10018: "Market closed", 10019: "No money",
    10022: "Invalid expiration", 10025: "No changes",
    10029: "Modification failed due to order or position being close to market",
    10030: "Unsupported filling mode", 10036: "Position doesn't exist", 10042: "Only long positions are allowed",
    10044: "Only position closing is allowed",
}


class Refusals(Terminal):
    """A part of the Broker in _broker.py, which has the settings and the state."""

    def _refusal(self, request: dict, *, at_server: bool) -> int:
        """The code with which the terminal refuses a request at once, or the server when it gets there, or 0."""
        action, (code, row) = request["action"], self._named(request, at_server=at_server)
        if code or at_server and (code := self.refuses(request)):
            return code
        if at_server and action == self.TRADE_ACTION_DEAL and not self.market_open:
            return self.TRADE_RETCODE_MARKET_CLOSED
        if not self.strict or action in (self.TRADE_ACTION_REMOVE, self.TRADE_ACTION_CLOSE_BY):
            return 0
        info = self.symbols[row.symbol if row else request["symbol"]]
        if code := self._broken_rule(request, row, info):
            return code
        return self.TRADE_RETCODE_INVALID_EXPIRATION if at_server and self._wrong_end(request, row, info) else 0

    def _named(self, request: dict, *, at_server: bool) -> tuple[int, Any]:
        """The position or waiting order that a request is about. A code says that it is gone, or being carried out."""
        row = None
        for name, kind in (("position", "positions"), ("position_by", "positions"), ("order", "orders")):
            if name not in request:
                continue
            if at_server and request[name] in {ticket for _at, ticket, _change in self._plans}:
                return self.TRADE_RETCODE_FROZEN, None
            rows = getattr(self, kind) if at_server else self._listed(kind)
            row = next((row for row in rows if row.ticket == request[name]), None)
            if row is None and at_server and kind == "positions":
                return self.TRADE_RETCODE_POSITION_CLOSED, None
            if row is None or kind == "orders" and row.type in (BUY, SELL):
                return self.TRADE_RETCODE_INVALID, None
        return 0, row

    def _broken_rule(self, request: dict, row: Any, info: Any) -> int:
        """What settings, quote or margin forbid. ``row`` is the position or waiting order that is meant."""
        action, (bid, ask) = request["action"], self._market(info.name)
        kind = request["type"] if row is None else row.type  # A change ignores the type that it names.
        sign, sl, tp = -1 if kind % 2 else 1, request.get("sl", 0.0), request.get("tp", 0.0)
        opens_at, price = (ask, bid) if sign > 0 else (bid, ask)  # A position is closed at the other price.
        if action == self.TRADE_ACTION_SLTP and max(abs(row.sl - sl), abs(row.tp - tp)) < TINY:
            return self.TRADE_RETCODE_NO_CHANGES
        if action in (self.TRADE_ACTION_DEAL, self.TRADE_ACTION_PENDING):
            if code := self._wrong_trade(request, row, info):
                return code
        if action in (self.TRADE_ACTION_PENDING, self.TRADE_ACTION_MODIFY):
            price = request["price"]
            limit = request.get("stoplimit", 0.0) if kind in (6, 7) else price
            passed = sign * (price - opens_at) * (1 if kind in (2, 3) else -1)  # Exactly at the market is fine.
            if not limit or passed > TINY or sign * (limit - price) > TINY:
                return self.TRADE_RETCODE_INVALID_PRICE
            price = limit
        least = info.trade_stops_level * info.point - TINY  # A stop may lie exactly at the price, a target may not.
        wrong = sl and sign * (price - sl) < least or tp and sign * (tp - price) < max(least, TINY)
        return self.TRADE_RETCODE_INVALID_STOPS if wrong else 0

    def _wrong_trade(self, request: dict, held: Any, info: Any) -> int:
        """Volumes, directions and ways to fill. ``held`` is the position that a request closes."""
        lots, side, deal = request["volume"], request["type"] % 2, request["action"] == self.TRADE_ACTION_DEAL
        most, steps = info.volume_max, lots / info.volume_step
        fits = lots >= info.volume_min - TINY and abs(steps - round(steps)) < 1e-6
        if held is not None:  # All of a position can be closed, also if that is less than the smallest volume.
            fits = fits or abs(lots - held.volume) < TINY
            most = most if self.netting else min(most, held.volume)  # On a netting account, more turns it round.
        if lots > most + TINY or not fits:
            return self.TRADE_RETCODE_INVALID_VOLUME
        if info.trade_mode == self.SYMBOL_TRADE_MODE_DISABLED:
            return self.TRADE_RETCODE_TRADE_DISABLED
        opposite = sum(row.volume for row in self.positions if row.symbol == info.name and row.type != side)
        reduces = held is not None or self.netting and deal and lots <= opposite + TINY
        if not reduces and (code := self._wrong_opening(lots, side, info)):
            return code
        if not deal:
            allowed = info.order_mode & {2: 2, 3: 2, 4: 4, 5: 4, 6: 8, 7: 8}[request["type"]]
            return 0 if allowed else self.TRADE_RETCODE_INVALID_ORDER
        flag = {0: 1, 1: 2, 2: 0, 3: 0}.get(request.get("type_filling", 0))
        if flag is None:
            return self.TRADE_RETCODE_INVALID
        return 0 if info.filling_mode & flag else self.TRADE_RETCODE_INVALID_FILL

    def _wrong_opening(self, lots: float, side: int, info: Any) -> int:
        """What forbids to open or enlarge a position."""
        code = {
            self.SYMBOL_TRADE_MODE_CLOSEONLY: self.TRADE_RETCODE_CLOSE_ONLY,
            self.SYMBOL_TRADE_MODE_LONGONLY: self.TRADE_RETCODE_LONG_ONLY if side == SELL else 0,
            self.SYMBOL_TRADE_MODE_SHORTONLY: self.TRADE_RETCODE_SHORT_ONLY if side == BUY else 0,
        }.get(info.trade_mode)
        if code:
            return code
        held = [row.volume for row in self.positions if row.symbol == info.name and row.type == side]
        waiting = [
            row.volume_current for row in self.orders
            if row.symbol == info.name and row.type > SELL and row.type % 2 == side
        ]
        if info.volume_limit and lots + sum(held) + sum(waiting) > info.volume_limit + TINY:
            return self.TRADE_RETCODE_LIMIT_VOLUME
        margin = self._margin((info.name, side, lots, self._market(info.name)[1] or info.price))
        return self.TRADE_RETCODE_NO_MONEY if margin > max(self.equity, self._margin()) else 0

    def _wrong_end(self, request: dict, order: Any, info: Any) -> bool:
        """An end has to lie a minute ahead after it was cut, or on a day that is not over. One that stays is fine."""
        if request["action"] not in (self.TRADE_ACTION_PENDING, self.TRADE_ACTION_MODIFY):
            return False
        kind, ends = request.get("type_time", 0), self._stored_end(request)
        if order is not None and (order.type_time, order.time_expiration) == (kind, ends):
            return False
        today = self._stored_end({"type_time": self.ORDER_TIME_DAY})
        first = {self.ORDER_TIME_SPECIFIED: self.now + 60, self.ORDER_TIME_SPECIFIED_DAY: today}.get(kind, 0)
        return not info.expiration_mode & 1 << kind or ends < first

    def _stored_end(self, request: dict) -> float:
        """The end of an order as the broker stores it: cut to the minute, or to the start of the day on its clock."""
        kind, raw = request.get("type_time", 0), request.get("expiration", 0)
        if self.cuts_ends:
            raw = {1: self.raw(self.now) // DAY * DAY, 2: raw // 60 * 60, 3: raw // DAY * DAY}.get(kind, 0)
        return raw and raw - self.offset(raw - self.offset(self.now))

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

    def _figures(self, margin: float) -> dict[str, float]:
        return {
            "balance": self.equity, "equity": self.equity, "profit": 0.0, "margin": margin,
            "margin_free": self.equity - margin, "margin_level": self.equity / margin * 100 if margin else 0.0,
        }

    def _margin(self, *trades: tuple[str, int, float, float]) -> float:
        """What the positions need, and new ``trades`` with them. What covers an opposite trade in the symbol is free."""
        legs: dict[str, list] = defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])  # lots and margin of both sides
        held = [(row.symbol, row.type, row.volume, row.price_open) for row in self.positions]
        for name, side, lots, price in (*held, *trades):
            leg = legs[name][side == SELL]
            leg[0], leg[1] = leg[0] + lots, leg[1] + self.order_calc_margin(BUY, name, lots, price)
        need = self.margin
        for sides in legs.values():
            (covered, _free), (lots, margin) = sorted(sides)
            need += margin * (lots - covered) / lots if lots else 0.0
        return round(need, self.currency_digits)

    def order_calc_margin(self, action, name, volume, price):
        if action not in (BUY, SELL):  # Like the package, which knows no margin of pending orders.
            return None
        return volume * self.symbols[name].trade_contract_size * price / self.leverage
