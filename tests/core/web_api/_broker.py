"""A made-up terminal with an account, positions and orders, and a program on the same computer that calls the API."""

from __future__ import annotations

import time
from collections import namedtuple
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from mtdata.core import web_api
from mtdata.utils import mt5

from ...levels._terminal import Terminal

Position = namedtuple(
    "Position", "ticket time time_msc type magic identifier volume price_open sl tp price_current swap profit symbol comment"
)
Order = namedtuple(
    "Order",
    "ticket time_setup time_setup_msc time_expiration type type_time state magic volume_initial volume_current"
    " price_open price_stoplimit sl tp price_current symbol comment",
)
KINDS = ("BUY", "SELL", "BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "BUY_STOP_LIMIT", "SELL_STOP_LIMIT")


def local_client(app: Any = web_api.app, **settings: Any) -> TestClient:
    """Calls the API like a program on the same computer: by the address 127.0.0.1 and without a token."""
    return TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50_000), **settings)


class Broker(Terminal):
    """Lists positions and orders from old to new. ``up`` tells whether the terminal answers at all."""

    def __init__(self, closes: Any, **settings: Any):
        super().__init__(closes, **{"description": "Bitcoin", **settings})
        self.up = True
        self.positions: list = []
        self.orders: list = []

    def open(self, ticket: int, side: str, price: float, *, sl: float = 0.0, tp: float = 0.0) -> None:
        at = int(time.time()) - 3600 + len(self.positions)
        self.positions.append(Position(
            ticket, at, at * 1000, KINDS.index(side), 0, ticket, 0.1, price, sl, tp, self.bid, 0.0, 0.0,
            self.info.name, "",
        ))

    def place(self, ticket: int, kind: str, price: float, *, limit_price: float = 0.0) -> None:
        at = int(time.time()) - 3600 + len(self.orders)
        self.orders.append(Order(
            ticket, at, at * 1000, 0, KINDS.index(kind), 0, 1, 0, 0.1, 0.1, price, limit_price, 0.0, 0.0, self.bid,
            self.info.name, "",
        ))

    def copy_rates_from_pos(self, _symbol: str, code: Any, start: int, count: int) -> Any:
        return self._answer(code, lambda bars: bars.iloc[::-1].iloc[start:start + count].iloc[::-1])

    def _if_up(self, answer: Any) -> Any:
        return lambda *_args, **_kwargs: answer() if self.up else None

    def _if_known(self, answer: Any) -> Any:
        return lambda name, *args: answer(name, *args) if self.up and name == self.info.name else None

    def plug_in(self, module: Any, monkeypatch: Any) -> "Broker":
        super().plug_in(module, monkeypatch)
        for tool in ("pivot", "volume_profile"):
            monkeypatch.setattr(f"mtdata.core.{tool}.ensure_mt5_connection_or_raise", mt5.ensure_mt5_connection_or_raise)
        for name in (
            "copy_rates_from", "copy_rates_from_pos", "copy_rates_range", "copy_ticks_range", "symbol_info_tick",
        ):
            getattr(module, name).side_effect = self._if_known(getattr(self, name))
        module.symbol_info.side_effect = self._if_known(lambda _name: self.info)
        module.symbol_select.side_effect = lambda name, *_: self.up and name == self.info.name
        module.symbols_get.side_effect = self._if_up(lambda: (self.info,))
        module.initialize.side_effect = lambda *_args, **_kwargs: self.up
        module.terminal_info.side_effect = self._if_up(lambda: SimpleNamespace(
            connected=True, company="Broker", trade_allowed=True, tradeapi_disabled=False,
        ))
        module.account_info.side_effect = self._if_up(lambda: SimpleNamespace(
            login=1, trade_mode=0, leverage=30, balance=10_000.0, equity=10_000.0, profit=0.0, margin=0.0,
            margin_free=10_000.0, margin_level=0.0, currency="USD", server="Demo", company="Broker", name="Tester",
            trade_allowed=True, trade_expert=True, margin_mode=2,
        ))
        module.positions_get.side_effect = self._if_up(lambda: tuple(self.positions))
        module.orders_get.side_effect = self._if_up(lambda: tuple(self.orders))
        return self
