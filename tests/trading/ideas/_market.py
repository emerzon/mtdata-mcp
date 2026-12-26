"""Bars of a known volatility for the made-up broker, and the composer on top of the real tools."""

from __future__ import annotations

from typing import Any

import numpy as np

from tests._terminal import RATES, SECONDS
from tests.trading._broker import Broker

H1, D1 = 16385, 16408
HOURLY_MOVE = 0.001


def add_bars(
    broker: Broker, name: str = "EURUSD", timeframe: int = H1, *, count: int = 2_200, move: float = HOURLY_MOVE, spread: int = 10,
) -> Broker:
    """Closes that wander at random. The last complete bar closes at the present price of the symbol."""
    step, price = SECONDS[timeframe], broker.symbols[name].price
    walk = np.cumsum(np.random.default_rng(7).normal(0.0, move, count))
    rows = np.zeros(count + 1, RATES)
    rows["time"] = broker.raw(broker.now) // step * step - step * np.arange(count, -1, -1)
    closes = np.append(price * np.exp(walk - walk[-1]), price)  # The one that is forming has not moved yet.
    opens = np.append(closes[0], closes[:-1])
    rows["open"], rows["close"] = opens, closes
    rows["high"], rows["low"] = np.maximum(opens, closes), np.minimum(opens, closes)
    rows["tick_volume"], rows["spread"] = 100, spread
    broker.bars[name, timeframe] = rows
    return broker


def compose(symbol: str = "EURUSD", **request: Any) -> dict[str, Any]:
    """The answer of trade_idea_compose before it is shaped for a client."""
    from mtdata.core.trading import trade_idea_compose
    from mtdata.core.trading.ideas_requests import TradeIdeaComposeRequest

    return trade_idea_compose(request=TradeIdeaComposeRequest(symbol=symbol, **request), __cli_raw=True)


def as_client(raw: dict[str, Any], detail: str = "compact") -> dict[str, Any]:
    from mtdata.core._mcp_tools import shape_public_tool_output

    return shape_public_tool_output(raw, tool_name="trade_idea_compose", detail=detail)
