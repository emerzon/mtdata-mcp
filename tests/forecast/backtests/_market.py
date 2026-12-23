"""Backtests on a made-up market, whose bars come through the real history loader."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from mtdata.forecast import backtest, backtest_engine, volatility
from mtdata.services.data_service import NoHistory, fetch_history_frame
from mtdata.utils.time import format_epoch_utc
from tests.analytics.strategies._broker import (  # noqa: F401
    HOUR,
    MONDAY,
    Broker,
    bars_from,
    random_walk,
)


def at(hours: float) -> str:
    """The time this many hours after the first bar."""
    return str(format_epoch_utc(MONDAY + HOUR * hours, timespec="seconds"))


class Market:
    """Serves bars of one symbol by timeframe, and keeps what was asked for."""

    def __init__(self, monkeypatch, *, spread_bps: Any = 1.0, **bars: pd.DataFrame) -> None:
        self.brokers = {timeframe: Broker(frame, spread_bps) for timeframe, frame in bars.items()}
        self.requests: List[Dict[str, Any]] = []
        monkeypatch.setattr(backtest_engine, "_fetch_history", self.fetch)
        monkeypatch.setattr(volatility, "fetch_history_frame", self.fetch)

    def fetch(self, symbol: str, timeframe: str, count: int, as_of: Any = None, **bounds: Any) -> pd.DataFrame:
        self.requests.append({"timeframe": timeframe, "count": count, "as_of": as_of, **bounds})
        bounds.pop("gateway", None)
        if timeframe not in self.brokers:
            raise NoHistory(f"No data is available for {symbol} {timeframe}")
        return fetch_history_frame(symbol, timeframe, count, as_of, gateway=self.brokers[timeframe], **bounds)

    def test(self, **settings: Any) -> Dict[str, Any]:
        """Run a backtest that pays no commission, unless told otherwise."""
        timeframe = settings.setdefault("timeframe", next(iter(self.brokers)))
        settings = {"commission_bps_per_side": 0.0, "gateway": self.brokers[timeframe], **settings}
        return backtest.forecast_backtest("TEST", **settings)


def hourly(monkeypatch, count: int = 1_500, *, seed: int = 0, **settings: Any) -> Market:
    """A market whose hourly prices wander at random."""
    return Market(monkeypatch, H1=bars_from(random_walk(count, seed=seed)), **settings)


def rising(monkeypatch, count: int = 1_500, *, noise: float = 0.0002) -> Market:
    """A market that gains 0.1% every hour, give or take a little."""
    steps = np.random.default_rng(3).normal(0.001, noise, count)
    return Market(monkeypatch, H1=bars_from(100.0 * np.exp(np.cumsum(steps))))
