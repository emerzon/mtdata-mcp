"""A made-up broker that serves bars, quotes, contract details and past deals."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

HOUR = 3600
# 2024-01-01 00:00 UTC, a Monday.
MONDAY = 1_704_067_200


def bars_from(closes, *, start=MONDAY, step=HOUR, spread=0) -> pd.DataFrame:
    """Bars that open where the previous one closed."""
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate((closes[:1], closes[:-1]))
    return pd.DataFrame({
        "time": start + step * np.arange(len(closes), dtype=float),
        "open": opens,
        "high": np.maximum(opens, closes),
        "low": np.minimum(opens, closes),
        "close": closes,
        "tick_volume": 100,
        "spread": spread,
        "real_volume": 0,
    })


def random_walk(count: int, *, seed: int = 0, step: float = 0.002) -> np.ndarray:
    return 100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, step, count)))


class Broker:
    """Behaves like a terminal whose clock runs in UTC.

    ``spread_bps`` is the spread of a quote at the open of every bar: one value,
    one value per bar, or None for a broker that stores no past quotes.
    """

    COPY_TICKS_INFO = 1

    def __init__(self, bars: pd.DataFrame, spread_bps=None, **contract):
        self.bars = bars
        self.quotes = []
        if spread_bps is not None:
            asks = bars["open"] * (1.0 + np.broadcast_to(spread_bps, len(bars)) / 10_000.0)
            self.quotes = list(zip(bars["time"], bars["open"], asks))
        self.quote_requests = []
        self.tick = None
        self.deals = []
        self.info = SimpleNamespace(**{
            "name": "TEST",
            "path": "",
            "visible": True,
            "chart_mode": 0,
            "point": 0.01,
            "digits": 2,
            "trade_tick_size": 0.01,
            "trade_tick_value": 1.0,
            "trade_contract_size": 100.0,
            "currency_base": "TST",
            "currency_profit": "USD",
            "currency_margin": "TST",
            "swap_mode": 0,
            "swap_long": 0.0,
            "swap_short": 0.0,
            "swap_rollover3days": 3,
            **contract,
        })

    def symbols_get(self, *_args, **_kwargs):
        return [self.info]

    def symbol_info(self, name):
        return self.info if name == self.info.name else None

    def symbol_info_tick(self, _name):
        return self.tick

    def symbol_select(self, name, _enable=True):
        return name == self.info.name

    def last_error(self):
        return (0, "")

    def copy_rates_from_pos(self, _symbol, _timeframe, start, count):
        return self._rows(self.bars.iloc[-count:] if not start else self.bars.iloc[-count - start: -start])

    def copy_rates_from(self, _symbol, _timeframe, until, count):
        return self._rows(self.bars[self.bars["time"] <= until.timestamp()].iloc[-count:])

    def copy_rates_range(self, _symbol, _timeframe, start, end):
        return self._rows(self.bars[self.bars["time"].between(start.timestamp(), end.timestamp())])

    def copy_ticks_from(self, _symbol, start, count, _flags):
        self.quote_requests.append(start.timestamp())
        later = [quote for quote in sorted(self.quotes) if quote[0] >= start.timestamp()]
        return [{"time": int(time), "time_msc": int(time * 1000), "bid": bid, "ask": ask} for time, bid, ask in later[:count]]

    def history_deals_get(self, _start, _end, group=None):
        return tuple(self.deals)

    @staticmethod
    def _rows(bars):
        return bars.to_records(index=False)
