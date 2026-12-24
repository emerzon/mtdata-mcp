"""A made-up terminal behind the real loader and gateway, for the tools that find price levels."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from mtdata.bootstrap.settings import mt5_config
from mtdata.shared.constants import TIMEFRAME_MAP, TIMEFRAME_SECONDS
from mtdata.utils import mt5

HOUR = 3600
_TICK = np.dtype([
    ("time", "i8"), ("bid", "f8"), ("ask", "f8"), ("last", "f8"), ("volume", "u8"), ("time_msc", "i8"),
    ("flags", "u4"), ("volume_real", "f8"),
])
_TIMEFRAMES = {code: name for name, code in TIMEFRAME_MAP.items()}


def bars_from(closes: Sequence[float], *, start: float = 0, step: int = HOUR, wick: float = 0.0) -> pd.DataFrame:
    """Bars that open where the previous one closed, with a wick of the same size on both ends."""
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate((closes[:1], closes[:-1]))
    return pd.DataFrame({
        "time": start + step * np.arange(len(closes), dtype=float),
        "open": opens,
        "high": np.maximum(opens, closes) + wick,
        "low": np.minimum(opens, closes) - wick,
        "close": closes,
        "tick_volume": 100,
        "spread": 0,
        "real_volume": 0,
    })


def legs(turns: Sequence[float], *, bars: int = 10) -> np.ndarray:
    """Closes that run in a straight line from one turning point to the next."""
    pieces = [np.linspace(a, b, bars, endpoint=False) for a, b in zip(turns, turns[1:])]
    return np.concatenate([*pieces, turns[-1:]])


class Terminal:
    """Serves one symbol that trades day and night. The price path ends in the bar that is forming now,
    or ``ended`` seconds earlier.

    The last quote is ``quote_age`` seconds old, or newer than now if that is negative; without ``quoted``
    there are no ticks at all.
    ``delayed[timeframe] = (bars, answers)`` leaves the newest bars out of the first answers,
    like a terminal that still has to download them. ``requests`` keeps what was asked for.
    """

    def __init__(
        self, closes: Sequence[float], *, step: int = HOUR, spread: float = 0.02, ended: int = 0, **contract: Any,
    ):
        now = time.time() - ended
        # A few bars after the current one keep a test alive that runs across the end of a bar.
        path = np.concatenate((np.asarray(closes, dtype=float), np.repeat(closes[-1], 3)))
        first = (now // step - len(closes) + 1) * step
        self.path = bars_from(path, start=first, step=step)
        self.bid = round(float(closes[-1]), contract.get("digits", 2))
        self.ask = self.bid + spread
        self.last = 0.0
        self.quoted, self.ended, self.quote_age = True, ended, 0.0
        self.delayed: Dict[str, Tuple[int, int]] = {}
        self.requests: List[Tuple[str, str, int]] = []
        self.bars: Dict[str, pd.DataFrame] = {}
        self.info = SimpleNamespace(**{
            "name": "BTCUSD", "path": "", "visible": True, "select": True, "chart_mode": 0, "point": 0.01,
            "digits": 2, "trade_tick_size": 0.01, "trade_mode": 4, "time": int(now), **contract,
        })

    def timeframe(self, name: str) -> pd.DataFrame:
        """The bars of one timeframe, including the one that is forming."""
        if name not in self.bars:
            opened = self.path["time"] // TIMEFRAME_SECONDS[name] * TIMEFRAME_SECONDS[name]
            grouped = self.path.assign(time=opened).groupby("time", as_index=False)
            self.bars[name] = grouped.agg({
                "open": "first", "high": "max", "low": "min", "close": "last",
                "tick_volume": "sum", "spread": "min", "real_volume": "sum",
            })
        return self.bars[name]

    def _answer(self, code: Any, wanted: Callable[[pd.DataFrame], pd.DataFrame]) -> Any:
        name = _TIMEFRAMES[code]
        bars = self.timeframe(name)
        bars = bars[bars["time"] <= time.time()]
        missing, answers = self.delayed.get(name, (0, 0))
        if answers > 0:
            self.delayed[name] = (missing, answers - 1)
            bars = bars.iloc[:-missing]
        rows = wanted(bars)
        self.requests.append(("bars", name, len(rows)))
        return rows.to_records(index=False)

    def copy_rates_from(self, _symbol: str, code: Any, until: Any, count: int) -> Any:
        return self._answer(code, lambda bars: bars[bars["time"] <= until.timestamp()].iloc[-count:])

    def copy_rates_range(self, _symbol: str, code: Any, start: Any, end: Any) -> Any:
        return self._answer(code, lambda bars: bars[bars["time"].between(start.timestamp(), end.timestamp())])

    def copy_ticks_range(self, _symbol: str, start: Any, end: Any, _flags: Any) -> Any:
        """As many ticks per minute as the bar counts, spread evenly over the minute and its prices.

        They end before the quote. A newer tick would replace it.
        """
        bars = self.timeframe("M1")
        first, last = start.timestamp(), min(end.timestamp(), time.time() - 1 - abs(self.quote_age))
        bars = bars[(bars["time"] > first - 60) & (bars["time"] <= last)]
        count = bars["tick_volume"].to_numpy(dtype=int)
        at = np.repeat(np.arange(len(bars)), count)
        step = np.arange(len(at)) - np.repeat(np.cumsum(count) - count, count)
        low, high = bars["low"].to_numpy()[at], bars["high"].to_numpy()[at]
        ticks = np.zeros(len(at), _TICK)
        ticks["time_msc"] = (bars["time"].to_numpy()[at] + step * 60 / count[at]) * 1000
        ticks["time"] = ticks["time_msc"] // 1000
        # Like at a broker, prices are whole points.
        ticks["bid"] = np.round((low + (high - low) * (step * 7 % 11) / 10) / self.info.point) * self.info.point
        ticks["ask"] = ticks["bid"] + (self.ask - self.bid)
        ticks["flags"] = 6
        ticks = ticks[self.quoted & (ticks["time_msc"] >= first * 1000) & (ticks["time_msc"] <= last * 1000)]
        self.requests.append(("ticks", f"{(last - first) / 60:.0f} minutes", len(ticks)))
        return ticks

    def symbol_info_tick(self, _symbol: str) -> Any:
        if not self.quoted:
            return None
        quoted_at = time.time() - self.ended - self.quote_age
        return SimpleNamespace(
            time=int(quoted_at), time_msc=int(quoted_at * 1000), bid=self.bid, ask=self.ask, last=self.last, volume=0,
            volume_real=0.0, flags=6,
        )

    def plug_in(self, module: Any, monkeypatch: Any) -> "Terminal":
        """Answer in place of the MetaTrader5 stub that the ``mt5_module`` fixture installed."""
        module.symbol_info.side_effect = lambda name: self.info if name == self.info.name else None
        module.symbol_info_tick.side_effect = self.symbol_info_tick
        module.symbols_get.side_effect = lambda *_args, **_kwargs: (self.info,)
        module.symbol_select.return_value = True
        module.copy_rates_from.side_effect = self.copy_rates_from
        module.copy_rates_range.side_effect = self.copy_rates_range
        module.copy_ticks_range.side_effect = self.copy_ticks_range
        module.last_error.return_value = (1, "ok")
        for tool in ("pivot", "volume_profile"):
            monkeypatch.setattr(f"mtdata.core.{tool}.ensure_mt5_connection_or_raise", lambda: None)
        monkeypatch.setattr(mt5, "_MT5_READ_MIN_SPACING", 0.0)
        mt5_config.client_tz_name = mt5_config.server_tz_name = "UTC"
        mt5.clear_symbol_info_cache()
        mt5.clear_mt5_timestamp_mode_cache()
        return self
