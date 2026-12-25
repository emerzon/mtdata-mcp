"""Markets whose volatility is known for each bar, and the public tool regime_detect on them."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from unittest.mock import patch

import numpy as np
import pandas as pd

from mtdata.core.regime import api
from mtdata.shared.constants import TIMEFRAME_SECONDS

LAST_OPEN = 1_766_400_000  # Monday, 2025-12-22 10:40 UTC, rounded down to the grid of each timeframe
PHASED = ("hmm", "gmm", "ms_ar", "clustering")
STATISTICAL = (*PHASED, "garch", "bocpd", "pelt")


def steps(*parts: tuple[int, float]) -> np.ndarray:
    """The size of each return, given as (bars, size) one after the other."""
    return np.concatenate([np.full(bars, size) for bars, size in parts])


class Market:
    """Bars around the clock whose returns have the given sizes. ``tails=4`` makes large moves as frequent as real ones."""

    def __init__(self, sizes, *, timeframe: str = "H1", seed: int = 1, tails: int | None = None, drift: float = 0.0):
        rng, self.sizes = np.random.default_rng(seed), np.asarray(sizes, dtype=float)
        shocks = rng.standard_normal(len(self.sizes))
        if tails:
            shocks = rng.standard_t(tails, len(self.sizes)) / np.sqrt(tails / (tails - 2))
        self.returns = self.sizes * (shocks + drift)
        self.timeframe, self.seconds = timeframe, TIMEFRAME_SECONDS[timeframe]
        closes = 100 * np.exp(np.concatenate(([0.0], np.cumsum(self.returns))))
        newest = LAST_OPEN // self.seconds * self.seconds
        self.times = newest - self.seconds * np.arange(len(closes) - 1, -1, -1)
        self.frame = pd.DataFrame({"time": self.times.astype(float), "close": closes})
        for column in ("open", "high", "low"):
            self.frame[column] = closes
        self.attributes: dict = {}
        self.loaded: list[int] = []

    def fetch(self, _symbol, _timeframe, count, *, start=None, end=None, **_options) -> pd.DataFrame:
        """Stand in for the loader: the newest bars before the end, or with a start all bars of the period."""
        rows = self.frame
        if end:
            rows = rows[rows["time"] + self.seconds <= pd.Timestamp(end).timestamp()]
        rows = rows[rows["time"] >= pd.Timestamp(start).timestamp()] if start else rows.iloc[-count:]
        self.loaded.append(len(rows))
        rows = rows.reset_index(drop=True)
        rows.attrs.update(self.attributes)
        return rows

    def opened(self, bar: int) -> str:
        """When the bar of this return opened, as requests and answers write it. The newest one is -1."""
        return pd.Timestamp(self.times[bar + 1 if bar >= 0 else bar], unit="s").strftime("%Y-%m-%dT%H:%MZ")

    def until(self, bar: int) -> Market:
        """The same market at the time when the bar of this return had just closed."""
        earlier = copy(self)
        earlier.frame = self.frame.iloc[:bar + 2 if bar >= 0 else len(self.frame) + bar + 1]
        return earlier

    @contextmanager
    def on_air(self, freshness: dict | None = None):
        """Within this block, regime_detect reads the bars of this market, also for reports and snapshots."""
        with (
            patch.object(api, "fetch_history_frame", self.fetch),
            patch.object(api, "ensure_mt5_connection_or_raise", lambda: None),
            patch.object(api, "resolve_public_symbol", lambda symbol, gateway=None: (symbol, None)),
            patch.object(api, "completed_bar_freshness_fields", lambda *_args, **_options: freshness or {}),
        ):
            yield

    def ask(self, method: str = "rule_based", *, freshness: dict | None = None, **request) -> dict:
        with self.on_air(freshness):
            return api.regime_detect(symbol="BTCUSD", timeframe=self.timeframe, method=method, json=True, **request)


def warnings(answer: dict) -> str:
    """All warnings of an answer in one text."""
    return " ".join(warning["message"] for warning in answer.get("warnings", []))
