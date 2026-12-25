"""Markets whose volatility is known for each bar, and the public tool regime_detect on them."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd

from mtdata.core.regime import api
from mtdata.shared.constants import TIMEFRAME_SECONDS

LAST_OPEN = 1_766_400_000  # Monday, 2025-12-22 10:40 UTC, rounded down to the grid of each timeframe
STATISTICAL = ("hmm", "gmm", "ms_ar", "clustering", "garch", "bocpd", "pelt")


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
        self.requests: list[dict] = []

    def fetch(self, symbol, timeframe, need, as_of=None, *, start=None, end=None, **_options) -> pd.DataFrame:
        """Stand in for the loader: the newest bars before the end, or with a start all bars of the period."""
        self.requests.append({"need": need, "start": start, "end": end})
        rows = self.frame
        if end:
            rows = rows[rows["time"] + self.seconds <= pd.Timestamp(end, tz="UTC").timestamp()]
        rows = rows[rows["time"] >= pd.Timestamp(start, tz="UTC").timestamp()] if start else rows.iloc[-need:]
        return rows.reset_index(drop=True)

    def opened(self, bar: int) -> str:
        """The time that an answer gives for the bar of this return."""
        return pd.Timestamp(self.times[bar + 1], unit="s").strftime("%Y-%m-%dT%H:%MZ")

    def ask(self, method: str = "rule_based", **request) -> dict:
        with (
            patch.object(api, "_fetch_history", self.fetch),
            patch.object(api, "ensure_mt5_connection_or_raise", lambda: None),
            patch.object(api, "resolve_public_symbol", lambda symbol, gateway=None: (symbol, None)),
            patch.object(api, "completed_bar_freshness_fields", lambda *_args, **_options: {}),
        ):
            return api.regime_detect(
                symbol="BTCUSD", timeframe=self.timeframe, method=method, json=True, **request,
            )
