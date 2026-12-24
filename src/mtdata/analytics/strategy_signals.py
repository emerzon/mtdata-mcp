"""Signals of the built-in strategies, decided when a bar is complete."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import pandas_ta_classic as ta

from ..shared.constants import DEFAULT_FAST_PERIOD, DEFAULT_SLOW_PERIOD
from ..utils.coercion import finite_real


@dataclass(frozen=True)
class StrategyRules:
    """A built-in strategy with its settings."""

    strategy: str
    fast_period: int = DEFAULT_FAST_PERIOD
    slow_period: int = DEFAULT_SLOW_PERIOD
    rsi_length: int = 14
    oversold: float = 30.0
    overbought: float = 70.0

    @property
    def uses_moving_averages(self) -> bool:
        return not self.strategy.startswith("rsi")

    @property
    def parameters(self) -> Dict[str, float]:
        """The settings that this strategy uses."""
        names = ("fast_period", "slow_period") if self.uses_moving_averages else ("rsi_length", "oversold", "overbought")
        return {name: getattr(self, name) for name in names}

    @property
    def required_bars(self) -> int:
        """Bars that must be complete before the first signal."""
        return self.slow_period if self.uses_moving_averages else self.rsi_length + 1

    @property
    def settled_bars(self) -> int:
        """Bars after which it no longer matters where the history starts.

        A simple average forgets old prices at once. The exponential averages in
        the EMA and the RSI fade them out slowly.
        """
        if not self.uses_moving_averages:
            return 10 * self.rsi_length
        return self.slow_period if self.strategy.startswith("sma") else 5 * self.slow_period

    def indicators(self, close: pd.Series) -> Dict[str, pd.Series]:
        """Indicator values at each close, missing until there are enough bars."""
        if not self.uses_moving_averages:
            # A price that has not moved at all is neither oversold nor overbought. The library has no value for it, or
            # 0 since version 0.9.
            moved = close.diff().abs().cumsum() > 0
            rsi = _indicator(ta.rsi, close, self.rsi_length).where(moved, 50.0)
            return {"rsi": rsi.where(np.arange(len(close)) >= self.rsi_length)}
        average = ta.sma if self.strategy.startswith("sma") else ta.ema
        return {
            "fast_ma": _indicator(average, close, self.fast_period),
            "slow_ma": _indicator(average, close, self.slow_period),
        }

    def positions(self, close: pd.Series) -> pd.Series:
        """Wanted position at each close: 1 long, -1 short, 0 none, missing at the start."""
        values = self.indicators(close)
        if self.uses_moving_averages:
            wanted = np.sign(values["fast_ma"] - values["slow_ma"])
        else:
            rsi = values["rsi"]
            wanted = ((rsi < self.oversold).astype(float) - (rsi > self.overbought)).where(rsi.notna())
        return wanted.rename("position")

    def latest(self, close: pd.Series) -> Dict[str, float]:
        """Indicator values at the last close."""
        values = {name: finite_real(float(series.iloc[-1])) for name, series in self.indicators(close).items()}
        return {name: value for name, value in values.items() if value is not None}


def _indicator(function: Callable[..., Optional[pd.Series]], close: pd.Series, length: int) -> pd.Series:
    values = function(close, length=length)
    # The library returns nothing for a history that is shorter than the indicator.
    return pd.Series(np.nan, index=close.index) if values is None else values


def entry_events(positions: pd.Series) -> pd.Series:
    """Keep the bars on which a new position starts and set the others to 0."""
    previous = positions.shift(1)
    started = previous.notna() & (positions != previous)
    return positions.where(started | positions.isna(), 0.0)
