"""Distances of TP and SL that a search tries, and the prices that they stand for."""

from dataclasses import dataclass
from itertools import product
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..utils.barriers import resolve_barrier_prices
from .barrier_calibration import BarHistory
from .barrier_costs import TradeCosts
from .barrier_settings import SearchSettings

# Lowest TP, highest TP, TP levels, lowest SL, highest SL, SL levels; distances in percent.
_PRESETS = {
    "scalp": (0.08, 0.60, 7, 0.20, 1.20, 7),
    "intraday": (0.25, 1.50, 7, 0.25, 2.50, 9),
    "swing": (0.60, 3.50, 7, 0.50, 4.50, 8),
    "position": (1.00, 8.00, 8, 0.75, 6.00, 8),
}
# Stops start a little closer than targets.
_STOP_START = 0.8


@dataclass(frozen=True)
class Geometry:
    """How distances in ``mode`` units become prices that can be traded."""

    costs: TradeCosts
    long: bool
    mode: str
    tick_size: Optional[float]
    pip_size: Optional[float]

    @property
    def unit(self) -> float:
        """Price change of one distance unit."""
        return {"pct": self.costs.entry_price / 100, "ticks": self.tick_size, "pips": self.pip_size}[self.mode]

    @property
    def units_per_pct(self) -> float:
        return self.costs.entry_price / 100 / self.unit

    def table(self, pairs: Iterable[tuple[float, float]]) -> pd.DataFrame:
        """Tradable pairs with their prices. ``tp`` and ``sl`` are the distances after rounding to ticks.

        Different distances can round to the same prices, which are listed once. Pairs with
        a level inside the spread or below zero are left out.
        """
        entry, closing = self.costs.entry_price, self.costs.closing_price
        suffix = {"pct": "pct", "ticks": "ticks", "pips": "pips"}[self.mode]
        rows: dict[tuple[float, float], tuple[float, ...]] = {}
        for tp, sl in pairs:
            tp_price, sl_price = resolve_barrier_prices(
                price=entry, direction="long" if self.long else "short", tick_size=self.tick_size,
                pip_size=self.pip_size, **{f"tp_{suffix}": tp, f"sl_{suffix}": sl},
            )
            if tp_price is None or not min(tp_price, sl_price) < closing < max(tp_price, sl_price):
                continue
            distances = abs(tp_price - entry) / self.unit, abs(sl_price - entry) / self.unit
            rows.setdefault((tp_price, sl_price), (*distances, distances[0] / distances[1], tp_price, sl_price))
        return pd.DataFrame(rows.values(), columns=["tp", "sl", "rr", "tp_price", "sl_price"], dtype=float)


def smallest_distance(settings: SearchSettings, geometry: Geometry) -> float:
    """Distance below which a level would mostly pay for the costs."""
    given = {"pct": settings.min_barrier_pct, "pips": settings.min_barrier_pips, "ticks": settings.min_barrier_ticks}
    own = f"min_barrier_{geometry.mode}"
    wrong = [f"min_barrier_{unit}" for unit, value in given.items() if value is not None and unit != geometry.mode]
    if wrong:
        raise ValueError(f"{', '.join(wrong)} cannot be used with mode={geometry.mode}. Use {own}.")
    costs = settings.min_barrier_multiplier * geometry.costs.total * geometry.units_per_pct
    return max(given[geometry.mode] or 0.0, costs)


def _limits(
    settings: SearchSettings, lowest: str, highest: str, usual: tuple[float, float] = (1.0, 1.0),
) -> tuple[float, float]:
    """Two limits of the user. A missing one comes from the usual range, but never crosses the other."""
    low, high = getattr(settings, lowest), getattr(settings, highest)
    ratio = usual[1] / usual[0]
    if low is None:
        low = usual[0] if high is None else min(usual[0], high / ratio)
    if high is None:
        high = max(usual[1], low * ratio)
    if low > high:
        raise ValueError(f"{lowest} ({low:g}) is larger than {highest} ({high:g}).")
    return low, high


def candidate_pairs(
    settings: SearchSettings, geometry: Geometry, history: BarHistory, horizon: int,
) -> list[tuple[float, float]]:
    """Pairs of distances to try, scaled only with the bars in ``history``."""
    style = settings.style
    tp_steps, sl_steps = settings.steps()
    per_pct = geometry.units_per_pct
    smallest = smallest_distance(settings, geometry)
    if style == "preset":
        tp_low, tp_high, tp_steps, sl_low, sl_high, sl_steps = _PRESETS[settings.preset]
        tp, sl = (tp_low * per_pct, tp_high * per_pct), (sl_low * per_pct, sl_high * per_pct)
    else:
        if settings.vol_window is None:
            per_bar = history.volatility(horizon)
        else:
            per_bar = float(np.std(history.returns[-settings.vol_window:], ddof=1))
        # Typical move until the horizon. Closer than a few ticks, levels are all the same.
        move = 100 * per_pct * per_bar * float(np.sqrt(horizon))
        tick = geometry.tick_size / geometry.unit if geometry.tick_size else 0.0
        floor = max(smallest, 2 * tick, settings.vol_floor_pct * per_pct, settings.vol_floor_ticks * tick)
        nearest, farthest = _limits(settings, "vol_min_mult", "vol_max_mult")
        tp_start, sl_start = max(floor, move * nearest), max(floor, move * nearest * _STOP_START)
        tp = tp_start, max(1.1 * tp_start, move * farthest)
        sl = sl_start, max(1.1 * sl_start, move * nearest * _STOP_START * settings.vol_sl_multiplier)
        if style != "volatility":
            tp = _limits(settings, "tp_min", "tp_max", tp)
            sl = _limits(settings, "sl_min", "sl_max", sl)
    stops = np.linspace(*sl, sl_steps)
    if style == "ratio":
        ratios = np.linspace(*_limits(settings, "ratio_min", "ratio_max"), tp_steps)
        pairs = [(stop * ratio, stop) for stop in stops for ratio in ratios]
    else:
        pairs = list(product(np.linspace(*tp, tp_steps), stops))
    kept = [(float(target), float(stop)) for target, stop in pairs if min(target, stop) >= smallest * (1 - 1e-9)]
    if not kept:
        raise ValueError(
            f"No pair has both levels at least {smallest:.4g} {geometry.mode} away, the smallest distance that the settings "
            f"allow ({settings.min_barrier_multiplier:g} times the costs, or min_barrier_{geometry.mode}). Try wider levels."
        )
    return kept
