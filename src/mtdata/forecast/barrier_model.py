"""Prices as one method expects them, ready to score TP/SL pairs. All barrier tools share it."""

from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from .barrier_analytic import score_exactly
from .barrier_calibration import BarHistory, PastTrend, PathInputs, path_inputs
from .barrier_constants import EXACT_METHOD
from .barrier_entries import pending_paths
from .barrier_outcomes import PairOutcomes
from .barrier_paths import PathSample, normalize_seed, simulate
from .requests import BarrierEntry


@dataclass(frozen=True)
class BarrierModel:
    """What one method learned from one history. ``sample`` is None if results are exact."""

    method: str
    inputs: PathInputs
    past_trend: PastTrend
    sample: Optional[PathSample] = None
    # What the simulators say about themselves, and what became of a pending order.
    runs: list[dict[str, Any]] = field(default_factory=list)
    fills: Optional[dict[str, Any]] = None

    @property
    def exact(self) -> bool:
        return self.sample is None

    @property
    def price_drift(self) -> float:
        """Growth of the average price per bar, as a log ratio."""
        return self.sample.price_drift if self.inputs.price_drift is None else self.inputs.price_drift

    def with_trend(self, price_drift: float) -> "BarrierModel":
        sample = self.sample and self.sample.with_trend(price_drift)
        return replace(self, inputs=self.inputs.with_trend(price_drift), sample=sample)

    def with_volatility(self, factor: float) -> "BarrierModel":
        """The same trend, with larger or smaller moves."""
        drift = self.price_drift
        sample = self.sample and self.sample.with_volatility(factor).with_trend(drift)
        return replace(self, inputs=self.inputs.with_volatility(factor), sample=sample)

    def score(self, tp: Any, sl: Any, *, anchor: float, entry: float, cost: float = 0.0) -> PairOutcomes:
        """Trade TP/SL prices from ``entry`` while the price at which they are closed starts at ``anchor``."""
        prices = {"tp": np.atleast_1d(np.asarray(tp, dtype=float)), "sl": np.atleast_1d(np.asarray(sl, dtype=float))}
        if self.sample is not None:
            return self.sample.score(anchor=anchor, entry=entry, cost=cost, **prices)
        return score_exactly(
            anchor=anchor, entry=entry, cost=cost, mu=self.inputs.mu, sigma=self.inputs.sigma,
            shares=self.inputs.shares, **prices,
        )


def learn(
    method: str, params: dict[str, Any], history: BarHistory, horizon: int, *, n_sims: int = 10_000, seed: int = 0,
    n_seeds: int = 1, order: Optional[BarrierEntry] = None, gap_aware_stops: bool = False,
) -> BarrierModel:
    """Fit ``method`` to a history. A pending ``order`` is followed until it fills, then for ``horizon`` bars."""
    wait = order.expiry_bars if order else 0
    inputs = path_inputs(method, params, history, horizon=horizon + wait)
    model = BarrierModel(method, inputs, history.trend)
    bridge = method == EXACT_METHOD
    if bridge and not wait and not gap_aware_stops:
        return model
    closes, runs = simulate(
        method, history, inputs, horizon=horizon + wait, n_sims=n_sims, seed=seed, params=params, n_seeds=n_seeds,
    )
    sigma = inputs.sigma * np.sqrt(inputs.shares) if bridge else None
    fills = None
    if wait:
        closes, bars, fills = pending_paths(closes, order, bid=float(history.closes[-1]), horizon=horizon)
        sigma = None if sigma is None else sigma[bars]
    draws = np.random.RandomState(normalize_seed(seed, 7)).rand(*closes.shape) if bridge else None
    return replace(model, sample=PathSample(closes, sigma, draws, gap_aware_stops), runs=runs, fills=fills)
