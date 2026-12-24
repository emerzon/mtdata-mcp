"""Simulated prices, for the methods and entries that have no exact solution."""

import math
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np

from .barrier_bridge import joint_hits, level_hits, uses_joint
from .barrier_calibration import GBM_METHODS, BarHistory, PathInputs, with_drift
from .barrier_constants import EXACT_METHOD
from .barrier_outcomes import PairOutcomes, log_growth
from .common import annualization_context
from .monte_carlo import (
    path_groups,
    simulate_bootstrap_mc,
    simulate_garch_mc,
    simulate_gbm_mc,
    simulate_heston_mc,
    simulate_hmm_mc,
    simulate_jump_diffusion_mc,
    with_price_drift,
)

_SEED_MODULUS = 2**32


def normalize_seed(seed: Any, offset: int = 0) -> int:
    return (int(seed) + offset) % _SEED_MODULUS


def _run(
    method: str, closes: np.ndarray, history: BarHistory, inputs: PathInputs, params: dict[str, Any], **shared: Any,
) -> dict[str, Any]:
    """Run one simulator. ``shared`` holds what all of them take: horizon, paths and seed."""
    shared["price_drift"] = inputs.price_drift
    if method == EXACT_METHOD:
        # As in the exact law, trend and volatility follow the hours.
        shared["price_drift"] = inputs.price_drift * inputs.shares
        return simulate_gbm_mc(closes, mu=inputs.mu, sigma=inputs.sigma_by_bar, **shared)
    if method == "mc_gbm":
        return simulate_gbm_mc(closes, mu=inputs.mu, sigma=inputs.sigma, **shared)
    if method == "hmm_mc":
        return simulate_hmm_mc(closes, n_states=int(params.get("n_states") or 2), **shared)
    if method == "garch":
        return simulate_garch_mc(closes, p_order=int(params.get("p", 1)), q_order=int(params.get("q", 1)), **shared)
    if method == "bootstrap":
        block_size = params.get("block_size")
        return simulate_bootstrap_mc(closes, block_size=int(block_size) if block_size else None, **shared)
    if method == "heston":
        bars, _ = annualization_context(
            history.timeframe, history.symbol, observed_times=history.times, observed_timeframe=history.timeframe,
        )
        given = {name: params.get(name) for name in ("kappa", "theta", "xi", "rho", "v0")}
        return simulate_heston_mc(closes, bars_per_year=bars, **given, **shared)
    if method == "jump_diffusion":
        given = {name: params.get(name) for name in ("jump_mu", "jump_sigma")}
        return simulate_jump_diffusion_mc(
            closes, jump_lambda=params.get("jump_lambda", params.get("lambda")),
            jump_threshold=float(params.get("jump_threshold", 3.0)), **given, **shared,
        )
    raise ValueError(f"No simulator for method {method}.")


def _at_coming_hours(closes: np.ndarray, inputs: PathInputs) -> np.ndarray:
    """The history as it would look if its bars had fallen into the hours ahead.

    Simulators do not know that some hours are busier than others. On past prices this
    cut the squared error of their odds by 1 to 6% on H1, 3 to 7% on M15 and 6 to 8% on
    M5. Giving every coming bar its own hour as well made them slightly worse, because
    they only see closes.
    """
    returns = np.diff(np.log(closes))
    mean = returns.mean()
    moves = mean + (returns - mean) / inputs.past_sizes * math.sqrt(np.mean(inputs.coming_sizes**2))
    return closes[-1] * np.exp(np.concatenate(([0.0], np.cumsum(moves))) - moves.sum())


def simulate(
    method: str, history: BarHistory, inputs: PathInputs, *, horizon: int, n_sims: int, seed: int,
    params: dict[str, Any], n_seeds: int = 1,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Closes of the coming bars relative to the last one, one row per path, and the simulators' own reports."""
    closes = history.model_closes
    if method not in GBM_METHODS:
        closes = _at_coming_hours(closes, inputs)
    if inputs.price_drift is None:
        closes = with_drift(closes, inputs.mu)
    runs = [
        _run(method, closes, history, inputs, params, horizon=horizon, n_sims=n_sims, seed=normalize_seed(seed, i))
        for i in range(n_seeds)
    ]
    paths = np.vstack([np.asarray(run["price_paths"], dtype=float) for run in runs]) / closes[-1]
    if inputs.price_drift is None:
        # The average price grows by the given log return and half the variance, not by the luck of these paths.
        paths = with_price_drift(paths, 1.0, inputs.mu + float(np.log(paths[:, -1]).var()) / (2 * horizon))
    return paths, runs


@dataclass(frozen=True)
class PathSample:
    """Simulated prices at which a trade could be closed, relative to that price at its start."""

    closes: np.ndarray
    # Volatility of each bar and one random number per path and bar, for methods that
    # count touches between the closes. Others only see closes.
    sigma: Optional[np.ndarray] = None
    draws: Optional[np.ndarray] = None
    # Fill stops at the first close beyond them, but targets at their level.
    gap_aware_stops: bool = False

    def with_trend(self, price_drift: float) -> "PathSample":
        if self.sigma is None:
            return replace(self, closes=with_price_drift(self.closes, 1.0, price_drift))
        shares = self.sigma**2 / np.mean(self.sigma**2, axis=-1, keepdims=True)
        return replace(self, closes=with_price_drift(self.closes, 1.0, price_drift * shares))

    def with_volatility(self, factor: float) -> "PathSample":
        sigma = None if self.sigma is None else self.sigma * factor
        return replace(self, closes=self.closes**factor, sigma=sigma)

    @property
    def price_drift(self) -> float:
        """Growth of the average price per bar."""
        return math.log(self.closes[:, -1].mean()) / self.closes.shape[1]

    def score(self, *, anchor: float, entry: float, tp: np.ndarray, sl: np.ndarray, cost: float = 0.0) -> PairOutcomes:
        """Trade every pair from ``entry`` while the price at which it can be closed starts at ``anchor``."""
        prices = anchor * self.closes
        count, horizon = prices.shape
        rows = np.arange(count)
        logs = None if self.sigma is None else np.log(np.hstack((np.ones((count, 1)), self.closes)))
        widest = None if self.sigma is None else float(np.max(self.sigma))
        # A grid uses every level in many pairs, so each is looked up only once.
        seen: dict[tuple[bool, float], np.ndarray] = {}

        def first(hits: np.ndarray) -> np.ndarray:
            steps = hits.argmax(axis=1)
            steps[~hits.any(axis=1)] = horizon
            return steps

        def first_touch(level: float, above: bool) -> np.ndarray:
            if (above, level) not in seen:
                if logs is None:
                    hits = prices >= level if above else prices <= level
                else:
                    hits = level_hits(logs, math.log(level / anchor), self.sigma, self.draws, above=above)
                seen[above, level] = first(hits)
            return seen[above, level]

        def outcome(target: float, stop: float) -> list[Any]:
            long = target > stop
            side = 1.0 if long else -1.0
            if widest is not None and uses_joint(target, stop, widest):
                levels = math.log(target / anchor), math.log(stop / anchor)
                at_tp, at_sl = map(first, joint_hits(logs, *levels, self.sigma, self.draws))
            else:
                at_tp, at_sl = first_touch(target, long), first_touch(stop, not long)
            # Both levels in one bar are out of reach by then; count the stop to be careful.
            won, lost = at_tp < at_sl, (at_sl <= at_tp) & (at_sl < horizon)
            left = np.minimum(at_tp, at_sl)
            closed = prices[rows, np.minimum(left, horizon - 1)]
            # A close that reveals a crossing lies beyond the level. Filling there keeps a
            # fair game fair, because touches that reversed inside the bar go unnoticed.
            worse, better = (np.minimum, np.maximum) if long else (np.maximum, np.minimum)
            at_target = target if logs is not None or self.gap_aware_stops else better(target, closed)
            at_stop = stop if logs is not None and not self.gap_aware_stops else worse(stop, closed)
            result = side * (np.where(won, at_target, np.where(lost, at_stop, closed)) / entry - 1) - cost
            still_open = ~(won | lost)
            groups = np.array_split(result, path_groups(count))
            error = (
                np.std([group.mean() for group in groups], ddof=1) / math.sqrt(len(groups))
                if len(groups) > 1 else result.std() / math.sqrt(count)
            )
            shares = won.mean(), lost.mean()
            return [
                *shares,
                np.cumsum(np.bincount(at_tp[won], minlength=horizon)) / count,
                np.cumsum(np.bincount(at_sl[lost], minlength=horizon)) / count,
                result.mean(), (result**2).mean(),
                np.where(still_open, result, 0).mean(), np.where(still_open, result**2, 0).mean(),
                result[won].mean() if won.any() else side * (target / entry - 1) - cost,
                -result[lost].mean() if lost.any() else side * (1 - stop / entry) + cost,
                log_growth(result).mean(), np.minimum(left + 1, horizon).mean(), error,
                math.sqrt(max(share * (1 - share) for share in (*shares, 1 - sum(shares))) / count),
            ]

        columns = zip(*(outcome(float(target), float(stop)) for target, stop in zip(tp, sl, strict=True)), strict=True)
        return PairOutcomes(*(np.array(column, dtype=float) for column in columns))
