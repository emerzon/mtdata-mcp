"""Calm and volatile phases of a market.

Each method sorts the returns into states and numbers them from the calmest to the most volatile. States differ in their
volatility only. Their average returns are mostly noise: on stored bars of 14 markets, the price moved in the direction
of a state's average in 48 to 51% of the cases afterwards.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd

from ..forecast.monte_carlo import fit_gaussian_hmm_1d
from .rolling_features import extract_rolling_features

# A state with less than a hundredth of the volatility of another one holds prices that did not change.
_WIDEST_RATIO = 100.0


@dataclass(frozen=True)
class Phases:
    """What a method found. Without ``likely`` or ``typical_bars``, it knows no probabilities or no memory."""

    sizes: np.ndarray  # volatility per bar of each state
    state: np.ndarray  # state of each return, or -1 where the method has none
    likely: Optional[np.ndarray] = None  # probability of each state for each return
    typical_bars: Optional[np.ndarray] = None  # how long a phase of each state usually lasts
    lasts: Optional[bool] = None  # whether the bars show that states last
    settled: bool = True


class Confirmed(NamedTuple):
    """The states after the delay, and which other state the newest returns are in, for how many bars."""

    state: np.ndarray
    waiting_for: Optional[int]
    waited: int


class Spell(NamedTuple):
    state: int
    first: int
    last: int


def names(count: int) -> list[str]:
    """What to call so many states, from the calmest to the most volatile."""
    if count in (2, 3):
        return ["calm", "normal", "volatile"][:: 4 - count]
    return [f"level_{rank}_of_{count}" for rank in range(1, count + 1)]


def confirmed(state: np.ndarray, bars: int) -> Confirmed:
    """Let a phase end only when its state has been absent for so many bars in a row.

    It does not matter which other states came instead. Volatility that climbs through several states would otherwise
    never be confirmed.
    """
    path, now, away = np.empty_like(state), -1, 0
    for bar, seen in enumerate(state.tolist()):
        away = away + 1 if 0 <= seen != now else 0
        if now < 0 or away >= bars:
            now, away = seen, 0
        path[bar] = now if seen >= 0 else -1
    return Confirmed(path, int(state[-1]) if away else None, away)


def spells(state: np.ndarray) -> list[Spell]:
    """Stretches of the same state, without the returns that have none."""
    ends = [*(np.flatnonzero(np.diff(state)) + 1).tolist(), len(state)]
    return [
        Spell(int(state[first]), first, end - 1)
        for first, end in zip([0, *ends], ends) if state[first] >= 0
    ]


def hidden_markov(returns: np.ndarray, most: int, inference: str, iterations: int) -> Phases:
    """States that last for a while, up to ``most`` of them. BIC decides how many the returns support.

    Whether they do last is tested against the same states without memory. That held in 59% of the windows of 500 stored
    H1 bars and in 88% of those of 1,000 D1 bars, and in none after the returns had been shuffled.
    """
    fit = fit_gaussian_hmm_1d(returns, n_states=most, max_iter=iterations)
    likely, count = fit[f"{inference}_probabilities"], fit["fitted_n_states"]
    lasts = typical = None
    if count > 1:
        typical = 1 / np.maximum(1 - np.diag(fit["trans"]), 1e-12)
        memoryless = _mixture(returns, count)
        if math.isfinite(memoryless.bic):
            # The same states without memory have count * (count - 1) numbers less to fit.
            gain = 2 * (fit["log_likelihood"] - memoryless.log_likelihood)
            lasts = bool(gain > count * (count - 1) * math.log(len(returns)))
    return Phases(fit["sigma"], likely.argmax(axis=1), likely, typical, lasts)


def mixture(returns: np.ndarray, most: int, together: int = 1) -> Phases:
    """Calm and volatile returns regardless of their order, up to ``most`` kinds. BIC decides how many there are.

    One return says little about its kind, because many moves are small in volatile times, too. So the last ``together``
    returns are judged as one. A label that waited for as many volatile ones in a row was "calm" in 96 to 100% of the
    stored M5 to H1 windows, and in a third of them the last 20 bars were more volatile than two thirds of the others.
    It gives no probabilities. They would be close to 0 or 1, as if all of these returns had to be of one kind.
    """
    best = min((_mixture(returns, count) for count in range(1, most + 1)), key=lambda fit: fit.bic)
    usual = np.log(best.shares)
    evidence = pd.DataFrame(np.log(np.maximum(best.likely, 1e-12)) - usual).rolling(together, min_periods=1).sum()
    return Phases(best.sizes, (evidence.to_numpy() + usual).argmax(axis=1))


class _Mixture(NamedTuple):
    sizes: np.ndarray
    shares: np.ndarray
    likely: np.ndarray
    log_likelihood: float
    bic: float  # infinite if one kind holds only prices that did not change


def _mixture(returns: np.ndarray, count: int) -> _Mixture:
    from sklearn.mixture import GaussianMixture

    scale = float(np.std(returns)) or 1.0
    values = (returns / scale).reshape(-1, 1)
    reach = 2.5 if count == 2 else 4.0
    best = best_fit = None
    # The means as a start lead to poor fits, as for hidden Markov models. Many calm returns and few wild ones are usual.
    # With a complete start, scikit-learn needs no k-means, which can hang in worker threads on Windows.
    for first in (0.5, 0.85) if count > 1 else (1.0,):
        shares = np.array([first, *np.full(count - 1, (1 - first) / max(1, count - 1))])
        model = GaussianMixture(
            count, covariance_type="diag", max_iter=500, tol=1e-6, reg_covar=1e-6, weights_init=shares / shares.sum(),
            means_init=np.full((count, 1), values.mean()),
            precisions_init=1 / (values.var() or 1.0) / np.geomspace(1 / reach, reach, count).reshape(-1, 1),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(values)
        variances = model.covariances_
        fit = (bool(variances.max() <= _WIDEST_RATIO**2 * variances.min()), model.lower_bound_)
        if best is None or fit > best_fit:
            best, best_fit = model, fit
    sizes = np.sqrt(best.covariances_.ravel())
    order = np.argsort(sizes)
    return _Mixture(
        sizes[order] * scale, best.weights_[order], best.predict_proba(values)[:, order],
        len(returns) * (float(best.score(values)) - math.log(scale)), best.bic(values) if best_fit[0] else math.inf,
    )


def switching_autoregression(returns: np.ndarray, count: int, order: int, inference: str, iterations: int) -> Phases:
    """States in which returns also follow the previous ones in their own way. The first ``order`` returns have none."""
    from statsmodels.tsa.regime_switching.markov_autoregression import (
        MarkovAutoregression,
    )

    scale = float(np.std(returns)) or 1.0
    model = MarkovAutoregression(
        returns / scale, k_regimes=count, order=order, trend="c", switching_ar=True, switching_variance=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(disp=False, maxiter=iterations)
    sizes = np.sqrt(np.asarray(fit.params)[model.parameters["variance"]])
    ranks = np.argsort(sizes)
    likely = np.full((len(returns), count), np.nan)
    likely[order:] = getattr(fit, f"{inference}_marginal_probabilities")[:, ranks]
    state = np.full(len(returns), -1)
    state[order:] = likely[order:].argmax(axis=1)
    typical = np.asarray(fit.expected_durations, dtype=float)[ranks]
    return Phases(sizes[ranks] * scale, state, likely, typical, settled=bool(fit.mle_retvals.get("converged", True)))


def clusters(
    returns: np.ndarray, count: int, window: int, algorithm: str = "kmeans", affinity: str = "nearest_neighbors",
    components: Optional[int] = 3,
) -> Phases:
    """Kinds of windows of the last bars, by nine features of the returns in them. The first windows are incomplete."""
    # On the scale of one-minute returns, the features take the variance of a calm window for zero.
    scale = float(np.std(returns)) or 1.0
    table = extract_rolling_features(returns / scale, window_size=window).to_numpy()
    usable = np.isfinite(table).all(axis=1)
    rows = table[usable]
    if len(rows) < count:
        raise ValueError(f"Only {len(rows)} windows of {window} bars have features, too few for {count} clusters.")
    kinds = _cluster(rows, count, algorithm, affinity, components)
    # The first feature is the variance in the window.
    sizes = np.array([np.sqrt(rows[kinds == kind, 0].mean()) if (kinds == kind).any() else np.inf for kind in range(count)])
    ranks = np.argsort(np.argsort(sizes))
    state = np.full(len(returns), -1)
    state[usable] = ranks[kinds]
    return Phases(np.sort(sizes[np.isfinite(sizes)]) * scale, state)


def _cluster(rows: np.ndarray, count: int, algorithm: str, affinity: str, components: Optional[int]) -> np.ndarray:
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    points = StandardScaler().fit_transform(rows)
    if components and components < points.shape[1]:
        points = PCA(n_components=min(components, len(points))).fit_transform(points)
    if algorithm == "kmeans":
        # Fixed starting points give the same answer every time.
        starts = points[np.round(np.linspace(0, len(points) - 1, count)).astype(int)]
        return KMeans(count, init=starts, n_init=1, random_state=42).fit_predict(points)
    neighbours: dict[str, Any] = {}
    if affinity == "nearest_neighbors":
        neighbours["n_neighbors"] = min(max(5, len(points) // 10), len(points) - 1)
    return SpectralClustering(count, affinity=affinity, random_state=42, n_init=1, **neighbours).fit_predict(points)
