"""When the volatility of a market changed.

Both searches look at the size of each return, as its rank among all of them. So a single extreme move counts little, and
fat tails do not look like a change. On simulated markets, half of them with fat tails, they reported a change in 0 to 2%
of 500 steady returns, and found 93 to 100% of the times at which the volatility doubled or halved.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

from ..forecast.volatility_models import history_bars, usual_variances

_HOUR = 3_600
# How much the usual spread of all values counts for a new run, in pairs of values, and how many possible starts are
# remembered. Remembering all of them gave the same changes in stored windows of up to 2,000 returns.
_SPREAD_WEIGHT = 5.0
_STARTS = 500


def bars_for_hours(seconds: int) -> int:
    """Bars that show how large returns usually are at each hour: four weeks below H1, where it matters."""
    return history_bars(seconds) if seconds < _HOUR else 0


def without_hours(returns: np.ndarray, times: np.ndarray, seconds: int) -> tuple[np.ndarray, bool]:
    """Divide returns by their usual size at that time of day, and tell whether the sessions can still be seen in them.

    ``times`` starts with the bar before the first return. On M15 bars of forex pairs, nearly twice as many changes were found
    without this, many of them at the beginning and the end of the sessions. On H1 bars it made no difference. With less
    than a week of bars, the usual size is unknown.
    """
    if seconds >= _HOUR:
        return returns, False
    usual = usual_variances(returns, times, 1, seconds)
    return returns / np.sqrt(usual.scale), not usual.adjusted


def _normal_scores(returns: np.ndarray) -> np.ndarray:
    sizes = np.abs(returns)
    return norm.ppf((rankdata(sizes) - 0.5) / len(sizes))


def changes_as_they_came(returns: np.ndarray, expected_run: float) -> list[int]:
    """The first return after each change, traced back from the newest one with what was known at the time.

    Bayesian online detection of change points (Adams and MacKay, 2007). ``expected_run`` is the usual number of returns
    between two changes.
    """
    starts, found, now = _likely_starts(_normal_scores(returns), expected_run), [], len(returns) - 1
    while starts[now] > 0:
        found.append(int(starts[now]))
        now = starts[now] - 1
    return found[::-1]


def _likely_starts(values: np.ndarray, expected_run: float) -> np.ndarray:
    """For each value, where its run most likely began, judged by the values up to it.

    A run has a mean and a spread of its own. A new one is expected to have a mean near zero and the spread of all values.
    """
    goes_on, begins = math.log1p(-1 / expected_run), -math.log(expected_run)
    usual = _SPREAD_WEIGHT * float(np.var(values)) or 1.0
    # An entry for each possible start: its log probability, and what the values since then say about mean and spread.
    start, weight, mean, spread = np.zeros(1), np.zeros(1), np.zeros(1), np.full(1, usual)
    likeliest = np.empty(len(values), dtype=int)
    for now, value in enumerate(values):
        if now:
            start, weight = np.append(start, now), np.append(weight + goes_on, begins)
            mean, spread = np.append(mean, 0.0), np.append(spread, usual)
        seen, shape = 1 + now - start, _SPREAD_WEIGHT + (now - start) / 2
        weight += student_t.logpdf(value, 2 * shape, mean, np.sqrt(spread * (seen + 1) / (shape * seen)))
        weight -= logsumexp(weight)
        likeliest[now] = start[np.argmax(weight)]
        error = value - mean
        mean += error / (seen + 1)
        spread += error**2 * seen / (2 * (seen + 1))
        if len(start) > 1.2 * _STARTS:
            kept = np.sort(np.argpartition(weight, -_STARTS)[-_STARTS:])
            start, weight, mean, spread = start[kept], weight[kept], mean[kept], spread[kept]
    return likeliest


def changes_in_hindsight(returns: np.ndarray, fewest: int, penalty: Optional[float] = None) -> list[int]:
    """The first return after each change, chosen with all returns at once so that the stretches between them fit best.

    Every change has to improve the fit by ``penalty``. The default grows with the number of returns, as BIC does.
    """
    from ruptures import Pelt

    scores, count = _normal_scores(returns), len(returns)
    if count < 2 * fewest:
        return []
    if penalty is None:
        penalty = 3 * math.log(count) * float(np.var(scores)) or 1.0
    # Long histories are searched in steps of a few bars, because the time grows with the square of the possible places.
    search = Pelt(custom_cost=_squared_errors(), min_size=fewest, jump=math.ceil(count / 1_000))
    return search.fit(scores).predict(pen=penalty)[:-1]


def _squared_errors() -> Any:
    """The cost l2 of ruptures, but from running totals. The own one of version 1.0.6 needs 26 s for 2,000 returns."""
    from ruptures.base import BaseCost

    class SquaredErrors(BaseCost):
        model, min_size = "l2", 1

        def fit(self, signal: np.ndarray) -> SquaredErrors:
            self.signal = signal
            self.total, self.squares = ([0.0, *np.cumsum(values).tolist()] for values in (signal, signal**2))
            return self

        def error(self, start: int, end: int) -> float:
            total = self.total[end] - self.total[start]
            return self.squares[end] - self.squares[start] - total**2 / (end - start)

    return SquaredErrors()
