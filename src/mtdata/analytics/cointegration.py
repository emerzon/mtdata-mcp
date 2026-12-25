"""Do prices keep returning to each other? Engle-Granger's test for pairs, and Johansen's for several symbols together.

Both describe the bars that they get. In stored forex bars, spreads of cointegrated pairs that were far from their mean
at the end of the tested window did not return faster afterwards than those of other pairs.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any, Dict, Iterator

import numpy as np
import pandas as pd

# A price that returns to a mean by itself is cointegrated with nothing, so nothing is tested then. With 5%, that
# happened by chance to 27% of the pairs that truly belong together, with 1% to 13%.
UNIT_ROOT_LEVEL = 0.01
# For Engle-Granger. With 25 to 40 bars, 7 to 11% of unrelated pairs were called cointegrated instead of 5%, with 50
# bars 5%.
FEWEST_BARS = 50
MOST_TOGETHER = 12  # The library has critical values for so many symbols in Johansen's test.


class CannotBeTested(ValueError):
    """These prices give no result. The text says why."""


@contextmanager
def _quietly() -> Iterator[None]:
    """Keep the warnings of the libraries to ourselves. The command line adds all others to the answer.

    For a price that moved only once, they speak of a division by zero. And numpy 2.5 returns every eigenvalue as a
    complex number, although these are real.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _the_same(prices: pd.DataFrame) -> list[str]:
    """Two of the prices that are the same up to a factor, like those of one share under two names. Else nothing."""
    shared = np.triu(prices.corr().to_numpy() ** 2, 1)
    if shared.max() <= 1 - 1.5e-6:  # the limit of the library, which warns that its tests mean nothing beyond
        return []
    return list(prices.columns[list(np.unravel_index(shared.argmax(), shared.shape))])


@_quietly()
def unit_root(prices: np.ndarray, trend: str) -> Dict[str, float]:
    """Test whether a price wanders. A p-value below UNIT_ROOT_LEVEL says that it returns to its mean, or its trend."""
    from statsmodels.tsa.stattools import adfuller

    statistic, p_value, *_ = adfuller(prices, regression="c" if trend == "n" else trend, autolag="AIC")
    return {"adf_stat": float(statistic), "p_value": float(p_value)}


@_quietly()
def engle_granger(prices: pd.DataFrame, trend: str) -> Dict[str, Any]:
    """Explain each of two prices by the other, and test whether what is left, the spread, returns to its mean.

    The result depends on which price is explained. In 432 windows of stored bars, 40 pairs passed in one direction at
    least, but only 19 in both. So the better direction counts, and its p-value is doubled for the choice. For two
    prices that are the same, there is no p-value.
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.sm_exceptions import CollinearityWarning
    from statsmodels.tsa.stattools import coint
    from statsmodels.tsa.tsatools import add_trend

    def explain(dependent: str, hedge: str) -> Any:
        by = prices[[hedge]].to_numpy()
        return OLS(prices[dependent].to_numpy(), by if trend == "n" else add_trend(by, trend, prepend=False)).fit()

    first, second = sorted(prices.columns)
    if _the_same(prices):
        return {"dependent": first, "hedge": second, "p_value": None, "beta": float(explain(first, second).params[0])}
    tests = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", CollinearityWarning)
        try:
            for dependent, hedge in ((first, second), (second, first)):
                statistic, p_value, critical = coint(prices[dependent], prices[hedge], trend=trend)
                tests.append((float(statistic), float(p_value), dependent, hedge, critical))
        except CollinearityWarning:
            raise CannotBeTested(
                "Without an intercept, these prices are too far from zero to be tested. Use trend=c." if trend == "n"
                else "One of these prices moved along a line without any noise."
            ) from None
    if not np.isfinite([test[:2] for test in tests]).all():
        raise CannotBeTested("The test gave no number for these prices.")
    statistic, p_value, dependent, hedge, critical = min(tests)  # Several p-values can be exactly 0 or 1.
    fit = explain(dependent, hedge)
    beta, *others = map(float, fit.params)
    spread = fit.resid
    return {
        "dependent": dependent,
        "hedge": hedge,
        "p_value": min(1.0, 2 * p_value),
        "beta": beta,
        "spread_zscore": float((spread[-1] - spread.mean()) / spread.std()),
        "test_stat": statistic,
        "critical_values": dict(zip(("1%", "5%", "10%"), map(float, critical))),
        **dict(zip(("intercept", "linear_trend", "quadratic_trend"), others)),
        "spread_last": float(spread[-1]),
    }


@_quietly()
def johansen(prices: pd.DataFrame, trend: str, lags: int, significance: float) -> Dict[str, Any]:
    """Count the independent relations between several prices, each of which wanders.

    Prices that wander cannot be stationary together, so there are fewer relations than prices. Without that limit, the
    last test, whose critical value assumes a drift, called 31% of the pairs that truly belong together stationary.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    if same := _the_same(prices):
        raise CannotBeTested(f"{same[0]} and {same[1]} have the same price, up to a factor. Leave one of them out.")
    column = {0.1: 0, 0.05: 1, 0.01: 2}[significance]
    try:
        result = coint_johansen(prices.to_numpy(dtype=float), {"n": -1, "c": 0, "ct": 1}[trend], lags)
    except np.linalg.LinAlgError:
        result = None
    if result is None or not np.isfinite([result.trace_stat, result.max_eig_stat]).all():
        raise CannotBeTested("One of these prices follows exactly from the others. Leave one of them out.")
    tests = (
        ("trace", result.trace_stat, result.trace_stat_crit_vals[:, column]),
        ("max_eigen", result.max_eig_stat, result.max_eig_stat_crit_vals[:, column]),
    )
    count = prices.shape[1]
    # The first number of relations that a test does not reject, even if it rejects a larger one.
    ranks = [
        next((rank for rank in range(count) if statistics[rank] <= critical[rank]), count)
        for _name, statistics, critical in tests
    ]
    vectors = result.evec.real[:, :min(*ranks, count - 1)].T
    return {
        "vectors": [
            dict(zip(prices.columns, (vector / vector[np.abs(vector).argmax()]).tolist())) for vector in vectors
        ],
        "tests": [
            {"rank_null": rank} | {
                name: float(value)
                for test, statistics, critical in tests
                for name, value in ((f"{test}_statistic", statistics[rank]), (f"{test}_critical_value", critical[rank]))
            }
            for rank in range(count)
        ],
    }
