"""Do two markets move together, and does one of them move first?

Two things make unrelated markets look related. Volatility comes in waves that markets share, so tests that assume a
constant one found links in 18 to 52% of all calls in which there could be none. And two markets that move together,
each with an echo of its own last move, seem to lead each other. So all errors here allow for changing volatility, and a
lead counts only next to the follower's own past.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np

from ..utils.ohlcv import paired_returns
from ..utils.statistics import Correlation, correlation_test

LEVELS = ("level", "log_level")
CONFIDENCE = 0.95  # that all intervals of an answer are right at the same time
_DAY = 86_400
# Moves over gaps are mentioned if they hold more of the variance than this. In 1,663 stored windows of 500 bars,
# leaving them out changed the correlation by 0.19 at the median then, and by 0.007 otherwise.
_MUCH_OF_THE_VARIANCE = 0.3


class Pair(NamedTuple):
    """What two symbols did from one bar that both have to the next, or their prices at these bars."""

    times: np.ndarray  # when the bar opened that each row belongs to
    values: np.ndarray  # one row per bar and one column per symbol, NaN if a price is unusable
    spans: np.ndarray  # over how many bars each move goes
    moves: bool  # False for prices


def compare(times: np.ndarray, prices: np.ndarray, transform: str, seconds: int) -> Pair:
    """Match prices before taking their changes, so that both changes of a row cover the same time.

    A move over a night, a weekend or a missing bar spans more than one bar. From a day on, every move contains a night,
    so all of them count as one bar. So they do if about half of them or more are longer than a bar, like those of a
    stock on H4, which has two bars a day, or on H8.
    """
    spans = np.maximum(1, np.rint(np.diff(times) / seconds)).astype(int)
    if seconds >= _DAY or np.mean(spans == 1) < 0.6:
        spans = np.ones_like(spans)
    if transform in LEVELS:
        logs = transform == "log_level"
        return Pair(times, np.log(np.where(prices > 0, prices, np.nan)) if logs else prices, spans, False)
    if transform == "diff":
        moves = np.diff(prices, axis=0)
    else:
        moves = paired_returns(prices[1:], prices[:-1], log=transform == "log_return")
    return Pair(times[1:], moves, spans, True)


def ranked(values: np.ndarray) -> np.ndarray:
    """Ranks instead of moves, so that single wild moves decide nothing. Unknown ones stay unknown."""
    from scipy.stats import rankdata

    return rankdata(values, axis=0, nan_policy="omit")


def correlate(pair: Pair, *, ranks: bool, confidence: float) -> Dict[str, Any]:
    """The correlation in the same bar. If a few moves over gaps hold much of the variance, also that without them.

    Both columns have to change.
    """
    known = np.isfinite(pair.values).all(axis=1)
    values = pair.values[known]
    found = correlation_test(*(ranked(values) if ranks else values).T, confidence)
    row: Dict[str, Any] = {"correlation": found.value, "low": found.low, "high": found.high, "samples": len(values)}
    over_gap = pair.moves and pair.spans[known] > 1
    if ranks or not np.any(over_gap):
        return row
    squares = (values - values.mean(axis=0)) ** 2
    share = float((squares[over_gap].sum(axis=0) / squares.sum(axis=0)).max())
    without = correlation_test(*values[~over_gap].T)
    if share > _MUCH_OF_THE_VARIANCE and without is not None:
        row.update(gap_moves=int(over_gap.sum()), gap_variance_share=share, correlation_without_gaps=without.value)
    return row


def on_grid(pair: Pair) -> np.ndarray:
    """Give each row a place, so that rows which are k places apart are k bars apart in time. Empty places are NaN.

    Moves over gaps are left out: they are no moves of the next bar.
    """
    places = np.cumsum(pair.spans) if pair.moves else np.r_[0, np.cumsum(pair.spans)]
    usable = pair.spans == 1 if pair.moves else np.full(len(places), True)
    grid = np.full((places[-1] + 1, pair.values.shape[1]), np.nan)
    grid[places[usable]] = pair.values[usable]
    grid[~np.isfinite(grid).all(axis=1)] = np.nan
    return grid


class LaggedCorrelation(NamedTuple):
    lag: int  # With a positive one, the first symbol moves before the second.
    samples: int
    found: Correlation


def correlations_by_lag(grid: np.ndarray, max_lag: int, *, least: int) -> List[LaggedCorrelation]:
    """Correlate the two columns at every lag that has at least so many samples. All intervals hold at the same time."""
    known = np.isfinite(grid[:, 0])
    lags = [
        lag for lag in range(min(max_lag + 1, len(known))) if (known[:len(known) - lag] & known[lag:]).sum() >= least
    ]
    lags = sorted({*lags, *(-lag for lag in lags)})
    rows = []
    for lag in lags:
        first, second = (0, 1) if lag >= 0 else (1, 0)
        values = np.column_stack([grid[:len(grid) - abs(lag), first], grid[abs(lag):, second]])
        values = values[np.isfinite(values).all(axis=1)]
        if (found := correlation_test(*values.T, 1 - (1 - CONFIDENCE) / len(lags))) is not None:
            rows.append(LaggedCorrelation(lag, len(values), found))
    return rows


def fewest_samples(lag: int) -> int:
    """How many samples a test of so many past moves of two markets needs at least."""
    return 3 * lag + 4


def beside_own_past(grid: np.ndarray, cause: int, lag: int, *, only_this: bool = False) -> tuple[float, int]:
    """Do the last ``lag`` moves of one column say something about the other, next to that one's own last moves?

    Returns the probability that chance does as well, and the number of samples. ``only_this`` tests the move ``lag``
    bars ago alone.
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant
    from statsmodels.tsa.tsatools import lagmat

    if len(grid) <= lag:
        return 1.0, 0
    causes = lagmat(grid[:, cause], lag, trim="both")[:, lag - 1 if only_this else 0:]
    own = lagmat(grid[:, 1 - cause], lag, trim="both", original="in")
    if only_this:
        # Over a night, the moves in between are seldom known. The one at the same time as the cause always is.
        possible = np.isfinite(causes[:, 0]) & np.isfinite(own[:, 0])
        own = own[:, np.isfinite(own[possible]).mean(axis=0) > 0.9] if possible.any() else own
    rows = np.column_stack([own[:, 0], causes, own[:, 1:]])
    rows = rows[np.isfinite(rows).all(axis=1)]
    if len(rows) < fewest_samples(lag):
        return 1.0, 0
    past = add_constant(rows[:, 1:], prepend=False, has_constant="add")
    sizes = np.abs(past).max(axis=0)
    # Of two equal markets, nobody can tell which one says something about the next move, also if one price is a tenth of
    # the other.
    if not sizes.all() or np.linalg.cond(past / sizes) > 1e6:
        return 1.0, len(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # What they are about is checked below.
        plain = OLS(rows[:, 0], past).fit()
        # If a price moved only once, the regression explains what followed perfectly, whatever it was.
        if plain.get_influence().hat_matrix_diag.max() > 1 - 1e-9:
            return 1.0, len(rows)
        robust = plain.get_robustcov_results("HC3", use_t=True)
        # The plain errors take waves of volatility for links. The robust ones do so with a wild price that is gone after
        # a bar: one of 100 usual moves gave links to unrelated markets in 19% of 200 cases, with the larger p-value 1%.
        tested = np.eye(causes.shape[1], past.shape[1])
        return max(float(errors.f_test(tested).pvalue) for errors in (plain, robust)), len(rows)


class PredictiveLink(NamedTuple):
    p_value: float
    lag: int  # so many past moves of the cause were tested together
    samples: int
    lags_tested: int


def predictive_link(grid: np.ndarray, cause: int, max_lag: int) -> Optional[PredictiveLink]:
    """Granger's test with 1, 2, ... past moves. The best number counts, its p-value times how many were tried."""
    tried = [
        (p_value, lag, samples)
        for lag in range(1, max_lag + 1) for p_value, samples in (beside_own_past(grid, cause, lag),) if samples
    ]
    if not tried:
        return None
    p_value, lag, samples = min(tried)
    return PredictiveLink(min(1.0, p_value * len(tried)), lag, samples, len(tried))


def detectable_correlation(samples: int, tests: int, chance: float = 1 - CONFIDENCE) -> float:
    """The smallest correlation that stands out from chance in half of all cases, if so many are tested at once."""
    from scipy.stats import t

    return math.tanh(float(t.isf(chance / 2 / tests, samples - 2)) / math.sqrt(samples))
