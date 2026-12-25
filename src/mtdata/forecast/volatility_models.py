"""Volatility estimators without data access.

The defaults were chosen by comparing forecasts with the squared returns that followed,
on forex, index, crypto and stock bars from M1 to D1:

* On bars shorter than a day, the time of day matters more than the choice of model.
  Returns are divided by their usual size at that hour before an estimator sees them,
  and its result is multiplied by the usual size of the bars that lie ahead.
* The first bar after a pause contains the price gap. It is compared with bars after a
  similar pause, so nights and weekends neither disappear nor distort the hours around them.
* Weights that fade with a power of a return's age do better than fixed windows,
  exponential decay and GARCH models, and they leave nothing to tune.
"""

import math
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from ..utils.time import _format_time_minimal
from ..utils.time_of_day import broker_clock, full_week, limit_extremes, usual_sizes

_DAY = 86_400
_WEEK = 7 * _DAY
# The ARCH optimizer often fails on returns as small as those of a forex bar.
_GARCH_SPREAD = 10.0
_HAR_MIN_ROWS = 40
# Extreme returns are mentioned if they would make the forecast this many times as high.
_WORTH_A_WARNING = 1.25


def history_bars(seconds: int) -> int:
    """Bars to load: four weeks, which show every hour often enough, and at least 2,000."""
    return max(2_000, 28 * _DAY // seconds)


class UsualVariances(NamedTuple):
    """Usual variance of each past and each coming bar, relative to the average bar."""

    past: np.ndarray
    ahead: np.ndarray
    excess: np.ndarray  # How many times too large each squared return is to count fully: one, except for extremes.
    adjusted: bool  # for the time of day
    warning: Optional[str]

    @property
    def scale(self) -> np.ndarray:
        """What to divide past variances by, so that all bars can be compared and none dominates."""
        return self.past * self.excess


def usual_variances(
    returns: np.ndarray, times: np.ndarray, horizon: int, seconds: int, *, time_of_day: bool = True,
    opens: Optional[np.ndarray] = None,
) -> UsualVariances:
    """Learn how much the price usually moves in each bar. ``times`` starts with the bar before the first return.

    ``opens`` says when the coming bars open. Without it, they open at the usual times.
    An extreme return, such as a stock split, has an ``excess``, so that it counts only in part. ``warning`` names it if
    it would otherwise raise the default forecast noticeably.
    """
    squares, previous, opened = returns**2, times[:-1], times[1:]
    limited = limit_extremes(squares, previous, opened, seconds)
    usual = usual_sizes(limited, previous, opened, horizon, seconds, opens, squared=True) if time_of_day else None
    past, ahead = usual or (np.ones(len(returns)), np.ones(horizon))
    excess = np.divide(squares, limited, out=np.ones(len(returns)), where=squares > limited)
    warning = None
    if (excess > 1).any():
        weights = recency_weights(len(returns), horizon) / past
        if weights @ squares > _WORTH_A_WARNING**2 * (weights @ limited):
            worst = int(np.argmax(weights * (squares - limited)))
            size, moment = 100 * np.expm1(returns[worst]), _format_time_minimal(opened[worst])
            warning = (
                f"The price moved by {size:+.3g}% at {moment}, far more than usual. Only a part of that counts here, "
                "because this one move would dominate the result."
            )
    return UsualVariances(past, ahead, excess, usual is not None, warning)


def finer_bars_ahead(
    usual: np.ndarray, times: np.ndarray, start: float, horizon: int, seconds: int,
) -> np.ndarray:
    """Usual variance of the short bars inside the next ``horizon`` bars of ``seconds``.

    The short bars of a past week stand in for the coming ones, so breaks, nights and weekends are where the symbol
    really has them. The result is empty if the last short bar opened more than a week before ``start``.
    """
    if seconds <= _DAY and times[-1] < start - _WEEK:
        return usual[:0]
    week = full_week(times, start) if seconds <= _DAY else None
    if week is None:
        # Weeks and months contain every hour, so average bars can stand for theirs. Less than a week is too little
        # for HAR-RV in any case.
        return np.ones(round(len(times) * horizon * seconds / (times[-1] - times[0])))
    _, bar = np.unique((broker_clock(times[week]) - broker_clock([start])) // seconds, return_inverse=True)
    repeats, rest = divmod(horizon, int(bar.max()) + 1)
    return np.concatenate((np.tile(usual[week], repeats), usual[week][bar < rest]))


def recency_weights(count: int, horizon: int) -> np.ndarray:
    """Weights that fade slowly with age, and more slowly for longer horizons."""
    ages = np.arange(count - 1, -1, -1)
    weights = (ages + 2 + horizon / 4) ** -1.25
    return weights / weights.sum()


def decay_weights(count: int, decay: float) -> np.ndarray:
    """Exponential weights, each older return counting ``decay`` times as much."""
    weights = decay ** np.arange(count - 1, -1, -1, dtype=float)
    return weights / weights.sum()


def bar_moves(
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Log gap from the previous close, then high, low and close relative to the open.

    There is one value per bar after the first.
    """
    open_, high, low, close = (np.log(np.asarray(prices, dtype=float)) for prices in (open_, high, low, close))
    opened = open_[1:]
    return opened - close[:-1], high[1:] - opened, low[1:] - opened, close[1:] - opened


def range_variances(method: str, *prices: np.ndarray) -> np.ndarray:
    """Variance of every bar after the first: its price range plus the gap before it."""
    gap, up, down, change = bar_moves(*prices)
    if method == "parkinson":
        inside = (up - down) ** 2 / (4 * math.log(2))
    elif method == "gk":
        inside = (up - down) ** 2 / 2 - (2 * math.log(2) - 1) * change**2
    elif method == "rs":
        inside = up * (up - change) + down * (down - change)
    else:
        raise ValueError(f"Unknown range estimator: {method}")
    return gap**2 + np.maximum(inside, 0)


def yang_zhang_inputs(*prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Opening gap, open-to-close move and Rogers-Satchell variance of every bar after the first."""
    gap, up, down, change = bar_moves(*prices)
    return gap, change, up * (up - change) + down * (down - change)


def yang_zhang_variance(gap: np.ndarray, change: np.ndarray, inside: np.ndarray) -> float:
    """Yang-Zhang variance per bar from the inputs above."""
    count = len(gap)
    share = 0.34 / (1.34 + (count + 1) / (count - 1))
    return float(gap.var(ddof=1) + share * change.var(ddof=1) + (1 - share) * inside.mean())


def kernel_weight(kernel: str, lag: int, bandwidth: int) -> float:
    """Weight of the return covariance at ``lag`` bars."""
    distance = lag / (bandwidth + 1)
    if kernel in ("bartlett", "triangular"):
        return 1 - distance
    if kernel in ("parzen", "parzen_bartlett"):
        return 1 - 6 * distance**2 + 6 * distance**3 if distance <= 0.5 else 2 * (1 - distance) ** 3
    return (1 + math.cos(math.pi * distance)) / 2


def realized_kernel_variance(returns: np.ndarray, *, kernel: str, bandwidth: int) -> float:
    """Variance per bar, corrected for returns that partly reverse in the next bars."""
    centered = np.asarray(returns, dtype=float) - np.mean(returns)
    total = float(centered @ centered)
    for lag in range(1, min(bandwidth, len(centered) - 1) + 1):
        total += 2 * kernel_weight(kernel, lag, bandwidth) * float(centered[lag:] @ centered[:-lag])
    return max(total, 0.0) / len(centered)


def garch_scale(returns: np.ndarray) -> float:
    """Factor that brings returns to a size at which the ARCH optimizer is reliable."""
    return _GARCH_SPREAD / float(np.sqrt(np.mean(returns**2)))


def fit_garch(arch_model: Callable[..., Any], scaled: np.ndarray, model: str, **settings: Any) -> Any:
    """Fit an ARCH-family model to scaled returns."""
    process = {"egarch": "EGARCH", "figarch": "FIGARCH"}.get(model, "GARCH")
    return arch_model(scaled, vol=process, rescale=False, **settings).fit(disp="off", show_warning=False)


def garch_path(fitted: Any, model: str, horizon: int) -> Any:
    """Forecast variance of each coming bar, in the units of the scaled returns."""
    options: dict[str, Any] = {}
    if model == "egarch" and horizon > 1:
        # Beyond one step EGARCH has no formula. Simulated normal shocks can explode, so
        # shocks of the past are drawn instead, with a fixed seed for repeatable answers.
        options = {"method": "bootstrap", "simulations": 1_000, "random_state": np.random.RandomState(7)}
    return fitted.forecast(horizon=horizon, reindex=False, **options).variance.values[-1]


def highest_average(values: np.ndarray, count: int) -> float:
    """Largest average over any ``count`` neighbouring values."""
    count = min(count, len(values))
    total = np.concatenate(([0.0], np.cumsum(values)))
    return float((total[count:] - total[:-count]).max() / count)


class HarForecast(NamedTuple):
    variance: float
    spans: tuple[int, ...]
    averages: np.ndarray
    weights: np.ndarray
    design: np.ndarray


def har_bars_needed(horizon: int, per_day: int, month: int) -> int:
    """Bars that the regression needs to see enough past horizons."""
    return month * per_day + horizon + (_HAR_MIN_ROWS - 1) * max(1, per_day // 8)


def har_forecast(
    variances: np.ndarray, horizon: int, per_hour: int, per_day: int, week: int, month: int,
) -> HarForecast:
    """Average variance of the next ``horizon`` bars, mixed from recent and long averages.

    The averages cover an hour, but at least three bars, a day, a week, a month and the whole history. Their
    weights come from a regression on past stretches of the same length. They are not
    negative and add up to one, so the forecast stays between the averages it mixes.
    """
    from scipy.optimize import nnls

    count, long_run = len(variances), float(np.mean(variances))
    total = np.concatenate(([0.0], np.cumsum(variances)))
    spans = (max(3, per_hour), per_day, week * per_day, month * per_day)

    def averages(ends: np.ndarray) -> np.ndarray:
        recent = [(total[ends] - total[ends - span]) / span for span in spans]
        return np.column_stack([*recent, np.full(len(ends), long_run)])

    ends = np.arange(spans[-1], count - horizon + 1, max(1, per_day // 8))
    past, followed = averages(ends), (total[ends + horizon] - total[ends]) / horizon
    # Errors grow with volatility, so calm and wild stretches are put on one scale.
    size = np.maximum(past.mean(axis=1), 0.1 * long_run)
    sum_to_one = 1_000 * math.sqrt(len(ends))
    weights = nnls(
        np.vstack([past / size[:, None], np.full(past.shape[1], sum_to_one)]),
        np.append(followed / size, sum_to_one),
    )[0]
    weights /= weights.sum()
    latest = averages(np.array([count]))[0]
    return HarForecast(float(latest @ weights), spans, latest, weights, np.column_stack([past, followed]))


def variance_left(returns: np.ndarray, count: int) -> float:
    """Variance of moves over ``count`` bars, relative to that of single bars.

    Prices of thinly traded symbols bounce between bid and ask. That inflates the
    variance of short bars, but not the distance that the price really travels.
    """
    total = np.concatenate(([0.0], np.cumsum(returns)))
    return float(np.mean((total[count:] - total[:-count]) ** 2) / (count * np.mean(returns**2)))


def proxy_series(returns: np.ndarray, proxy: str) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Series for a general forecaster, and the function that turns its forecast into variances.

    The series has an average near one, because these models cannot be fitted to numbers
    as small as squared returns. Every proxy converts back in such a way that a forecast
    equal to the average of the series means the average variance of the history.
    """
    variance = float(np.mean(returns**2))
    if proxy == "squared_return":
        return returns**2 / variance, lambda path: np.maximum(path, 0) * variance
    size = np.abs(returns)
    if proxy == "abs_return":
        return size / size.mean(), lambda path: np.maximum(path, 0) ** 2 * variance
    logs = np.log(returns**2 / variance + 1e-3)
    return logs, lambda path: np.exp(path - logs.mean()) * variance
