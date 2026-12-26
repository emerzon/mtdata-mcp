"""Estimate the trend of every barrier simulator and the volatility of the GBM ones.

The defaults were chosen by scoring first-touch forecasts against what the market
did next on forex, index, crypto and stock history from M1 to D1:

* Volatility follows recent bars and the time of day. A flat average over the
  whole history overstated how often barriers are touched in every setting.
* Only a quarter of the past trend is kept. The rest is almost entirely
  estimation noise, and trading on it makes random walks look profitable. The
  other simulators learn their trend from the same history, so they get it too.

The trend is that of the average price, not of the log price. A log price without
drift still lifts the average price by half the variance, which would show up as a
profit on every long trade in a volatile symbol.
"""

import math
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd

from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.time_of_day import next_openings, usual_sizes
from .barrier_constants import GBM_VOLATILITY_KEYS
from .common import annualization_context
from .monte_carlo import fit_garch_model
from .volatility_models import (
    decay_weights,
    history_bars,
    recency_weights,
    usual_variances,
)

GBM_METHODS = frozenset({"mc_gbm", "mc_gbm_bb"})
DEFAULT_DRIFT_SHRINKAGE = 0.75
DEFAULT_EWMA_LAMBDA = 0.97
# The trend and the simulators learn from this many bars.
MODEL_BARS = 2_000


def bars_to_load(timeframe: str) -> int:
    """Bars that the volatility estimate looks at, which are more on short timeframes."""
    return max(MODEL_BARS, history_bars(TIMEFRAME_SECONDS[timeframe]))


class PastTrend(NamedTuple):
    """Growth of the average price per bar, as a log ratio, and how it compares with chance."""

    per_bar: float
    t_value: float
    bars: int


@dataclass(frozen=True)
class BarHistory:
    """Closed bars that a forecast may learn from.

    Volatility looks at all of them. The trend and the simulators only see the last
    ``sample`` bars, because a longer history would mix in older trends and regimes.
    """

    closes: np.ndarray
    times: Optional[np.ndarray]
    symbol: str
    timeframe: str
    sample: int = MODEL_BARS
    asked_at: Optional[float] = None  # The moment of the request, unless a test stands in the past of these bars.

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, symbol: str, timeframe: str) -> "BarHistory":
        closes = frame["close"].to_numpy(dtype=float)
        usable = np.isfinite(closes) & (closes > 0)
        times = frame["time"].to_numpy(dtype=float)[usable] if "time" in frame else None
        return cls(closes[usable], times, symbol, timeframe, asked_at=frame.attrs.get("asked_at"))

    def part(self, start: int, end: int) -> "BarHistory":
        """What a forecast could learn from the bars before ``end`` that begins with bar ``start``."""
        times = None if self.times is None else self.times[start:end]
        return replace(self, closes=self.closes[start:end], times=times, asked_at=None)

    def last(self, count: int) -> "BarHistory":
        """Only the last ``count`` bars, all of which the trend and the simulators see as well."""
        return replace(self.part(len(self.closes) - count, len(self.closes)), sample=count, asked_at=self.asked_at)

    @cached_property
    def returns(self) -> np.ndarray:
        if len(self.closes) < 3:
            raise ValueError("Calibration needs at least three prices.")
        return np.diff(np.log(self.closes))

    @property
    def model_closes(self) -> np.ndarray:
        return self.closes[-self.sample:]

    @property
    def model_returns(self) -> np.ndarray:
        return self.returns[-(self.sample - 1):]

    @cached_property
    def trend(self) -> PastTrend:
        changes = np.expm1(self.model_returns)
        mean, error = float(changes.mean()), float(changes.std(ddof=1)) / math.sqrt(len(changes))
        t_value = mean / error if error else math.copysign(math.inf, mean) if mean else 0.0
        return PastTrend(math.log1p(mean), t_value, len(changes) + 1)

    @cached_property
    def _sizes(self) -> np.ndarray:
        """Volatility that each return alone suggests.

        Absolute rather than squared returns, so that a few extreme bars do not
        dominate; the constant makes both agree for normal returns.
        """
        return np.abs(self.returns - self.returns.mean()) * math.sqrt(math.pi / 2)

    def openings(self, horizon: int) -> Optional[np.ndarray]:
        """When the coming bars open, if a week of past ones shows it."""
        if self.times is None:
            return None
        return next_openings(self.times, horizon, TIMEFRAME_SECONDS[self.timeframe], now=self.asked_at)

    def usual_sizes(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Usual size of each past return and each coming bar at its time of day.

        Relative to the average bar. All ones if the history shows no such pattern, as on most daily bars.
        """
        usual = None
        if self.times is not None:
            seconds, opens = TIMEFRAME_SECONDS[self.timeframe], self.openings(horizon)
            usual = usual_sizes(self._sizes, self.times[:-1], self.times[1:], horizon, seconds, opens)
        return usual or (np.ones(len(self.returns)), np.ones(horizon))

    def liveliness(self, horizon: int) -> float:
        """How far the price usually moves in the coming bars compared with an average one, by the time of day.

        This is how forecast_volatility_estimate gets from volatility_annualized to its forecast.
        """
        if self.times is None:
            return 1.0
        seconds = TIMEFRAME_SECONDS[self.timeframe]
        usual = usual_variances(self.returns, self.times, horizon, seconds, opens=self.openings(horizon))
        return math.sqrt(np.mean(usual.ahead))

    def volatility(self, horizon: int, decay: Optional[float] = None) -> float:
        """Volatility per bar expected over the next ``horizon`` bars.

        Each return is divided by the typical size for its time of day before recent
        bars are weighted, and the result is scaled to the hours that lie ahead.
        """
        past, coming = self.usual_sizes(horizon)
        # Slowly fading weights and at least four weeks of bars beat 0.99 to the power of a
        # bar's age over 2,000 bars on dates that no one had tested: the squared error of the
        # odds fell by 5% on M1, 2% on M5, H1 and H4, and 1% on M15 and D1.
        count = len(self.returns)
        weights = recency_weights(count, horizon) if decay is None else decay_weights(count, decay)
        return float(weights @ (self._sizes / past)) * float(np.sqrt(np.mean(coming**2)))


@dataclass(frozen=True)
class PathInputs:
    """What one method assumes about the bars ahead, for an average bar.

    ``price_drift`` is the growth of the average price and ``mu`` the mean log return.
    GBM gets both and its volatility ``sigma``. Other simulators model volatility
    themselves, so they get only the one that the drift mode defines.
    """

    price_drift: Optional[float]
    mu: Optional[float]
    sigma: Optional[float]
    # Where the trend comes from: past prices, the user, or nowhere.
    trend_basis: str
    # Usual size of the past returns that a simulator learns from, and of the coming bars.
    past_sizes: np.ndarray
    coming_sizes: np.ndarray

    @property
    def shares(self) -> np.ndarray:
        """Variance of each coming bar relative to the average one."""
        return self.coming_sizes**2 / np.mean(self.coming_sizes**2)

    @property
    def sigma_by_bar(self) -> np.ndarray:
        """Volatility of each coming bar."""
        return self.sigma * np.sqrt(self.shares)

    def with_trend(self, price_drift: float) -> "PathInputs":
        mu = None if self.sigma is None else price_drift - self.sigma**2 / 2
        return replace(self, price_drift=price_drift, mu=mu)

    def with_volatility(self, factor: float) -> "PathInputs":
        """The same trend of the average price, with larger or smaller moves."""
        return self if self.sigma is None else replace(self, sigma=self.sigma * factor).with_trend(self.price_drift)

    def per_bar(self) -> dict[str, float]:
        values = {"price_drift": self.price_drift, "mu": self.mu, "sigma": self.sigma}
        return {name: value for name, value in values.items() if value is not None}


def _kept_trend(mode: str, history: BarHistory, params: dict[str, Any]) -> float:
    """Growth of the average price per bar that is worth keeping."""
    trend = history.trend.per_bar
    if mode == "zero":
        return 0.0
    if mode == "adaptive":
        noise = float(history.model_returns.var(ddof=1)) / len(history.model_returns)
        return trend * trend**2 / (trend**2 + noise) if trend else 0.0
    if mode != "shrunk":
        raise ValueError(f"Unknown drift_mode: {mode}. Use shrunk, adaptive, zero, historical or manual.")
    shrinkage = float(params.get("drift_shrinkage", DEFAULT_DRIFT_SHRINKAGE))
    if not 0 <= shrinkage <= 1:
        raise ValueError("drift_shrinkage must be in [0, 1].")
    return trend * (1 - shrinkage)


def _volatility_estimate(mode: str, returns: np.ndarray, decay: float) -> float:
    if mode == "historical":
        return float(returns.std(ddof=1))
    if mode == "robust":
        return float(np.median(abs(returns - np.median(returns)))) * 1.4826022185
    if mode == "garch":
        fitted, scale = fit_garch_model(returns)
        return math.sqrt(float(fitted.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])) / scale
    if mode == "ewma":
        weights = decay_weights(len(returns), decay)
        return math.sqrt(float(weights @ (returns - weights @ returns) ** 2))
    raise ValueError(f"Unknown volatility_mode: {mode}. Use adaptive, historical, ewma, robust, garch or manual.")


def with_drift(prices: Any, drift: float) -> np.ndarray:
    """Tilt a history around its last price so that its mean log return is ``drift``."""
    values = np.asarray(prices, dtype=float)
    bars_ago = np.arange(len(values) - 1, -1, -1)
    return values * np.exp((np.diff(np.log(values)).mean() - drift) * bars_ago)


def _given_per_bar(params: dict[str, Any], history: BarHistory) -> dict[str, float]:
    """The user's annual ``mu`` and ``sigma``, per bar."""
    given = {}
    for name in ("mu", "sigma"):
        if params.get(name) is None:
            continue
        value = float(params[name])
        if not math.isfinite(value) or (name == "sigma" and value <= 0):
            raise ValueError("Annual drift must be finite and volatility must be finite and positive.")
        bars, _ = annualization_context(
            history.timeframe, history.symbol, observed_times=history.times, observed_timeframe=history.timeframe,
        )
        given[name] = value / (bars if name == "mu" else math.sqrt(bars))
    return given


def path_inputs(method: str, params: dict[str, Any], history: BarHistory, *, horizon: int) -> PathInputs:
    """Trend and volatility per bar for one simulator."""
    gbm = method in GBM_METHODS
    if not gbm and GBM_VOLATILITY_KEYS.intersection(params):
        raise ValueError("Volatility settings require method=mc_gbm or mc_gbm_bb.")
    given = _given_per_bar(params, history)
    drift = params.get("drift_mode", "manual" if "mu" in given else "shrunk")
    volatility = params.get("volatility_mode", "manual" if "sigma" in given else "adaptive")
    if (drift == "manual") != ("mu" in given) or (volatility == "manual") != ("sigma" in given):
        raise ValueError("Use mu only with manual drift and sigma only with manual volatility.")
    if "drift_shrinkage" in params and drift != "shrunk":
        raise ValueError("drift_shrinkage requires drift_mode=shrunk.")
    if "ewma_lambda" in params and (not gbm or volatility not in ("ewma", "adaptive")):
        raise ValueError("ewma_lambda requires EWMA or adaptive volatility.")
    decay = float(params.get("ewma_lambda", DEFAULT_EWMA_LAMBDA))
    if not 0 < decay < 1:
        raise ValueError("ewma_lambda must be between 0 and 1.")

    price_drift = None
    mu = given.get("mu")
    if drift == "historical":
        mu = float(history.model_returns.mean())
    elif drift != "manual":
        price_drift = _kept_trend(drift, history, params)
    sigma = given.get("sigma")
    if sigma:
        sigma *= history.liveliness(horizon)
    if gbm and volatility == "adaptive":
        sigma = history.volatility(horizon, decay if "ewma_lambda" in params else None)
    elif gbm and volatility != "manual":
        sigma = _volatility_estimate(volatility, history.model_returns, decay)
    if gbm:
        sigma += 1e-12  # prices that never moved
        if not math.isfinite(sigma):
            raise ValueError("Estimated volatility must be finite.")
        if price_drift is None:
            price_drift = mu + sigma**2 / 2
        mu = price_drift - sigma**2 / 2
    past, coming = history.usual_sizes(horizon)
    basis = {"manual": "given", "zero": "none"}.get(drift, "past")
    return PathInputs(price_drift, mu, sigma, basis, past[-(history.sample - 1):], coming)
