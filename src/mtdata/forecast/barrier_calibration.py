"""Estimate the drift of every barrier simulator and the volatility of the GBM ones.

The defaults were chosen by scoring first-touch forecasts against what the market
did next on forex, index, crypto and stock history from M5 to D1:

* Volatility follows recent bars and the time of day. A flat average over the
  whole history overstated how often barriers are touched in every setting.
* Drift keeps a quarter of the historical trend. The rest is almost entirely
  estimation noise, and trading on it makes random walks look profitable. The
  other simulators learn their drift from the same history, so they get it too.

The trend is that of the average price, not of the log price. A log price without
drift still lifts the average price by half the variance, which would show up as a
profit on every long trade in a volatile symbol.
"""

import math
from typing import Any, Optional

import numpy as np

from ..shared.constants import TIMEFRAME_SECONDS
from .barrier_constants import GBM_VOLATILITY_KEYS
from .common import (
    annualization_context,
    next_times_from_last,
    uses_standard_weekend_projection,
)

GBM_METHODS = frozenset({"mc_gbm", "mc_gbm_bb"})
DEFAULT_DRIFT_SHRINKAGE = 0.75
# Weight of the previous estimate after each bar: an average age of 100 bars.
ADAPTIVE_DECAY = 0.99
# Bars' worth of the overall average mixed into each time-of-day estimate.
_SLOT_PRIOR_BARS = 10


def _garch_sigma(returns: np.ndarray) -> float:
    if len(returns) < 50:
        raise ValueError("GARCH volatility needs at least 50 returns.")
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ValueError("GARCH volatility requires arch.") from exc
    fit = arch_model(100 * returns, mean="Constant", p=1, q=1).fit(disp="off")
    if fit.convergence_flag:
        raise ValueError("GARCH estimation did not converge.")
    return math.sqrt(float(fit.forecast(horizon=1).variance.iloc[-1, 0])) / 100


def _time_of_day_slots(
    times: Any, count: int, horizon: int, symbol: Optional[str], timeframe: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clock slot of each past return and of each upcoming bar, if they can vary."""
    seconds = TIMEFRAME_SECONDS.get(timeframe)
    if times is None or not seconds or seconds >= 86_400:
        return None
    epochs = np.asarray(times, dtype=float)
    if epochs.size != count + 1 or not np.isfinite(epochs).all():
        return None

    def slots(moments: Any) -> np.ndarray:
        return (np.asarray(moments, dtype=float) % 86_400 // max(3600, seconds)).astype(int)

    # The bars that followed the same moment last week already reflect this
    # symbol's sessions, breaks and weekend, so repeat them where possible.
    past = slots(epochs[1:])
    start = int(np.searchsorted(epochs, epochs[-1] - 7 * 86_400, side="right"))
    if 0 < start < epochs.size:
        return past, np.resize(past[start - 1:], horizon)
    return past, slots(next_times_from_last(
        epochs[-1], seconds, horizon, timeframe=timeframe, symbol=symbol, observed_times=epochs,
        skip_weekends=uses_standard_weekend_projection(symbol, seconds),
    ))


def adaptive_sigma(
    prices: np.ndarray, times: Any, horizon: int, *, symbol: Optional[str], timeframe: str,
    decay: float = ADAPTIVE_DECAY,
) -> float:
    """Volatility per bar expected over the next ``horizon`` bars.

    Uses absolute rather than squared returns so that a few extreme bars do not
    dominate; the constant makes both agree for normal returns. Each return is
    divided by the typical size for its time of day before recent bars are
    weighted, and the result is scaled to the hours that lie ahead.
    """
    returns = np.diff(np.log(np.asarray(prices, dtype=float)))
    size = np.abs(returns - returns.mean()) * math.sqrt(math.pi / 2)
    average = float(size.mean())
    if not average > 0:
        return 0.0
    ahead = 1.0
    slots = _time_of_day_slots(times, len(size), horizon, symbol, timeframe)
    if slots is not None:
        past, future = slots
        count = 86_400 // 3600
        totals = np.bincount(past, size, count) + _SLOT_PRIOR_BARS * average
        profile = totals / ((np.bincount(past, minlength=count) + _SLOT_PRIOR_BARS) * average)
        size = size / profile[past]
        ahead = float(np.sqrt(np.mean(profile[future] ** 2)))
    weights = decay ** np.arange(len(size) - 1, -1, -1)
    return float(weights @ size / weights.sum()) * ahead


def _price_drift_estimate(mode: str, returns: np.ndarray, params: dict[str, Any]) -> float:
    """Growth of the average price per bar, as a log ratio, that is worth keeping."""
    trend = float(np.log1p(np.expm1(returns).mean()))
    if mode == "zero":
        return 0.0
    if mode == "adaptive":
        noise = float(returns.var(ddof=1)) / len(returns)
        return trend * trend**2 / (trend**2 + noise) if trend else 0.0
    if mode != "shrunk":
        raise ValueError(f"Unknown drift_mode: {mode}")
    shrinkage = float(params.get("drift_shrinkage", DEFAULT_DRIFT_SHRINKAGE))
    if not 0 <= shrinkage <= 1:
        raise ValueError("drift_shrinkage must be in [0, 1].")
    return trend * (1 - shrinkage)


def _volatility_estimate(mode: str, returns: np.ndarray, decay: float) -> float:
    if mode == "historical":
        return float(returns.std(ddof=1)) + 1e-12
    if mode == "robust":
        return float(np.median(abs(returns - np.median(returns)))) * 1.4826022185
    if mode == "garch":
        return _garch_sigma(returns)
    if mode == "ewma":
        weights = decay ** np.arange(len(returns) - 1, -1, -1)
        center = np.average(returns, weights=weights)
        return math.sqrt(float(np.average((returns - center) ** 2, weights=weights)))
    raise ValueError(f"Unknown volatility_mode: {mode}")


def with_drift(prices: Any, drift: float) -> np.ndarray:
    """Tilt a history around its last price so that its mean log return is ``drift``."""
    values = np.asarray(prices, dtype=float)
    bars_ago = np.arange(len(values) - 1, -1, -1)
    return values * np.exp((np.diff(np.log(values)).mean() - drift) * bars_ago)


def path_inputs(
    method: str, params: dict[str, Any], prices: np.ndarray, symbol: str, timeframe: str,
    times: Any = None, *, horizon: int = 1,
) -> dict[str, float]:
    """Drift and volatility per bar for one simulator.

    ``mu`` is the mean log return and ``price_drift`` the growth of the average price.
    GBM gets both plus its volatility ``sigma``. Other simulators model volatility
    themselves, so they get only the one that the drift mode defines.
    """
    gbm = method in GBM_METHODS
    if not gbm and GBM_VOLATILITY_KEYS.intersection(params):
        raise ValueError("Volatility settings require method=mc_gbm or mc_gbm_bb.")
    inputs = {}
    for name in ("mu", "sigma"):
        if name in params:
            value = float(params[name])
            if not math.isfinite(value) or (name == "sigma" and value <= 0):
                raise ValueError("Annual drift must be finite and volatility must be finite and positive.")
            bars, _ = annualization_context(
                timeframe, symbol, observed_times=times, observed_timeframe=timeframe,
            )
            inputs[name] = value / (bars if name == "mu" else math.sqrt(bars))
    drift = params.get("drift_mode", "manual" if "mu" in inputs else "shrunk")
    vol = params.get("volatility_mode", "manual" if "sigma" in inputs else "adaptive")
    if (drift == "manual") != ("mu" in inputs) or (vol == "manual") != ("sigma" in inputs):
        raise ValueError("Use mu only with manual drift and sigma only with manual volatility.")
    if "drift_shrinkage" in params and drift != "shrunk":
        raise ValueError("drift_shrinkage requires drift_mode=shrunk.")
    if "ewma_lambda" in params and drift != "ewma" and vol not in ("ewma", "adaptive"):
        raise ValueError("ewma_lambda requires EWMA drift, or EWMA or adaptive volatility.")
    if len(prices) < 3 or np.any(prices <= 0) or not np.isfinite(prices).all():
        raise ValueError("Calibration needs at least three finite positive prices.")
    decay = float(params.get("ewma_lambda", 0.97))
    if not 0 < decay < 1:
        raise ValueError("ewma_lambda must be between 0 and 1.")
    returns = np.diff(np.log(prices))
    if drift == "historical":
        inputs["mu"] = float(returns.mean())
    elif drift == "ewma":
        inputs["mu"] = float(np.average(returns, weights=decay ** np.arange(len(returns) - 1, -1, -1)))
    elif drift != "manual":
        inputs["price_drift"] = _price_drift_estimate(drift, returns, params)
    if not gbm:
        return inputs
    if vol == "adaptive":
        inputs["sigma"] = adaptive_sigma(
            prices, times, horizon, symbol=symbol, timeframe=timeframe,
            decay=decay if "ewma_lambda" in params else ADAPTIVE_DECAY,
        ) + 1e-12
    elif vol != "manual":
        inputs["sigma"] = _volatility_estimate(vol, returns, decay)
    if not math.isfinite(inputs["sigma"]) or inputs["sigma"] <= 0:
        raise ValueError("Estimated volatility must be finite and positive.")
    half_variance = inputs["sigma"] ** 2 / 2
    if "mu" in inputs:
        inputs["price_drift"] = inputs["mu"] + half_variance
    else:
        inputs["mu"] = inputs["price_drift"] - half_variance
    return inputs
