"""Translate annual public GBM inputs into log returns per simulation step."""

import math
from typing import Any

import numpy as np

from .barrier_constants import GBM_CALIBRATION_KEYS
from .common import annualization_context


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


def gbm_inputs(
    method: str, params: dict[str, Any], prices: np.ndarray, symbol: str, timeframe: str,
    times: Any = None,
) -> dict[str, float]:
    if not GBM_CALIBRATION_KEYS.intersection(params):
        return {}
    if method not in {"mc_gbm", "mc_gbm_bb"}:
        raise ValueError("GBM calibration requires method=mc_gbm or mc_gbm_bb.")
    bars, _ = annualization_context(timeframe, symbol, observed_times=times, observed_timeframe=timeframe)
    inputs = {}
    for name, scale in (("mu", bars), ("sigma", math.sqrt(bars))):
        if name in params:
            value = float(params[name])
            if not math.isfinite(value) or (name == "sigma" and value <= 0):
                raise ValueError("Annual GBM drift must be finite and volatility must be finite and positive.")
            inputs[name] = value / scale
    drift = params.get("drift_mode", "manual" if "mu" in inputs else "historical")
    vol = params.get("volatility_mode", "manual" if "sigma" in inputs else "historical")
    if (drift == "manual") != ("mu" in inputs) or (vol == "manual") != ("sigma" in inputs):
        raise ValueError("Use mu only with manual drift and sigma only with manual volatility.")
    if "drift_shrinkage" in params and drift != "shrunk":
        raise ValueError("drift_shrinkage requires drift_mode=shrunk.")
    if "ewma_lambda" in params and "ewma" not in (vol, drift):
        raise ValueError("ewma_lambda requires EWMA drift or volatility.")
    if len(prices) < 3 or np.any(prices <= 0) or not np.isfinite(prices).all():
        raise ValueError("Calibration needs at least three finite positive prices.")
    r = np.diff(np.log(prices))
    mean = float(r.mean())
    decay = float(params.get("ewma_lambda", 0.97))
    if not 0 < decay < 1:
        raise ValueError("ewma_lambda must be between 0 and 1.")
    if "ewma" in (vol, drift):
        weights = decay ** np.arange(len(r) - 1, -1, -1)
        weights /= weights.sum()
        weighted_mean = float(weights @ r)
    if drift == "zero":
        inputs["mu"] = 0.0
    elif drift == "shrunk":
        shrinkage = float(params.get("drift_shrinkage", 0.75))
        if not 0 <= shrinkage <= 1:
            raise ValueError("drift_shrinkage must be in [0, 1].")
        inputs["mu"] = mean * (1 - shrinkage)
    elif drift == "adaptive":
        noise = float(r.var(ddof=1)) / len(r)
        inputs["mu"] = mean * mean**2 / (mean**2 + noise) if mean else 0.0
    elif drift == "ewma":
        inputs["mu"] = weighted_mean
    elif drift != "manual":
        if drift != "historical":
            raise ValueError(f"Unknown drift_mode: {drift}")
        inputs["mu"] = mean
    if vol == "robust":
        inputs["sigma"] = float(np.median(abs(r - np.median(r)))) * 1.4826022185
    elif vol == "garch":
        inputs["sigma"] = _garch_sigma(r)
    elif vol == "ewma":
        inputs["sigma"] = math.sqrt(float(weights @ ((r - weighted_mean) ** 2)))
    elif vol != "manual":
        if vol != "historical":
            raise ValueError(f"Unknown volatility_mode: {vol}")
        inputs["sigma"] = float(r.std(ddof=1)) + 1e-12
    if not math.isfinite(inputs["sigma"]) or inputs["sigma"] <= 0:
        raise ValueError("Estimated volatility must be finite and positive.")
    return inputs
