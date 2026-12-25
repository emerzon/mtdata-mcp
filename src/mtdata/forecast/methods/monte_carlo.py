"""Forecasts from a random walk, and from simulated calm and wild market phases."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from ...utils.coercion import finite_real
from ..common import interval_from_paths
from ..forecast_registry import ForecastRegistry
from ..forecast_validation import forecast_count
from ..interface import ForecastMethod, ForecastResult
from ..monte_carlo import simulate_hmm_mc
from ..requests import forecast_ci_alpha


@ForecastRegistry.register("mc_gbm")
class RandomWalkMethod(ForecastMethod):
    """Geometric Brownian motion: a random walk with a constant trend and volatility.

    The median and the range have exact formulas, so nothing needs to be simulated. There is
    no trend unless you assume one: on past prices of 15 markets, continuing the trend of the
    history made the errors larger on every timeframe.
    """

    PARAMS: List[Dict[str, Any]] = [
        {
            "name": "mu", "type": "float",
            "description": "Trend that you assume, as log change per bar: 0.001 is about 0.1% (default: 0).",
        },
        {
            "name": "sigma", "type": "float",
            "description": "Volatility that you assume, as standard deviation of the log change per bar (default: recent volatility).",
        },
    ]

    @property
    def name(self) -> str:
        return "mc_gbm"

    @property
    def category(self) -> str:
        return "monte_carlo"

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": False, "ci": True}

    def has_own_range(self, params: Dict[str, Any], *, smoothed: bool = False) -> bool:
        return params.get("sigma") is not None

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        *,
        quantity: str = "price",
        ci_alpha: Any = None,
        **kwargs: Any,
    ) -> ForecastResult:
        bars, alpha = np.arange(1, forecast_count("horizon", horizon) + 1), forecast_ci_alpha(ci_alpha)
        mu = finite_real(params.get("mu", 0.0))
        if mu is None:
            raise ValueError("mu must be a number: the log change per bar, for example 0.001.")
        if (sigma := params.get("sigma")) is not None:
            sigma = finite_real(sigma)
            if sigma is None or sigma <= 0:
                raise ValueError("sigma must be a number above 0: the standard deviation of the log change per bar.")
        values, returns = series.to_numpy(dtype=float), quantity == "return"
        if not returns and (values <= 0).any():
            raise ValueError("A random walk needs values above 0.")
        if sigma is None and alpha is not None:
            sigma = float(np.sqrt(np.mean(((values if returns else np.diff(np.log(values))) - mu) ** 2)))

        center = np.full(len(bars), mu) if returns else np.log(values[-1]) + mu * bars
        shown = (lambda path: path) if returns else np.exp
        bounds = None
        if alpha is not None:
            spread = norm.ppf(1 - alpha / 2) * sigma * (1 if returns else np.sqrt(bars))
            bounds = (shown(center - spread), shown(center + spread))
        used = {"mu": mu} if sigma is None else {"mu": mu, "sigma": sigma}
        return ForecastResult(forecast=shown(center), ci_values=bounds, params_used=used)


@ForecastRegistry.register("hmm_mc")
class RegimeSimulationMethod(ForecastMethod):
    """Simulated paths that switch between calm and wild market phases.

    A hidden Markov model finds the phases and tells how likely each one is now. The paths
    have no trend on average, so the forecast is the last price, and the range is what counts.
    """

    PARAMS: List[Dict[str, Any]] = [
        {"name": "n_states", "type": "int", "description": "Most market phases to tell apart, up to 6 (default: 2)."},
        {"name": "n_sims", "type": "int", "description": "Simulated paths (default: 10000)."},
        {"name": "seed", "type": "int", "description": "Random seed: the same seed gives the same range (default: 42)."},
    ]

    @property
    def name(self) -> str:
        return "hmm_mc"

    @property
    def category(self) -> str:
        return "monte_carlo"

    @property
    def required_packages(self) -> List[str]:
        return ["statsmodels"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": False, "ci": True}

    def has_own_range(self, params: Dict[str, Any], *, smoothed: bool = False) -> bool:
        return not smoothed

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        *,
        quantity: str = "price",
        ci_alpha: Any = None,
        **kwargs: Any,
    ) -> ForecastResult:
        horizon, alpha = forecast_count("horizon", horizon), forecast_ci_alpha(ci_alpha)
        used = {
            "n_states": forecast_count("n_states", params.get("n_states", 2), maximum=6),
            "n_sims": forecast_count("n_sims", params.get("n_sims", 10_000), maximum=1_000_000),
            "seed": forecast_count("seed", params.get("seed", 42), minimum=0, maximum=2**32 - 1),
        }
        values, returns = series.to_numpy(dtype=float), quantity == "return"
        prices = np.exp(np.concatenate([[0.0], np.cumsum(values)])) if returns else values
        simulated = simulate_hmm_mc(prices, horizon, price_drift=0.0, **used)
        point = np.full(horizon, 0.0 if returns else values[-1])
        bounds, metadata = interval_from_paths(simulated["return_paths" if returns else "price_paths"], alpha)
        if bounds is not None:
            # The average path is the last price. A very narrow range around the median could miss it.
            bounds = (np.minimum(bounds[0], point), np.maximum(bounds[1], point))
        stay = np.diag(simulated["trans"])
        metadata["market_phases"] = [
            {
                "volatility_pct_per_bar": float(f"{100 * simulated['sigma'][phase]:.3g}"),
                "probability_now": round(float(simulated["init"][phase]), 3),
                "average_bars": round(float(1 / max(1 - stay[phase], 1e-6)), 1),
            }
            for phase in np.argsort(simulated["sigma"])
        ]
        return ForecastResult(forecast=point, ci_values=bounds, params_used=used, metadata=metadata)
