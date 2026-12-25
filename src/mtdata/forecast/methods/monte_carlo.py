"""A random walk with assumptions of your own, and the calm and wild phases of a market."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from ...shared.constants import TIMEFRAME_SECONDS
from ...utils.coercion import finite_real, round_significant
from ..forecast_registry import ForecastRegistry
from ..forecast_validation import forecast_count
from ..interface import ForecastCallContext, ForecastMethod, ForecastResult
from ..monte_carlo import fit_gaussian_hmm_1d
from ..requests import forecast_ci_alpha
from ..volatility_models import usual_variances

_FEWEST_ENDS = 2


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
class MarketPhaseMethod(ForecastMethod):
    """The last price, and whether the market is in a calm or in a wild phase now.

    A hidden Markov model finds phases of different volatility. Moves are compared with what is
    usual at their hour. Otherwise the phases follow the clock: on M15, the hour explained 20% of
    when a bar counted as wild, and 4% with the comparison.
    """

    PARAMS: List[Dict[str, Any]] = [
        {"name": "n_states", "type": "int", "description": "Most market phases to tell apart, up to 6 (default: 2)."},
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

    def prepare_forecast_call(
        self, params: Dict[str, Any], call_kwargs: Dict[str, Any], context: ForecastCallContext,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        target = context.target_info or {}
        return params, {
            **call_kwargs, "opened": context.history_df["time"].to_numpy(dtype=float),
            "seconds": None if target.get("mode") == "custom" else TIMEFRAME_SECONDS[context.timeframe],
            # These changes have the unit of the target, or are in percent already.
            "relative": not target.get("transform", "").startswith(("diff", "pct(")),
        }

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        *,
        quantity: str = "price",
        opened: Optional[np.ndarray] = None,
        seconds: Optional[int] = None,
        relative: bool = True,
        **kwargs: Any,
    ) -> ForecastResult:
        """``opened`` says when the bars of the history opened, and ``seconds`` how long they are, if hours matter."""
        horizon, states = forecast_count("horizon", horizon), forecast_count("n_states", params.get("n_states", 2), maximum=6)
        values, returns = series.to_numpy(dtype=float), quantity == "return"
        if not returns and (values <= 0).any():
            raise ValueError("Market phases are found in percentage changes, which need values above 0.")
        moves = values if returns else np.diff(np.log(values))
        metadata: Dict[str, Any] = {}
        if np.any(moves):
            if opened is not None and seconds:
                usual = usual_variances(moves, opened[-(len(moves) + 1):], 1, seconds)
                moves = moves / np.sqrt(usual.scale)
            metadata = _phases(moves, states, "volatility_pct_per_bar" if relative else "volatility_per_bar")
        return ForecastResult(
            forecast=np.full(horizon, 0.0 if returns else values[-1]), params_used={"n_states": states}, metadata=metadata,
        )


def _phases(moves: np.ndarray, states: int, name: str) -> Dict[str, Any]:
    """The phases of a history, the calmest first, with their volatility under ``name``."""
    fitted = fit_gaussian_hmm_1d(moves, states)
    phases = [{name: round_significant((100 if "pct" in name else 1) * float(sigma), 3)} for sigma in fitted["sigma"]]
    if len(phases) == 1:
        return {"market_phases": phases, "warnings": ["This history shows no separate calm and wild phases."]}
    ending = 1 - np.diag(fitted["trans"])
    for phase, now, bars, end in zip(
        phases, fitted["last_filtered_probabilities"], fitted["state_occupancy"] * len(moves), ending,
    ):
        phase["probability_now"] = round(float(now), 2)
        # How long a phase lasts is a guess if it has hardly ever ended.
        if bars * end >= _FEWEST_ENDS:
            phase["average_bars"] = round_significant(float(1 / end), 2)
    return {"market_phases": [phases[index] for index in np.argsort(fitted["sigma"])]}
