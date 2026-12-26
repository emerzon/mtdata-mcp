"""One forecast from several methods."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...utils.coercion import UNPARSED_BOOL, parse_bool_like
from ..common import _normalize_weights
from ..forecast_registry import ForecastRegistry, license_notes
from ..forecast_validation import (
    ensemble_cv_window,
    ensemble_member_params,
    ensemble_mode,
    finite_forecast_array,
    forecast_count,
)
from ..interface import ForecastCallContext, ForecastMethod, ForecastResult
from ..lookback import default_training_bars
from ..sizes import LearnedSeries, learned_series


def _member_season(params: Dict[str, Any], seasonality: int) -> int:
    given = params.get("seasonality")
    return seasonality if given is None else forecast_count("seasonality", given, minimum=0)


def _member_forecast(
    name: str, series: pd.Series, horizon: int, seasonality: int, params: Dict[str, Any],
    settings: Dict[str, Any], context: Optional[ForecastCallContext],
) -> np.ndarray:
    """The forecast that a method makes alone, also with the history that it uses alone if the request names none."""
    member, params, settings = ForecastRegistry.get(name), dict(params), dict(settings)
    learned = LearnedSeries(series, _member_season(params, seasonality))
    try:
        if context is not None:
            if not {"lookback", "start"} & set(context.window):
                series = series.iloc[-default_training_bars(name, horizon, context.timeframe, params):]
            history = context.history_df.loc[:series.index[-1]]
            learned = learned_series(
                series, history["time"].loc[series.index], context.coming, method=name, params=params, seasonality=learned.seasonality,
                timeframe=context.timeframe, target=context.target_info,
            )
            params, settings = member.prepare_forecast_call(params, settings, replace(
                context, method=name, seasonality=learned.seasonality, target_series=series, history_df=history,
            ))
        result = member.forecast(learned.values, horizon, learned.seasonality, params, **settings)
        path = finite_forecast_array(learned.restore(result).forecast, (horizon,))
    except Exception as exc:
        raise ValueError(f"Ensemble method {name} failed: {exc}") from exc
    if path is None:
        raise ValueError(f"Ensemble method {name} did not return one finite value per bar.")
    return path


def _weights_from_errors(rmse: np.ndarray) -> np.ndarray:
    """Weights that fall with the square of the error, as is best for errors that are independent."""
    if (perfect := rmse == 0).any():
        return perfect / perfect.sum()
    weights = (rmse.min() / rmse) ** 2
    return weights / weights.sum()


@ForecastRegistry.register("ensemble")
class EnsembleMethod(ForecastMethod):
    """Combine the forecasts of several methods into one.

    On past prices of 15 markets, weights from recent errors were no better than the plain
    average. They help where methods differ in skill: forecasts of the range of bars had 2%
    smaller errors with them.
    """

    PARAMS: List[Dict[str, Any]] = [
        {"name": "methods", "type": "list", "description": "Methods to combine (default: naive, theta, fourier_ols)."},
        {
            "name": "mode", "type": "str", "choices": ["average", "rmse_weighted"],
            "description": "average, or rmse_weighted to give methods with smaller recent errors more weight (default: average).",
        },
        {"name": "weights", "type": "list", "description": "Your own weights, one per method, with mode=average."},
        {
            "name": "seasonality", "type": "int",
            "description": "Bars after which the pattern repeats, for all methods that know patterns, or 0 for none.",
        },
        {"name": "method_params", "type": "dict", "description": 'Settings per method, for example {"theta": {"seasonality": 24}}.'},
        {
            "name": "cv_points", "type": "int",
            "description": "Past forecasts per method that decide the weights of rmse_weighted (default: 6, or 2 per method).",
        },
        {
            "name": "min_train_size", "type": "int",
            "description": "Fewest bars before each of those past forecasts (default: 30, or 3 times the horizon).",
        },
        {"name": "expose_components", "type": "bool", "description": "Show the forecast of each method (default: true)."},
    ]

    @property
    def name(self) -> str:
        return "ensemble"

    @property
    def category(self) -> str:
        return "ensemble"

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": False}

    def asked_season(self, params: Dict[str, Any], seasonality: int) -> Optional[int]:
        """The longest one that its methods insist on."""
        asked = [
            ForecastRegistry.get(name).asked_season(own, _member_season(own, seasonality))
            for name, own in ensemble_member_params(params).items()
        ]
        return max((season for season in asked if season is not None), default=super().asked_season(params, seasonality))

    def prepare_forecast_call(
        self, params: Dict[str, Any], call_kwargs: Dict[str, Any], context: ForecastCallContext,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return params, {**call_kwargs, "context": context}

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        *,
        context: Optional[ForecastCallContext] = None,
        **kwargs: Any,
    ) -> ForecastResult:
        member_params, mode = ensemble_member_params(params), ensemble_mode(params)
        members = list(member_params)
        show = parse_bool_like(params.get("expose_components", True))
        if show is UNPARSED_BOOL:
            raise ValueError("Ensemble expose_components must be true or false.")
        settings = {key: kwargs[key] for key in ("quantity", "timeframe", "as_of") if key in kwargs}
        used: Dict[str, Any] = {"methods": members, "mode": mode, "expose_components": show}
        if any(member_params.values()):
            used["method_params"] = {name: value for name, value in member_params.items() if value}
        found: Dict[str, Any] = {}

        def members_forecast(unseen: int = 0) -> np.ndarray:
            history, known = series.iloc[:len(series) - unseen], context
            if context is not None and unseen:
                known = replace(context, coming=context.history_df["time"].iloc[-unseen:][:horizon])
            return np.array([
                _member_forecast(name, history, horizon, seasonality, own, settings, known)
                for name, own in member_params.items()
            ])

        given = params.get("weights")
        if mode == "average":
            weights = np.full(len(members), 1 / len(members))
            if given is not None:
                weights = _normalize_weights(given, len(members), clip_negative=False)
                if weights is None:
                    raise ValueError(
                        f"Ensemble weights must be exactly {len(members)} numbers from 0 that are not all 0, one per method."
                    )
        else:
            if given is not None:
                raise ValueError("Your own ensemble weights require mode=average.")
            tests, shortest = ensemble_cv_window(params, len(members), horizon)
            used |= {"cv_points": tests, "min_train_size": shortest}
            if len(series) < shortest + tests - 1 + horizon:
                raise ValueError(
                    f"Ensemble mode {mode} needs {shortest + tests - 1 + horizon} bars to test its methods; "
                    f"{len(series)} are available. Lower cv_points or min_train_size, or use mode=average."
                )
            errors = np.array([
                members_forecast(unseen) - series.to_numpy(dtype=float)[len(series) - unseen:][:horizon]
                for unseen in range(horizon, horizon + tests)
            ])
            largest = np.abs(errors).max() or 1.0
            rmse = largest * np.sqrt(np.mean((errors / largest) ** 2, axis=(0, 2)))
            weights = _weights_from_errors(rmse)
            found["cv_rmse"] = dict(zip(members, rmse.tolist()))

        paths = members_forecast()
        if np.ptp(weights) < 1e-9:  # Equal numbers would say no more than the names.
            found["methods"] = members
        else:
            found["weights"] = {name: round(weight, 4) for name, weight in zip(members, weights.tolist())}
        if show:
            found["components"] = dict(zip(members, paths.tolist()))
        if notes := license_notes(members):
            found["warnings"] = notes
        return ForecastResult(forecast=weights @ paths, params_used=used, metadata=found)
