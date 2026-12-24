"""One forecast from several methods."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...utils.coercion import UNPARSED_BOOL, parse_bool_like
from ..common import _normalize_weights
from ..forecast_registry import (
    ForecastRegistry,
    get_available_forecast_methods,
    license_notes,
)
from ..forecast_validation import (
    ensemble_cv_window,
    ensemble_members,
    ensemble_mode,
    finite_forecast_array,
    forecast_count,
    forecast_parameter_error,
)
from ..interface import ForecastCallContext, ForecastMethod, ForecastResult


def _member_params(members: List[str], given: Any) -> Dict[str, Dict[str, Any]]:
    """The settings of each member, refused if a method or one of its settings does not exist."""
    given = {} if given is None else given
    if not isinstance(given, dict) or not all(isinstance(value, dict) for value in given.values()):
        raise ValueError('Ensemble method_params must name settings per method, for example {"theta": {"seasonality": 24}}.')
    params = {str(name).strip().lower(): dict(value) for name, value in given.items()}
    if others := sorted(set(params) - set(members)):
        raise ValueError(f"Ensemble method_params has settings for methods that are not combined: {', '.join(others)}.")
    for name, settings in params.items():
        if (error := forecast_parameter_error(name, settings)) is not None:
            raise ValueError(error["error"])
    return {name: params.get(name, {}) for name in members}


def _member_forecast(
    name: str, series: pd.Series, horizon: int, seasonality: int, params: Dict[str, Any],
    settings: Dict[str, Any], context: Optional[ForecastCallContext], unseen: int = 0,
) -> np.ndarray:
    """The forecast of one method, without the last ``unseen`` bars that ``context`` knows."""
    member, params, settings = ForecastRegistry.get(name), dict(params), dict(settings)
    if params.get("seasonality") is not None:
        seasonality = forecast_count("seasonality", params["seasonality"], minimum=0)
    try:
        if context is not None:
            history = context.history_df.iloc[:len(context.history_df) - unseen]
            params, settings = member.prepare_forecast_call(params, settings, replace(
                context, method=name, seasonality=seasonality, history_df=history, target_series=series,
            ))
        path = finite_forecast_array(
            member.forecast(series, horizon, seasonality, params, **settings).forecast, (horizon,),
        )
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
            "name": "mode", "type": "str",
            "description": "average, or rmse_weighted to give methods with smaller recent errors more weight (default: average).",
        },
        {"name": "weights", "type": "list", "description": "Your own weights, one per method, with mode=average."},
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
        members, mode = ensemble_members(params), ensemble_mode(params)
        show = parse_bool_like(params.get("expose_components", True))
        if show is UNPARSED_BOOL:
            raise ValueError("Ensemble expose_components must be true or false.")
        available = set(get_available_forecast_methods()) - {"ensemble"}
        if unknown := [name for name in members if name not in available]:
            raise ValueError(f"Ensemble methods are unavailable or unknown: {', '.join(unknown)}")
        member_params = _member_params(members, params.get("method_params"))
        settings = {key: kwargs[key] for key in ("quantity", "timeframe", "as_of") if key in kwargs}
        used: Dict[str, Any] = {"methods": members, "mode": mode, "expose_components": show}
        if any(member_params.values()):
            used["method_params"] = {name: value for name, value in member_params.items() if value}
        found: Dict[str, Any] = {}

        def members_forecast(unseen: int = 0) -> np.ndarray:
            history = series.iloc[:len(series) - unseen]
            return np.array([
                _member_forecast(name, history, horizon, seasonality, member_params[name], settings, context, unseen)
                for name in members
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
        found["weights"] = {name: round(weight, 4) for name, weight in zip(members, weights.tolist())}
        if show:
            found["components"] = dict(zip(members, paths.tolist()))
        if notes := license_notes(members):
            found["warnings"] = notes
        return ForecastResult(forecast=weights @ paths, params_used=used, metadata=found)
