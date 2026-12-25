from __future__ import annotations

import inspect
import json
import logging
import warnings
from typing import Any, Dict, List, Optional

import pandas as pd

from ...utils.coercion import coerce_cli_scalar, whole_numbers
from ..forecast_registry import ForecastRegistry
from ..interface import (
    ForecastMethod,
    ForecastResult,
    TrainResult,
)
from ..series_traits import LONGEST_FITTED_SEASON, season_in_use

logger = logging.getLogger(__name__)

# Settings that forecast prices better than those of the library, or as well in less time.
# TBATS draws a line through old prices if it may use a trend. On past prices of 15
# markets, that made its errors 13% larger.
_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "ARIMA": {"order": (1, 1, 1)},
    "AutoARIMA": {"approximation": True},
    "AutoTBATS": {"use_boxcox": False, "use_trend": False},
    "TBATS": {"use_boxcox": False, "use_trend": False},
}

# Models that estimate one value for every bar of the season.
_FITS_EVERY_SEASON_BAR = frozenset({"AutoARIMA", "AutoETS", "HoltWinters", "MSTL"})

# Models that repeat a season, even if the history shows none.
_ALWAYS_SEASONAL = frozenset({
    "SeasonalExponentialSmoothing", "SeasonalExponentialSmoothingOptimized", "SeasonalNaive", "SeasonalWindowAverage",
})

# What is left of a model without its season.
_WITHOUT_SEASON = {"HoltWinters": "Holt", "MSTL": "AutoETS"}

# What a price that stays where it is, or that drifts, means for its returns.
_FOR_RETURNS = {"Naive": "ZeroModel", "RandomWalkWithDrift": "HistoricAverage"}

# Models that say nothing about their own errors.
WITHOUT_RANGE = frozenset({
    "ADIDA", "AutoMFLES", "ConstantModel", "CrostonClassic", "CrostonOptimized", "CrostonSBA", "IMAPA", "MFLES",
    "SeasonalWindowAverage", "TSB", "WindowAverage", "ZeroModel",
})

UNSUPPORTED_STATSFORECAST_MODELS = {
    "nanmodel": "NaNModel is a diagnostic placeholder, not a forecasting model.",
    "sklearnmodel": "SklearnModel requires a Python estimator object; use the mlforecast library instead.",
}

# The models with a method name of their own, such as sf_autoets. The list saves importing
# the library at startup.
_ALIASED_MODELS = (
    "ARIMA",
    "AutoARIMA",
    "AutoCES",
    "AutoETS",
    "AutoTBATS",
    "AutoTheta",
    "DynamicOptimizedTheta",
    "DynamicTheta",
    "Holt",
    "MFLES",
    "MSTL",
    "Naive",
    "OptimizedTheta",
    "RandomWalkWithDrift",
    "SeasonalNaive",
    "SimpleExponentialSmoothingOptimized",
    "TBATS",
    "Theta",
)

_FOR_SPARSE_DEMAND = "is made for demand that is often zero"
_FOR_VOLATILITY = "says how much prices move, not where they go. forecast_volatility_estimate has such models"
_BACK_TO_AVERAGE = "pulls every forecast back to an average of old prices"
# Models that had a method name too, and why they lost it.
_NOT_FOR_PRICES = {
    "ADIDA": _FOR_SPARSE_DEMAND,
    "ARCH": _FOR_VOLATILITY,
    "AutoMFLES": "needs a test_size, and made larger errors than sf_mfles",
    "AutoRegressive": f"{_BACK_TO_AVERAGE}. sf_arima with order=[1,1,0] does not",
    "ConstantModel": "always forecasts the same number",
    "CrostonClassic": _FOR_SPARSE_DEMAND,
    "CrostonOptimized": _FOR_SPARSE_DEMAND,
    "CrostonSBA": _FOR_SPARSE_DEMAND,
    "GARCH": _FOR_VOLATILITY,
    "HistoricAverage": _BACK_TO_AVERAGE,
    "HoltWinters": "continues the latest trend without end. holt_winters_add lets it fade out",
    "IMAPA": _FOR_SPARSE_DEMAND,
    "SeasonalExponentialSmoothing": _BACK_TO_AVERAGE,
    "SeasonalExponentialSmoothingOptimized": _BACK_TO_AVERAGE,
    "SeasonalWindowAverage": _BACK_TO_AVERAGE,
    "SimpleExponentialSmoothing": "needs a weight, which ses finds itself",
    "TSB": _FOR_SPARSE_DEMAND,
    "WindowAverage": _BACK_TO_AVERAGE,
    "ZeroModel": "always forecasts zero",
}


MODEL_DESCRIPTIONS = {
    "ADIDA": "Adds up sparse demand over longer periods, forecasts the sums, and splits them again.",
    "ARCH": "Lets the variance of returns depend on the last shocks. Forecasts zero for the returns themselves.",
    "ARIMA": "Autoregressive moving-average model of the changes, with a given order.",
    "AutoARIMA": "ARIMA that picks its order by an information criterion.",
    "AutoCES": "Complex exponential smoothing that picks its season type by an information criterion.",
    "AutoETS": "Exponential smoothing that picks its error, trend, and season types by an information criterion.",
    "AutoMFLES": "MFLES that picks its settings by cross-validation.",
    "AutoRegressive": "Weighted sum of the last values.",
    "AutoTBATS": "TBATS that picks its parts by an information criterion.",
    "AutoTheta": "Fits four Theta models and uses the one that followed the history best.",
    "ConformalSeasonalPool": "Repeats values from the same point of past seasons, weighted by age.",
    "ConstantModel": "Always forecasts the given number.",
    "CrostonClassic": "Croston's method for demand that is often zero.",
    "CrostonOptimized": "Croston's method with fitted smoothing weights.",
    "CrostonSBA": "Croston's method with the Syntetos-Boylan correction of its bias.",
    "DynamicOptimizedTheta": "Theta model with a fitted theta and a trend that every value updates.",
    "DynamicTheta": "Theta model with a trend that every value updates.",
    "GARCH": "Lets the variance of returns depend on past shocks and variances. Forecasts zero for the returns themselves.",
    "HistoricAverage": "Average of the whole history.",
    "Holt": "Exponential smoothing with a trend.",
    "HoltWinters": "Exponential smoothing with a trend and a season.",
    "IMAPA": "Averages forecasts of sparse demand that was added up over several period lengths.",
    "MFLES": "Adds trend, season, and smoothing step by step, each fitted to what the others left over.",
    "MSTL": "Splits off one or more seasons and forecasts the rest with AutoETS.",
    "Naive": "Repeats the last value.",
    "OptimizedTheta": "Theta model with a fitted theta.",
    "RandomWalkWithDrift": "Continues the average change of the history from the last value.",
    "SeasonalExponentialSmoothing": "Smooths the values of each point of the season separately, with a given weight.",
    "SeasonalExponentialSmoothingOptimized": "Smooths the values of each point of the season separately, with fitted weights.",
    "SeasonalNaive": "Repeats the last season.",
    "SeasonalWindowAverage": "Averages each point of the season over the last seasons.",
    "SimpleExponentialSmoothing": "Weighted average that favors recent values, with a given weight.",
    "SimpleExponentialSmoothingOptimized": "Weighted average that favors recent values, with a fitted weight.",
    "TBATS": "Exponential smoothing with seasons made of waves, for long seasons or several at once.",
    "TSB": "Teunter-Syntetos-Babai method for demand that is often zero and may end.",
    "Theta": "Average of a line through the history and simple exponential smoothing.",
    "WindowAverage": "Average of the last values.",
    "ZeroModel": "Always forecasts zero.",
}


def dropped_alias_note(method: Any) -> Optional[str]:
    """Why a model no longer has a method name of its own, and how to use it anyway."""
    wanted = str(method or "").strip().lower()
    for model, reason in _NOT_FOR_PRICES.items():
        if wanted == f"sf_{model.lower()}":
            return f"StatsForecast's {model} {reason}. To use it anyway, set library to statsforecast and method to {model}."
    return None


def _model_class(model_name: Any) -> Any:
    """Find a model of the installed library. Upper and lower case don't matter."""
    wanted = str(model_name).strip().lower()
    if wanted in UNSUPPORTED_STATSFORECAST_MODELS:
        raise ValueError(UNSUPPORTED_STATSFORECAST_MODELS[wanted])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API\..*", category=UserWarning)
        warnings.filterwarnings(
            "ignore", message=r"Deprecated call to `pkg_resources\.declare_namespace\(.*\)`\..*", category=DeprecationWarning,
        )
        from statsforecast import models
    found = {
        name.lower(): value for name, value in vars(models).items()
        if inspect.isclass(value) and value.__module__ == models.__name__ and not name.startswith("_")
    }
    if wanted not in found:
        names = sorted(value.__name__ for key, value in found.items() if key not in UNSUPPORTED_STATSFORECAST_MODELS)
        raise ValueError(f"Unknown StatsForecast model: {model_name}. Available: {', '.join(names)}")
    return found[wanted]


def statsforecast_model_parameters(model_name: str, *, model_cls: Any = None) -> List[Dict[str, Any]]:
    """Describe the settings of a model without importing the library at startup."""
    if model_cls is None:
        model_cls = _model_class(model_name)
    own_defaults = _DEFAULTS.get(model_cls.__name__, {})
    result = []
    for name, param in inspect.signature(model_cls).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        required = param.default is inspect.Parameter.empty
        row: Dict[str, Any] = {"name": name, "required": required and name != "season_length"}
        if not required:
            default = own_defaults.get(name, param.default)
            try:
                json.dumps(default, allow_nan=False)
            except (TypeError, ValueError):
                continue
            row["default"] = default
        annotation = param.annotation
        row["type"] = (
            getattr(annotation, "__name__", str(annotation))
            if annotation is not inspect.Parameter.empty
            else type(param.default).__name__ if not required and param.default is not None else "Any"
        )
        result.append(row)
    return result


def _coerce_param_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _coerce_param_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        coerced = [_coerce_param_value(v) for v in value]
        return tuple(coerced) if isinstance(value, tuple) else coerced
    coerced = coerce_cli_scalar(value)
    if isinstance(coerced, (dict, list, tuple)):
        return _coerce_param_value(coerced)
    return coerced


def _coerce_params(params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (params or {}).items():
        out[k] = _coerce_param_value(v)
    return out


def _season_lengths(given: Any) -> List[int]:
    return whole_numbers("season_length", given, [24, 120], minimum=1)


def _uses_its_season(fitted: Any) -> bool:
    """Many models can leave out the season that they were given, but keep its length as a setting."""
    models = getattr(fitted, "fitted_", None)
    found = {} if models is None else getattr(models[0, 0], "model_", None)
    found = found if isinstance(found, dict) else {}
    if "components" in found:  # ETS: error, trend, season
        return found["components"][2] != "N"
    if "arma" in found:  # ARIMA: p, q, P, Q, season, d, D
        return any(found["arma"][index] for index in (2, 3, 6))
    if "modeltype" in found:  # Theta
        return "decompose" in found
    return found.get("seasontype") != "N"  # CES


def _settings_used(fitted: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The given settings, and the season that the model really has, or 0 for none."""
    season = getattr(fitted.models[0], "season_length", 0) if _uses_its_season(fitted) else 0
    if isinstance(season, (list, tuple)) and len(season) == 1:
        season = season[0]
    return {"seasonality": 0 if season == 1 else season, **{k: v for k, v in params.items() if k != "seasonality"}}


class StatsForecastMethod(ForecastMethod):
    """Base class for StatsForecast methods."""
    
    @property
    def category(self) -> str:
        return "statsforecast"
        
    @property
    def required_packages(self) -> List[str]:
        return ["statsforecast"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": True}

    def _get_model(self, seasonality: int, params: Dict[str, Any]):
        raise NotImplementedError

    def _season(self, values: Any, seasonality: int, params: Dict[str, Any]) -> int:
        """The season of a model if its parameters give none, or 1."""
        return season_in_use(params, values, seasonality)

    # ------------------------------------------------------------------
    # Train / predict lifecycle
    # ------------------------------------------------------------------

    @property
    def supports_training(self) -> bool:
        return True

    @property
    def supports_live_model_update(self) -> bool:
        return False

    @property
    def training_category(self):
        return "moderate"

    def train(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        **kwargs,
    ) -> TrainResult:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"pkg_resources.*",
                    category=UserWarning,
                )
                warnings.filterwarnings(
                    "ignore",
                    message=r"Deprecated call to.*pkg_resources.*",
                    category=DeprecationWarning,
                )
                from statsforecast import StatsForecast
        except ImportError as ex:
            raise RuntimeError(f"Failed to import statsforecast: {ex}") from ex
        from ..common import _create_training_dataframes

        Y_df, _, _ = _create_training_dataframes(series.values, horizon)
        clean_params = _coerce_params(params)
        model = self._get_model(self._season(series.values, seasonality, clean_params), clean_params)
        if kwargs.get("quantity") == "return" and (meant := _FOR_RETURNS.get(type(model).__name__)):
            model = _model_class(meant)()
        if type(model).__name__ in _ALWAYS_SEASONAL:
            seasons = getattr(model, "window_size", 1)
            if len(series) < seasons * model.season_length:
                raise ValueError(
                    f"{type(model).__name__} needs {seasons * model.season_length:,} bars, because it repeats a pattern of "
                    f"{model.season_length:,}; {len(series):,} are available. Use more history or a shorter season_length."
                )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf = StatsForecast(models=[model], freq=1)
            sf.fit(Y_df)

        artifact_bytes = self.serialize_artifact(sf)
        return TrainResult(
            artifact_bytes=artifact_bytes,
            params_used=_settings_used(sf, clean_params),
        )

    def predict_with_model(
        self,
        model,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        **kwargs,
    ) -> ForecastResult:
        from ..common import _forecast_prediction_column, edge_pad_to_length
        from ..forecast_validation import forecast_interval_paths

        level = None
        if (alpha := kwargs.get("ci_alpha")) is not None:
            coverage = (1.0 - alpha) * 100.0
            level = [int(coverage) if coverage.is_integer() else coverage]

        sf = model  # deserialized StatsForecast object
        ci_values, metadata = None, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                Yf = sf.predict(h=int(horizon), level=level)
            except Exception:
                if level is None:
                    raise
                # Some models have no range, and others only for a horizon of exactly one season.
                level, Yf = None, sf.predict(h=int(horizon))
                metadata = {"ci_unavailable_reason": f"{type(sf.models[0]).__name__} of StatsForecast has no range here."}

        # unique_id may be in the index or a column depending on statsforecast version
        if 'unique_id' not in Yf.columns and Yf.index.name == 'unique_id':
            Yf = Yf.reset_index()
        if 'unique_id' in Yf.columns:
            Yf = Yf[Yf['unique_id'] == 'ts']
        point_column = _forecast_prediction_column(Yf, f"StatsForecast {self.name}")
        f_vals = edge_pad_to_length(Yf[point_column].to_numpy(), horizon)

        if level:
            columns = [f"{point_column}-{side}-{level[0]}" for side in ("lo", "hi")]
            if set(columns) <= set(Yf):
                ci_values = forecast_interval_paths(Yf[columns].to_numpy().T, f_vals)
            if ci_values is None:
                metadata = {"ci_unavailable_reason": f"{point_column} did not return a usable range for this series."}

        return ForecastResult(
            forecast=f_vals, ci_values=ci_values,
            params_used=_settings_used(sf, _coerce_params(params)),
            metadata=metadata,
        )

@ForecastRegistry.register("statsforecast")
class GenericStatsForecastMethod(StatsForecastMethod):
    """Generic wrapper for any StatsForecast model."""

    CAPABILITY_EXECUTION_LIBRARY = "statsforecast"
    CAPABILITY_SELECTOR_KEY = "model_name"
    CAPABILITY_SELECTOR_MODE = "class_name"

    @property
    def PARAMS(self) -> List[Dict[str, Any]]:
        try:
            return self.settings_for({})
        except ImportError:
            return self._selector()

    def _selector(self) -> List[Dict[str, Any]]:
        # A name such as sf_theta stands for one model already.
        fixed = getattr(self, "CAPABILITY_SELECTOR_VALUE", None)
        return [] if fixed else [{"name": "model_name", "type": "str", "description": "StatsForecast model class name."}]

    def settings_for(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        return self._selector() + statsforecast_model_parameters(self._model_name(params))

    @property
    def name(self) -> str:
        return "statsforecast"

    def _model_name(self, params: Dict[str, Any]) -> str:
        return str(params.get("model_name") or "AutoARIMA")

    def training_fingerprint(
        self, horizon: int, seasonality: int, params: Dict[str, Any], **settings: Any,
    ) -> Dict[str, Any]:
        if not getattr(self, "CAPABILITY_SELECTOR_VALUE", None):
            # Theta, theta and no name at all for the default are no different models.
            params = {**params, "model_name": _model_class(self._model_name(params)).__name__}
        return super().training_fingerprint(horizon, seasonality, params, **settings)

    def asked_season(self, params: Dict[str, Any], seasonality: int) -> Optional[int]:
        if params.get("season_length") is not None:
            return max(_season_lengths(params["season_length"]))
        model = self._model_name(params).strip().lower()
        # The third letter of an ETS such as ANA is its season.
        named = model == "autoets" and str(params.get("model"))[2:3] in ("A", "M")
        if named or model in map(str.lower, _ALWAYS_SEASONAL):
            return seasonality
        return super().asked_season(params, seasonality)

    def _season(self, values: Any, seasonality: int, params: Dict[str, Any]) -> int:
        if (asked := self.asked_season(params, seasonality)) is not None:
            return asked
        model = _model_class(self._model_name(params)).__name__
        longest = LONGEST_FITTED_SEASON if model in _FITS_EVERY_SEASON_BAR else None
        return season_in_use(params, values, seasonality, longest=longest)

    def _get_model(self, seasonality: int, params: Dict[str, Any]):
        model_cls = _model_class(self._model_name(params))
        model = model_cls.__name__
        accepted = inspect.signature(model_cls).parameters
        settings = {**_DEFAULTS.get(model, {}), **{name: value for name, value in params.items() if name in accepted}}
        for name in ("order", "seasonal_order"):
            if settings.get(name) is not None:
                settings[name] = tuple(whole_numbers(name, settings[name], [1, 1, 1], exactly=True))
        if isinstance(settings.get("lags"), str):
            settings["lags"] = whole_numbers("lags", settings["lags"], [1, 2, 24], minimum=1)
        if settings.get("season_length") is not None:
            lengths = _season_lengths(settings["season_length"])
            if len(lengths) > 1 and accepted["season_length"].annotation is int:
                raise ValueError(f"{model} knows one season only, so season_length must be one whole number, such as 24.")
            settings["season_length"] = lengths if len(lengths) > 1 else lengths[0]
        elif "season_length" in accepted:
            settings["season_length"] = max(1, int(seasonality))
        if settings.get("season_length") == 1:
            settings.pop("seasonal_order", None)  # Without a season, it would describe the bar before.
        if model in _WITHOUT_SEASON and settings["season_length"] == 1:
            model_cls = _model_class(_WITHOUT_SEASON[model])
            accepted = inspect.signature(model_cls).parameters
            settings = {name: value for name, value in settings.items() if name in accepted}
        try:
            return model_cls(**settings)
        except TypeError as ex:
            raise ValueError(f"Invalid parameters for StatsForecast model {model}: {ex}") from ex


def _register_alias(alias: str, model: str) -> None:
    class _StatsForecastAlias(GenericStatsForecastMethod):
        CAPABILITY_SELECTOR_VALUE = model
        CAPABILITY_ALIASES = (alias,)

        @property
        def name(self) -> str:
            return alias

        def _model_name(self, params: Dict[str, Any]) -> str:
            return model

        @property
        def supports_features(self) -> Dict[str, bool]:
            return {**super().supports_features, "ci": model not in WITHOUT_RANGE}

    _StatsForecastAlias.__name__ = _StatsForecastAlias.__qualname__ = f"SF_{model}"
    _StatsForecastAlias.__doc__ = f"{MODEL_DESCRIPTIONS[model].rstrip('.')} ({model} of StatsForecast)."
    ForecastRegistry.register(alias)(_StatsForecastAlias)


for _model in _ALIASED_MODELS:
    _register_alias(f"sf_{_model.lower()}", _model)
# People often look for this shorter name.
_register_alias("sf_ets", "AutoETS")
