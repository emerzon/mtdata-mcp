from __future__ import annotations

import inspect
import json
import logging
import warnings
from typing import Any, Dict, List, Optional

import pandas as pd

from ...utils.coercion import coerce_cli_scalar
from ..forecast_registry import ForecastRegistry
from ..interface import (
    CancelToken,
    ForecastMethod,
    ForecastResult,
    ProgressReporter,
    TrainResult,
)
from ..series_traits import season_in_use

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

# Models that estimate one value for every bar of the season. For a day in bars of a few
# minutes, that takes long and mostly learns noise, so they need to be asked for it.
_LONGEST_AUTOMATIC_SEASON = dict.fromkeys(("AutoARIMA", "AutoETS", "HoltWinters", "MSTL"), 24)

# Models that repeat a season, even if the history shows none.
_ALWAYS_SEASONAL = frozenset({
    "SeasonalExponentialSmoothing", "SeasonalExponentialSmoothingOptimized", "SeasonalNaive", "SeasonalWindowAverage",
})

# What is left of a model without its season.
_WITHOUT_SEASON = {"HoltWinters": "Holt", "MSTL": "AutoETS"}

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


def _settings_used(fitted: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The given settings, and the season that the model really has, or 0 for none."""
    internal_keys = {'symbol', 'timeframe', 'as_of', 'exog_used', 'exog_future', 'seasonality', 'quantity'}
    season = getattr(fitted.models[0], "season_length", 0)
    if isinstance(season, (list, tuple)) and len(season) == 1:
        season = season[0]
    return {"seasonality": 0 if season == 1 else season, **{k: v for k, v in params.items() if k not in internal_keys}}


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

    @property
    def train_supports_cancel(self) -> bool:
        return True

    @property
    def train_supports_progress(self) -> bool:
        return True

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> ForecastResult:
        ci_alpha = kwargs.get("ci_alpha", (params or {}).get("ci_alpha"))
        if ci_alpha is not None:
            alpha_val = float(ci_alpha)
            if not 0.0 < alpha_val < 1.0:
                raise ValueError("ci_alpha must be between 0 and 1")
        return super().forecast(
            series,
            horizon,
            seasonality,
            params,
            exog_future=exog_future,
            **kwargs,
        )

    def train(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        *,
        progress_callback=None,
        cancel_token: Optional[CancelToken] = None,
        exog=None,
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

        p = dict(params or {})
        exog_used = exog if exog is not None else p.get("exog_used")
        exog_future_arr = p.get("exog_future")
        reporter = ProgressReporter(progress_callback, total_steps=3)
        reporter.stage(0, "Preparing training data", force=True)
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        Y_df, X_df, _ = _create_training_dataframes(series.values, horizon, exog_used, exog_future_arr)
        clean_params = _coerce_params(p)
        model = self._get_model(self._season(series.values, seasonality, clean_params), clean_params)
        reporter.stage(1, "Fitting statsforecast model", force=True)
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf = StatsForecast(models=[model], freq=1)
            if X_df is not None:
                sf.fit(Y_df, X_df=X_df)
            else:
                sf.fit(Y_df)

        artifact_bytes = self.serialize_artifact(sf)
        reporter.stage(3, "Training complete", force=True)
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
        *,
        exog_future=None,
        **kwargs,
    ) -> ForecastResult:
        from ..common import (
            _forecast_prediction_column,
            _resolve_trained_forecast_frames,
            edge_pad_to_length,
        )
        from ..forecast_validation import forecast_interval_paths

        p = dict(params or {})
        _, _, Xf_df = _resolve_trained_forecast_frames(
            series,
            horizon,
            p,
            exog_future=exog_future,
            **kwargs,
        )

        ci_alpha = kwargs.get('ci_alpha', p.get('ci_alpha'))
        level = None
        alpha_val = None
        if ci_alpha is not None:
            alpha_val = float(ci_alpha)
            if not 0.0 < alpha_val < 1.0:
                raise ValueError("ci_alpha must be between 0 and 1")
            coverage = (1.0 - alpha_val) * 100.0
            level = [int(coverage) if coverage.is_integer() else coverage]

        sf = model  # deserialized StatsForecast object
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if Xf_df is not None:
                Yf = sf.predict(h=int(horizon), X_df=Xf_df, level=level)
            else:
                Yf = sf.predict(h=int(horizon), level=level)

        # unique_id may be in the index or a column depending on statsforecast version
        if 'unique_id' not in Yf.columns and Yf.index.name == 'unique_id':
            Yf = Yf.reset_index()
        if 'unique_id' in Yf.columns:
            Yf = Yf[Yf['unique_id'] == 'ts']
        point_column = _forecast_prediction_column(Yf, f"StatsForecast {self.name}")
        f_vals = edge_pad_to_length(Yf[point_column].to_numpy(), horizon)

        ci_values = None
        metadata: Dict[str, Any] = {}
        if level:
            from ..common import build_ci_diagnostics as _build_ci_diagnostics
            lev_val = level[0]
            lo_col = f"{point_column}-lo-{lev_val}"
            hi_col = f"{point_column}-hi-{lev_val}"
            if lo_col in Yf and hi_col in Yf:
                bounds = forecast_interval_paths((Yf[lo_col].to_numpy(), Yf[hi_col].to_numpy()), f_vals)
                if bounds is not None:
                    ci_values = (bounds[0], bounds[1])
            if ci_values is not None:
                metadata = _build_ci_diagnostics(
                    provider=self.name, requested=True, available=True,
                    status="available", alpha=float(alpha_val), level=lev_val,
                )
            else:
                interval_columns = [str(col) for col in Yf.columns]
                warning_text = (
                    f"StatsForecast {self.name} did not return valid matching interval "
                    f"columns for level {lev_val}; returning point forecast only."
                )
                logger.warning("%s Columns=%s", warning_text, interval_columns)
                metadata = _build_ci_diagnostics(
                    provider=self.name,
                    requested=True,
                    available=False,
                    status="unavailable",
                    alpha=float(alpha_val),
                    level=lev_val,
                    warning=warning_text,
                    interval_columns=interval_columns,
                )

        return ForecastResult(
            forecast=f_vals, ci_values=ci_values,
            params_used=_settings_used(sf, _coerce_params(p)),
            metadata=metadata or None,
        )

@ForecastRegistry.register("statsforecast")
class GenericStatsForecastMethod(StatsForecastMethod):
    """Generic wrapper for any StatsForecast model."""

    CAPABILITY_EXECUTION_LIBRARY = "statsforecast"
    CAPABILITY_SELECTOR_KEY = "model_name"
    CAPABILITY_SELECTOR_MODE = "class_name"

    @property
    def PARAMS(self) -> List[Dict[str, Any]]:
        selector = [{"name": "model_name", "type": "str", "description": "StatsForecast model class name."}]
        try:
            return selector + statsforecast_model_parameters(self._model_name({}))
        except ImportError:
            return selector

    @property
    def name(self) -> str:
        return "statsforecast"

    def _model_name(self, params: Dict[str, Any]) -> str:
        return str(params.get("model_name") or "AutoARIMA")

    def _season(self, values: Any, seasonality: int, params: Dict[str, Any]) -> int:
        model = _model_class(self._model_name(params)).__name__
        if model in _ALWAYS_SEASONAL:
            return max(1, int(seasonality))
        season = super()._season(values, seasonality, params)
        return season if season <= _LONGEST_AUTOMATIC_SEASON.get(model, season) else 1

    def _get_model(self, seasonality: int, params: Dict[str, Any]):
        model_cls = _model_class(self._model_name(params))
        model = model_cls.__name__
        accepted = inspect.signature(model_cls).parameters
        settings = {**_DEFAULTS.get(model, {}), **{name: value for name, value in params.items() if name in accepted}}
        if "season_length" in accepted:
            settings.setdefault("season_length", max(1, int(seasonality)))
        if model in _WITHOUT_SEASON and settings["season_length"] in (1, [1]):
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

    _StatsForecastAlias.__name__ = _StatsForecastAlias.__qualname__ = f"SF_{model}"
    _StatsForecastAlias.__doc__ = (
        f"StatsForecast {model} (alias; equivalent to method='statsforecast' "
        f"with params.model_name='{model}')."
    )
    ForecastRegistry.register(alias)(_StatsForecastAlias)


for _model in _ALIASED_MODELS:
    _register_alias(f"sf_{_model.lower()}", _model)
# People often look for this shorter name.
_register_alias("sf_ets", "AutoETS")
