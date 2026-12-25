from __future__ import annotations

import importlib
import inspect
import sys
import warnings
from typing import Any, Dict, List, Optional

import pandas as pd

from ...utils.coercion import exact_integer, whole_numbers
from ..forecast_registry import ForecastRegistry
from ..interface import (
    ForecastMethod,
    ForecastResult,
    TrainResult,
)
from ..series_traits import season_in_use, wanders

_LAGS = {"name": "lags", "type": "list", "description": "Past bars to learn from (default: the last 10, and the last season if the history shows one)."}
_DIFFERENCES = {
    "name": "differences", "type": "int",
    "description": "Learn from changes (1) or from the values themselves (0) (default: 1 for prices, 0 for returns, and "
                   "for other targets 1 if their values stay away from the average over the horizon).",
}
_DEFAULT_MODEL = "sklearn.linear_model.Ridge"

_GENERIC_MLFORECAST_ALLOWED_MODELS = {
    "catboost.CatBoostRegressor",
    "lightgbm.LGBMRegressor",
    "sklearn.ensemble.AdaBoostRegressor",
    "sklearn.ensemble.ExtraTreesRegressor",
    "sklearn.ensemble.GradientBoostingRegressor",
    "sklearn.ensemble.HistGradientBoostingRegressor",
    "sklearn.ensemble.RandomForestRegressor",
    "sklearn.linear_model.ElasticNet",
    "sklearn.linear_model.Lasso",
    "sklearn.linear_model.LinearRegression",
    "sklearn.linear_model.Ridge",
    "sklearn.neighbors.KNeighborsRegressor",
    "sklearn.neural_network.MLPRegressor",
    "sklearn.svm.LinearSVR",
    "sklearn.svm.SVR",
    "sklearn.tree.DecisionTreeRegressor",
    "sklearn.tree.ExtraTreeRegressor",
    "xgboost.XGBRegressor",
}


def _import_model_module(module_path: str):
    try:
        return importlib.import_module(module_path)
    except ImportError:
        module = sys.modules.get(module_path)
        if module is None or getattr(module, "__spec__", None) is not None:
            raise
        return module


def _model_path(model: Any) -> str:
    """The class path of an approved model, given by its path or by the name of its class alone."""
    wanted = str(model or _DEFAULT_MODEL).strip()
    for path in _GENERIC_MLFORECAST_ALLOWED_MODELS:
        if wanted.lower() in (path.lower(), path.rpartition(".")[2].lower()):
            return path
    raise ValueError(
        f"Model '{wanted}' is not allowed for mlforecast. "
        f"Allowed models: {', '.join(sorted(_GENERIC_MLFORECAST_ALLOWED_MODELS))}."
    )


def _model_class(model: Any) -> type:
    """Import an approved model."""
    model_path = _model_path(model)
    module_path, class_name = model_path.rsplit('.', 1)
    try:
        model_cls = getattr(_import_model_module(module_path), class_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Could not import ML model '{model_path}': {exc}") from exc
    if not inspect.isclass(model_cls):
        raise ValueError(f"Could not import ML model '{model_path}': it is not a class.")
    return model_cls


def _quiet(model_cls: type) -> Dict[str, Any]:
    """LightGBM prints several lines for every fit without this setting, which its signature does not name."""
    return {"verbosity": -1} if model_cls.__module__.startswith("lightgbm") else {}


def _model_settings(model_cls: type) -> List[str]:
    named = [
        name for name, param in inspect.signature(model_cls).parameters.items() if param.kind is not param.VAR_KEYWORD
    ]
    # XGBoost names most of its settings in get_params only, CatBoost only in its signature.
    return sorted({*named, *model_cls().get_params(), *_quiet(model_cls)})


def _mlforecast_train_frame(Y_df: pd.DataFrame, X_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Merge historical exogenous features into the train frame for MLForecast 1.x.

    MLForecast 1.x no longer accepts ``X_df=`` on ``fit``; historical covariates
    must be columns on the training DataFrame. Empty ``static_features`` marks
    non-id/time/target columns as dynamic (required again on ``predict`` via
    ``X_df``).
    """
    if X_df is None:
        return Y_df
    join_cols = [c for c in ("unique_id", "ds") if c in Y_df.columns and c in X_df.columns]
    if not join_cols:
        return Y_df
    return Y_df.merge(X_df, on=join_cols, how="left")


def _mlforecast_fit(mlf: Any, Y_df: pd.DataFrame, X_df: Optional[pd.DataFrame]) -> Any:
    """Fit MLForecast with optional historical exogenous features."""
    train_df = _mlforecast_train_frame(Y_df, X_df)
    if X_df is not None:
        # Dynamic covariates: do not treat feature columns as static.
        return mlf.fit(train_df, static_features=[])
    return mlf.fit(train_df)


def _lags(params: Dict[str, Any], season: int) -> List[int]:
    lags = params.get("lags")
    if lags:
        numbers = whole_numbers("lags", lags, [1, 2, 24], minimum=1)
        # One number stands for so many of the last bars.
        return numbers if len(numbers) > 1 or isinstance(lags, (list, tuple)) else list(range(1, numbers[0] + 1))
    return [*range(1, 11), *([season] if season > 10 else [])]


def _differences(params: Dict[str, Any], series: pd.Series, horizon: int, quantity: Any) -> int:
    """How often to take differences before a model sees the values.

    Trees only repeat averages of values that they have seen, so on prices they pull every
    forecast back to old levels. On past prices of 15 markets, LightGBM made 27% larger
    errors than the last price, and 2% larger ones when it learned from changes. Volume and
    the size of bars, however, come back to their average within some bars. There, changes made
    11% and 42% larger errors 12 bars ahead, while values made 50% larger ones for an ATR.
    """
    given = params.get("differences")
    if given is None:
        known = {"price": 1, "return": 0}
        return known[quantity] if quantity in known else int(wanders(series.to_numpy(dtype=float), horizon))
    count = exact_integer(given)
    if count not in (0, 1):
        raise ValueError("differences must be 0 or 1.")
    return count


def _settings_used(model: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The given settings, with the lags and the differences that the model really has."""
    internal_keys = {'symbol', 'timeframe', 'as_of', 'exog_used', 'exog_future'}
    used = {name: value for name, value in params.items() if name not in internal_keys}
    if (series := getattr(model, "ts", None)) is not None:
        taken = [type(transform).__name__ == "Differences" for transform in series.target_transforms or ()]
        used |= {"lags": list(series.lags), "differences": int(any(taken))}
    return used


class MLForecastMethod(ForecastMethod):
    """Base class for MLForecast methods."""
    
    @property
    def category(self) -> str:
        return "machine_learning"
        
    @property
    def required_packages(self) -> List[str]:
        return ["mlforecast"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": False}

    @property
    def supports_historical_exog(self) -> bool:
        return True

    @property
    def supports_future_exog(self) -> bool:
        return True

    def _get_model(self, params: Dict[str, Any]):
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Train / predict lifecycle
    # ------------------------------------------------------------------

    @property
    def supports_training(self) -> bool:
        return True

    @property
    def supports_live_model_update(self) -> bool:
        return True

    @property
    def training_category(self):
        return "fast"

    def train(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        *,
        exog=None,
        **kwargs,
    ) -> TrainResult:
        try:
            from mlforecast import MLForecast
            from mlforecast.target_transforms import Differences, LocalStandardScaler
        except ImportError as ex:
            raise RuntimeError(f"Failed to import mlforecast: {ex}")
        from ..common import _create_training_dataframes

        p = dict(params or {})
        exog_used = exog if exog is not None else p.get("exog_used")

        # Future covariates are prediction inputs, not training inputs. Stored
        # artifacts and async jobs must be trainable from historical inputs alone.
        Y_df, X_df, _ = _create_training_dataframes(
            series.values, horizon, exog_used
        )

        model = self._get_model(p)
        lags = _lags(p, season_in_use(p, series.values, seasonality))
        differences = _differences(p, series, horizon, kwargs.get("quantity"))
        # Settings such as the epsilon of SVR have the unit of the values. On changes of EURUSD, which are around
        # 0.0001, SVR learned nothing and made three times the errors of the last price.
        transforms = [*([Differences([1])] if differences else []), LocalStandardScaler()]
        mlf = MLForecast(models=[model], freq=1, lags=lags, target_transforms=transforms)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _mlforecast_fit(mlf, Y_df, X_df)

        artifact_bytes = self.serialize_artifact(mlf)
        metadata: Dict[str, Any] = {}
        if X_df is not None:
            adapter_columns = [
                str(column)
                for column in X_df.columns
                if column not in {"unique_id", "ds"}
            ]
            metadata["diagnostics"] = {
                "feature_consumption": {
                    "status": "historical_consumed",
                    "historical_consumed": True,
                    "future_consumed": False,
                    "historical_rows": int(len(X_df)),
                    "future_rows": 0,
                    "n_features": int(len(adapter_columns)),
                    "adapter_columns": adapter_columns,
                }
            }
        return TrainResult(
            artifact_bytes=artifact_bytes,
            params_used={"lags": lags, "differences": differences},
            metadata=metadata,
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
        from ..common import _extract_forecast_values, _resolve_trained_forecast_frames

        p = dict(params or {})
        historical_exog = kwargs.get("exog_used")
        if historical_exog is None:
            historical_exog = p.get("exog_used")
        future_exog = kwargs.get("exog_future")
        if future_exog is None:
            future_exog = exog_future if exog_future is not None else p.get("exog_future")
        if (historical_exog is None) != (future_exog is None):
            raise ValueError(
                "Exogenous feature mismatch: historical exog "
                f"{'absent' if historical_exog is None else 'present'} but future exog "
                f"{'absent' if future_exog is None else 'present'}"
            )
        Y_df, X_df, Xf_df = _resolve_trained_forecast_frames(
            series,
            horizon,
            p,
            exog_future=exog_future,
            **kwargs,
        )

        mlf = model  # deserialized MLForecast object
        predict_kwargs = {
            "h": int(horizon),
            "new_df": _mlforecast_train_frame(Y_df, X_df),
        }
        if Xf_df is not None:
            Yf = mlf.predict(X_df=Xf_df, **predict_kwargs)
        else:
            Yf = mlf.predict(**predict_kwargs)

        if "unique_id" in Yf.columns:
            Yf = Yf[Yf["unique_id"] == "ts"]
        f_vals = _extract_forecast_values(Yf, horizon, self.name)

        metadata: Optional[Dict[str, Any]] = None
        if X_df is not None and Xf_df is not None:
            historical_columns = [
                str(column)
                for column in X_df.columns
                if column not in {"unique_id", "ds"}
            ]
            future_columns = [
                str(column)
                for column in Xf_df.columns
                if column not in {"unique_id", "ds"}
            ]
            if historical_columns != future_columns:
                raise ValueError(
                    "Exogenous feature mismatch: historical and future adapter "
                    "columns differ"
                )
            metadata = {
                "diagnostics": {
                    "feature_consumption": {
                        "status": "consumed",
                        "historical_consumed": True,
                        "future_consumed": True,
                        "historical_rows": int(len(X_df)),
                        "future_rows": int(len(Xf_df)),
                        "n_features": int(len(historical_columns)),
                        "adapter_columns": historical_columns,
                    }
                }
            }
        return ForecastResult(
            forecast=f_vals,
            ci_values=None,
            params_used=_settings_used(mlf, p),
            metadata=metadata,
        )

@ForecastRegistry.register("mlf_rf")
class MLFRandomForest(MLForecastMethod):
    CAPABILITY_EXECUTION_LIBRARY = "native"
    CAPABILITY_CONCEPT = "rf"
    CAPABILITY_DISPLAY_NAME = "RandomForestRegressor"
    CAPABILITY_ALIASES = ("randomforest", "random_forest")

    PARAMS: List[Dict[str, Any]] = [
        {"name": "n_estimators", "type": "int", "description": "Number of trees (default: 100)."},
        {"name": "max_depth", "type": "int|null", "description": "Maximum depth (default: None)."},
        {
            "name": "min_samples_leaf", "type": "int|float",
            "description": "Smallest leaf, in bars or as a share of the history (default: 0.05). Small leaves learn noise.",
        },
        _LAGS,
        _DIFFERENCES,
    ]

    @property
    def name(self) -> str:
        return "mlf_rf"
        
    @property
    def required_packages(self) -> List[str]:
        return ["mlforecast", "scikit-learn"]

    def _get_model(self, params: Dict[str, Any]):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=int(params.get('n_estimators', 100)),
            max_depth=params.get('max_depth'),
            min_samples_leaf=params.get('min_samples_leaf', 0.05),
            max_features=1 / 3,
            random_state=42,
        )

@ForecastRegistry.register("mlf_lightgbm")
class MLFLightGBM(MLForecastMethod):
    CAPABILITY_EXECUTION_LIBRARY = "native"
    CAPABILITY_CONCEPT = "lightgbm"
    CAPABILITY_DISPLAY_NAME = "LGBMRegressor"
    CAPABILITY_ALIASES = ("lgbm", "light_gbm")

    PARAMS: List[Dict[str, Any]] = [
        {"name": "n_estimators", "type": "int", "description": "Number of trees (default: 100)."},
        {"name": "learning_rate", "type": "float", "description": "Learning rate (default: 0.02)."},
        {"name": "num_leaves", "type": "int", "description": "Number of leaves (default: 7). Many leaves learn noise."},
        {"name": "max_depth", "type": "int", "description": "Maximum depth (default: -1, no limit)."},
        {"name": "min_child_samples", "type": "int", "description": "Smallest leaf in bars (default: 50)."},
        _LAGS,
        _DIFFERENCES,
    ]

    @property
    def name(self) -> str:
        return "mlf_lightgbm"
        
    @property
    def required_packages(self) -> List[str]:
        return ["mlforecast", "lightgbm"]

    def _get_model(self, params: Dict[str, Any]):
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            n_estimators=int(params.get('n_estimators', 100)),
            learning_rate=float(params.get('learning_rate', 0.02)),
            num_leaves=int(params.get('num_leaves', 7)),
            max_depth=int(params.get('max_depth', -1)),
            min_child_samples=int(params.get('min_child_samples', 50)),
            random_state=42,
            verbosity=int(params.get('verbosity', -1)),
        )

@ForecastRegistry.register("mlforecast")
class GenericMLForecastMethod(MLForecastMethod):
    """Generic wrapper for any MLForecast compatible model."""

    CAPABILITY_EXECUTION_LIBRARY = "mlforecast"
    CAPABILITY_SELECTOR_KEY = "model"
    CAPABILITY_SELECTOR_MODE = "dotted_class"

    PARAMS: List[Dict[str, Any]] = [
        {
            "name": "model", "type": "str",
            "description": f"Approved model, by its class or the full path of it (default: {_DEFAULT_MODEL}).",
        },
        _LAGS,
        _DIFFERENCES,
    ]
    
    @property
    def name(self) -> str:
        return "mlforecast"
        
    def training_fingerprint(
        self, horizon: int, seasonality: int, params: Dict[str, Any], **settings: Any,
    ) -> Dict[str, Any]:
        # A class and its path, or no name at all for the default, are no different models.
        params = {**params, "model": _model_path(params.get("model"))}
        return super().training_fingerprint(horizon, seasonality, params, **settings)

    def settings_for(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [*self.PARAMS, *({"name": name} for name in _model_settings(_model_class(params.get("model"))))]

    def _get_model(self, params: Dict[str, Any]):
        model_cls = _model_class(params.get("model"))
        names = _model_settings(model_cls)
        return model_cls(**{**_quiet(model_cls), **{name: value for name, value in params.items() if name in names}})
