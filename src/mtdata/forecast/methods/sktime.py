from __future__ import annotations

import importlib
import inspect
import logging
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...utils.coercion import finite_real, whole_numbers
from ..forecast_registry import ForecastRegistry
from ..interface import (
    ForecastMethod,
    ForecastResult,
    TrainResult,
)
from ..series_traits import LONGEST_FITTED_SEASON, season_in_use

try:
    import importlib.util as _importlib_util
    _HAS_SKTIME = _importlib_util.find_spec('sktime') is not None
except Exception:
    _HAS_SKTIME = False

_SKTIME_IMPORT_ERROR = "sktime is not installed; install it to enable sktime-based forecast methods."
_SKTIME_ESTIMATOR_NAMESPACE = "sktime.forecasting."
logger = logging.getLogger(__name__)

_DEFAULTS: Dict[str, Dict[str, Any]] = {
    # Without auto, it does not choose anything. Errors that grow with the value led to volumes of minus 100 million
    # in 15 of 1,059 histories of H1 and H4, and additive ones alone made 2 to 6% smaller errors in half the time.
    "AutoETS": {"auto": True, "additive_only": True},
    # With a season, it repeats old prices from the same time of day.
    "NaiveForecaster": {"sp": 1},
}

# Estimators that fit one value for every bar of the season.
_FITS_EVERY_SEASON_BAR = frozenset({
    "AutoARIMA", "AutoETS", "ExponentialSmoothing", "StatsForecastAutoARIMA", "StatsForecastAutoETS",
})


def _validated_estimator_path(value: Any) -> str:
    """Return a normalized sktime forecaster path or reject unsafe imports."""
    estimator_path = str(value or "").strip()
    if not estimator_path:
        return "sktime.forecasting.theta.ThetaForecaster"
    if not estimator_path.startswith(_SKTIME_ESTIMATOR_NAMESPACE):
        raise ValueError(
            f"Estimator '{estimator_path}' is not allowed for the sktime method. "
            "Estimator paths must be inside sktime.forecasting."
        )
    return estimator_path


def _requires_fh_in_fit(estimator: Any) -> bool:
    """Read sktime's standard fit-horizon capability tag defensively."""
    for getter_name in ("get_tag", "get_class_tag"):
        getter = getattr(estimator, getter_name, None)
        if not callable(getter):
            continue
        try:
            return bool(getter("requires-fh-in-fit", False))
        except TypeError:
            try:
                return bool(getter("requires-fh-in-fit"))
            except Exception:
                continue
        except Exception:
            continue
    return False


def _sktime_bounds(
    intervals: pd.DataFrame, prediction: Any, points: np.ndarray, coverage: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair exactly one target and coverage on the same index as the point forecast."""
    from ..forecast_validation import forecast_interval_paths

    if not intervals.index.is_unique or not intervals.index.is_monotonic_increasing:
        raise ValueError("interval timestamps must be distinct and increasing")
    if isinstance(prediction, pd.Series) and not intervals.index.equals(prediction.index):
        raise ValueError("interval timestamps do not match the point forecast")
    target = prediction.name if isinstance(prediction, pd.Series) else None
    columns = []
    for column in intervals.columns:
        if not isinstance(column, tuple) or len(column) != 3 or column[2] not in ("lower", "upper"):
            continue
        if target is not None and column[0] != target:
            continue
        level = finite_real(column[1])
        if level is not None and 0 < level < 1 and np.isclose(level, coverage, atol=1e-3):
            columns.append(column)
    if len(columns) != 2 or columns[0][:2] != columns[1][:2] or columns[0][2] == columns[1][2]:
        raise ValueError("matching interval columns were not returned")
    pair = {column[2]: intervals[column].to_numpy() for column in columns}
    paths = forecast_interval_paths((pair["lower"], pair["upper"]), points)
    if paths is None:
        raise ValueError("invalid intervals for the point forecast")
    return paths[0], paths[1]


def _estimator_params(params: Dict[str, Any]) -> Dict[str, Any]:
    given = params.get("estimator_params") or {}
    if not isinstance(given, dict):
        raise ValueError("estimator_params must be an object of settings.")
    return given


def _suited_to(y: pd.Series, estimator: Any, params: Dict[str, Any], quantity: Any) -> Any:
    """The estimator, or what can learn from this history in its place."""
    if np.ptp(y) == 0:
        from sktime.forecasting.naive import NaiveForecaster

        return NaiveForecaster()  # AutoETS finds no model for a history without any move.
    if quantity == "return" and type(estimator).__name__ == "NaiveForecaster":
        if estimator.strategy == "last" and estimator.sp == 1:
            raise ValueError("sktime's NaiveForecaster would repeat the last return for every bar. Use method naive.")
    if getattr(estimator, "deseasonalize_model", None) == "multiplicative" and y.min() <= 0:
        # A season that grows with the value made 2 to 4% smaller errors on volume, but it needs values above zero.
        if "deseasonalize_model" not in {**params, **_estimator_params(params)}:
            estimator.set_params(deseasonalize_model="additive")
    return estimator


def _settings_used(estimator: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The given settings, and the season that the estimator really has, or 0 for none."""
    internal_keys = {"exog_used", "exog_future"}
    season = getattr(estimator, "sp", None) or 0
    given = {name: value for name, value in params.items() if name not in internal_keys}
    return {**given, "seasonality": 0 if season == 1 else season}


def _align_sktime_future_exog(y: pd.Series, X_future: Any, horizon: int) -> Any:
    if not isinstance(X_future, np.ndarray):
        return X_future
    if isinstance(y.index, pd.RangeIndex):
        start = y.index[-1] + 1
        return pd.DataFrame(X_future, index=pd.RangeIndex(start, start + horizon))
    if isinstance(y.index, pd.DatetimeIndex):
        freq = y.index.freq or pd.infer_freq(y.index)
        if freq is not None:
            try:
                offset = pd.tseries.frequencies.to_offset(freq)
                start = y.index[-1] + offset
                idx = pd.date_range(start=start, periods=horizon, freq=offset)
                return pd.DataFrame(X_future, index=idx)
            except Exception:
                return X_future
    if isinstance(y.index, pd.PeriodIndex):
        try:
            freq = y.index.freq
            if freq is not None:
                start = y.index[-1] + 1
                idx = pd.period_range(start=start, periods=horizon, freq=freq)
                return pd.DataFrame(X_future, index=idx)
        except Exception:
            return X_future
    return X_future


class SktimeMethod(ForecastMethod):
    """Base class for Sktime methods."""
    
    @property
    def category(self) -> str:
        return "sktime"
        
    @property
    def required_packages(self) -> List[str]:
        return ["sktime"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": True}

    def _get_estimator(self, seasonality: int, params: Dict[str, Any]):
        raise NotImplementedError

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
        if not _HAS_SKTIME:
            raise RuntimeError(_SKTIME_IMPORT_ERROR)

        y = series.copy()
        if not isinstance(y.index, pd.RangeIndex) and getattr(y.index, "freq", None) is None:
            try:
                y.index.freq = pd.infer_freq(y.index)
            except Exception:
                pass
        if not isinstance(y.index, pd.RangeIndex) and getattr(y.index, "freq", None) is None:
            y = y.reset_index(drop=True)

        chosen = str(params.get("estimator") or getattr(self, "CAPABILITY_SELECTOR_VALUE", None) or "")
        longest = LONGEST_FITTED_SEASON if chosen.rsplit(".", 1)[-1] in _FITS_EVERY_SEASON_BAR else None
        estimator = self._get_estimator(season_in_use(params, y.to_numpy(), seasonality, longest=longest), params)
        estimator = _suited_to(y, estimator, params, kwargs.get("quantity"))

        X = exog if exog is not None else params.get('exog_used')
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, index=y.index)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_kwargs: Dict[str, Any] = {}
            if _requires_fh_in_fit(estimator):
                fit_kwargs["fh"] = np.arange(1, int(horizon) + 1)
            if X is not None:
                estimator.fit(y, X=X, **fit_kwargs)
            else:
                estimator.fit(y, **fit_kwargs)

        artifact_bytes = self.serialize_artifact(estimator)
        return TrainResult(artifact_bytes=artifact_bytes, params_used=_settings_used(estimator, params))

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
        if not _HAS_SKTIME:
            raise RuntimeError(_SKTIME_IMPORT_ERROR)

        estimator = model  # deserialized sktime estimator
        y = series.copy()
        if not isinstance(y.index, pd.RangeIndex) and getattr(y.index, "freq", None) is None:
            try:
                y.index.freq = pd.infer_freq(y.index)
            except Exception:
                pass
        if not isinstance(y.index, pd.RangeIndex) and getattr(y.index, "freq", None) is None:
            y = y.reset_index(drop=True)

        fh = np.arange(1, horizon + 1)

        X_future = kwargs.get('exog_future')
        if X_future is None:
            X_future = exog_future if exog_future is not None else params.get('exog_future')
        X_future = _align_sktime_future_exog(y, X_future, int(horizon))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if X_future is not None:
                y_pred = estimator.predict(fh=fh, X=X_future)
            else:
                y_pred = estimator.predict(fh=fh)

        from ..forecast_validation import finite_forecast_array

        if isinstance(y_pred, pd.DataFrame):
            if y_pred.shape[1] != 1:
                raise ValueError("Expected one sktime forecast target")
            y_pred = y_pred.iloc[:, 0]
        if isinstance(y_pred, pd.Series) and (
            not y_pred.index.is_unique or not y_pred.index.is_monotonic_increasing
        ):
            raise ValueError("sktime forecast timestamps must be distinct and increasing")
        f_vals = finite_forecast_array(y_pred, (horizon,))
        if f_vals is None:
            raise ValueError(f"Expected exactly {horizon} finite sktime predictions")

        ci_values, metadata = None, {}
        if kwargs.get("ci_alpha") is not None:
            coverage = 1.0 - kwargs["ci_alpha"]
            try:
                intervals = estimator.predict_interval(fh=fh, X=X_future, coverage=coverage)
                ci_values = _sktime_bounds(intervals, y_pred, f_vals, coverage)
            except Exception as exc:
                metadata = {"ci_unavailable_reason": f"{type(estimator).__name__} could not compute a range: {exc}"}

        return ForecastResult(
            forecast=f_vals,
            ci_values=ci_values,
            params_used=_settings_used(estimator, params),
            metadata=metadata,
        )

@ForecastRegistry.register("sktime")
class GenericSktimeMethod(SktimeMethod):
    """Generic wrapper for any Sktime estimator."""

    CAPABILITY_EXECUTION_LIBRARY = "sktime"
    CAPABILITY_SELECTOR_KEY = "estimator"
    CAPABILITY_SELECTOR_MODE = "dotted_path"

    PARAMS: List[Dict[str, Any]] = [
        {"name": "estimator", "type": "str", "description": "Fully qualified class path."},
        {"name": "estimator_params", "type": "dict", "description": "Settings of the estimator, for example {\"deseasonalize\": false}."},
        {
            "name": "seasonality", "type": "int",
            "description": "Bars after which the pattern repeats (default: a day of bars, if the history shows a pattern).",
        },
    ]
    
    @property
    def name(self) -> str:
        return "sktime"
        
    def settings_for(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        if set(params) <= {param["name"] for param in self.PARAMS} - {"estimator"}:
            return self.PARAMS  # needs no import of the library
        return [*self.PARAMS, *({"name": name} for name in inspect.signature(self._estimator_class(params)).parameters)]

    def asked_season(self, params: Dict[str, Any], seasonality: int) -> Optional[int]:
        season = {**params, **_estimator_params(params)}.get("sp")
        return super().asked_season(params, seasonality) if season is None else max(whole_numbers("sp", season, [24]))

    def _estimator_class(self, params: Dict[str, Any]) -> type:
        estimator_path = _validated_estimator_path(
            params.get('estimator') or getattr(self, "CAPABILITY_SELECTOR_VALUE", None)
        )
        if not _HAS_SKTIME:
            raise ImportError(_SKTIME_IMPORT_ERROR)
            
        # Import dynamically
        try:
            module_path, class_name = estimator_path.rsplit('.', 1)
            # sktime 1.0+ forecasting package eagerly imports torch-backed
            # aliases (e.g. cinn) when any sktime.forecasting.* module loads.
            # Prefer a successful torch import first so that path is cheap/safe.
            if module_path.startswith("sktime.forecasting"):
                try:
                    import torch  # noqa: F401
                except Exception:
                    pass
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning)
                warnings.filterwarnings(
                    "ignore",
                    message=r".*swigvarlink.*",
                    category=DeprecationWarning,
                )
                module = importlib.import_module(module_path)
            estimator_cls = getattr(module, class_name)
        except (ValueError, ImportError, AttributeError) as e:
            raise ValueError(f"Could not import sktime estimator '{estimator_path}': {e}")

        try:
            from sktime.forecasting.base import BaseForecaster

            is_forecaster = isinstance(estimator_cls, type) and issubclass(
                estimator_cls,
                BaseForecaster,
            )
        except (ImportError, TypeError) as exc:
            raise ValueError(
                f"Could not validate sktime estimator '{estimator_path}': {exc}"
            ) from exc
        if not is_forecaster:
            raise ValueError(
                f"Estimator '{estimator_path}' is not a sktime BaseForecaster."
            )
        return estimator_cls

    def _get_estimator(self, seasonality: int, params: Dict[str, Any]):
        estimator_cls = self._estimator_class(params)
        class_name = estimator_cls.__name__
        accepted = inspect.signature(estimator_cls).parameters
        given = _estimator_params(params)
        if unknown := sorted(set(given) - set(accepted)):
            raise ValueError(
                f"{class_name} has no setting {', '.join(unknown)}. It has {', '.join(sorted(accepted))}."
            )
        settings = dict(_DEFAULTS.get(class_name, {}))
        if "sp" in accepted and (params.get("seasonality") is not None or "sp" not in settings):
            settings["sp"] = max(1, int(seasonality))
        settings.update({name: value for name, value in params.items() if name in accepted}, **given)
        return estimator_cls(**settings)


class _SktimeAlias(GenericSktimeMethod):
    """A name for one estimator, which therefore is no setting."""

    PARAMS = [param for param in GenericSktimeMethod.PARAMS if param["name"] != "estimator"]


@ForecastRegistry.register("skt_theta")
class SktThetaMethod(_SktimeAlias):
    """Smoothed level plus half of the trend (ThetaForecaster of sktime)."""

    CAPABILITY_SELECTOR_VALUE = "sktime.forecasting.theta.ThetaForecaster"
    CAPABILITY_ALIASES = ("ThetaForecaster", "theta")

    @property
    def name(self) -> str:
        return "skt_theta"


@ForecastRegistry.register("skt_naive")
class SktNaiveMethod(_SktimeAlias):
    """Repeats the last value, but cannot forecast returns (NaiveForecaster of sktime)."""

    CAPABILITY_SELECTOR_VALUE = "sktime.forecasting.naive.NaiveForecaster"
    CAPABILITY_ALIASES = ("NaiveForecaster", "naive")

    @property
    def name(self) -> str:
        return "skt_naive"

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {**super().supports_features, "return": False}


@ForecastRegistry.register("skt_autoets")
class SktAutoETSMethod(_SktimeAlias):
    """Exponential smoothing that picks its trend and season types by an information criterion (AutoETS of sktime)."""

    CAPABILITY_SELECTOR_VALUE = "sktime.forecasting.ets.AutoETS"
    CAPABILITY_ALIASES = ("AutoETS", "autoets")

    @property
    def name(self) -> str:
        return "skt_autoets"
