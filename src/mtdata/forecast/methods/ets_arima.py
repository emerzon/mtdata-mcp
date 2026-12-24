"""Exponential smoothing and ARIMA models from statsmodels."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ...utils.coercion import UNPARSED_BOOL, parse_bool_like
from ..common import build_ci_diagnostics as _build_ci_diagnostics
from ..forecast_registry import ForecastRegistry
from ..interface import ForecastMethod, ForecastResult
from ..series_traits import season_in_use

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing as _ETS
    _SM_ETS_AVAILABLE = True
except Exception:
    _SM_ETS_AVAILABLE = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX  # type: ignore
    _SM_SARIMAX_AVAILABLE = True
except Exception:
    _SM_SARIMAX_AVAILABLE = False


class ETSArimaMethod(ForecastMethod):
    """Base class for ETS and ARIMA methods."""

    @property
    def category(self) -> str:
        return "ets_arima"

    @property
    def required_packages(self) -> List[str]:
        return ["statsmodels"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": False, "ci": False}

    @property
    def supports_training(self) -> bool:
        return False

    @property
    def training_category(self):
        return "fast"


_ALPHA = {"name": "alpha", "type": "float|null", "description": "Weight of the latest price (0-1, estimated if omitted)."}
_BETA = {"name": "beta", "type": "float|null", "description": "Weight of the latest change in the trend (estimated if omitted)."}
_GAMMA = {"name": "gamma", "type": "float|null", "description": "Weight of the latest season (estimated if omitted)."}
_DAMPED = {"name": "damped", "type": "bool", "description": "Let the trend fade out (default: true)."}
_SEASONALITY = {
    "name": "seasonality", "type": "int",
    "description": "Bars after which the pattern repeats (default: a day of bars, if the history shows a pattern).",
}

# Trend, whether it fades out, and seasonal pattern.
_Parts = Tuple[Optional[str], bool, Optional[str]]

# The time that a seasonal ARIMA needs grows with the square of the season or faster.
# With a day of short bars, a fit would take minutes, so it is only used if asked for.
_LONGEST_AUTOMATIC_SEASON = 24


def _reads_damped(params: Mapping[str, Any]) -> bool:
    """Trends fade out by default, because prices rarely keep one up.

    On past prices of 15 markets, a trend that continues made the errors of holt
    9% larger than those of the last price (4% with 300 bars), and one that fades
    out made them 2% larger (0.4%).
    """
    damped = parse_bool_like(params.get("damped"), allow_none=True)
    if damped is UNPARSED_BOOL:
        raise ValueError("damped must be true or false.")
    return True if damped is None else damped


def _smooth(
    series: pd.Series, horizon: int, params: Mapping[str, Any], choices: Sequence[_Parts], period: int = 0,
) -> ForecastResult:
    """Fit exponential smoothing with the parts that explain the history best, and continue it.

    Weights that are not given are estimated.
    """
    if not _SM_ETS_AVAILABLE:
        raise RuntimeError("Exponential smoothing requires statsmodels")
    values = np.asarray(series.values, dtype=float)
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for trend, damped, seasonal in choices:
            weights = {"smoothing_level": params.get("alpha")}
            if trend:
                weights["smoothing_trend"] = params.get("beta")
            if seasonal:
                weights["smoothing_seasonal"] = params.get("gamma")
            fit = _ETS(
                values, trend=trend, damped_trend=damped, seasonal=seasonal,
                seasonal_periods=period if seasonal else None, initialization_method="heuristic",
            ).fit(**{name: float(weight) for name, weight in weights.items() if weight is not None})
            fits.append((fit.aicc if np.isfinite(fit.aicc) else np.inf, fit, (trend, damped, seasonal)))
        # The criterion rewards a close fit, but charges for every part.
        _, fit, (trend, damped, seasonal) = min(fits, key=lambda found: found[0])
        forecast = np.asarray(fit.forecast(int(horizon)), dtype=float)
    used: Dict[str, Any] = {"trend": trend, "damped": damped, "seasonal": seasonal, "seasonality": period if seasonal else 0}
    names = {"smoothing_level": "alpha", "smoothing_trend": "beta", "smoothing_seasonal": "gamma", "damping_trend": "phi"}
    for name, short in names.items():
        weight = fit.params.get(name)
        if weight is not None and np.isfinite(weight):
            used[short] = float(weight)
    return ForecastResult(forecast=forecast, params_used=used)


def _seasonal_period(seasonality: Any, bars: int, subject: str, timeframe: Any) -> int:
    """Check that the history shows the season at least twice."""
    period = int(seasonality or 0)
    if period < 2:
        raise ValueError(f"{subject} requires a seasonality of at least 2")
    if bars < 2 * period:
        cycle = f"{period} bars" + (f" on {str(timeframe).strip().upper()}" if timeframe else "")
        raise ValueError(
            f"{subject} requires at least {2 * period} observations (2 full cycles of {cycle}); got {bars}. "
            "Increase lookback, set a shorter seasonality, or use ses or holt."
        )
    return period


@ForecastRegistry.register("ses")
class SESMethod(ETSArimaMethod):
    PARAMS: List[Dict[str, Any]] = [_ALPHA]

    @property
    def name(self) -> str:
        return "ses"

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        result = _smooth(series, horizon, params, [(None, False, None)])
        return ForecastResult(forecast=result.forecast, params_used={"alpha": result.params_used["alpha"]})


@ForecastRegistry.register("holt")
class HoltMethod(ETSArimaMethod):
    PARAMS: List[Dict[str, Any]] = [_ALPHA, _BETA, _DAMPED]

    @property
    def name(self) -> str:
        return "holt"

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        return _smooth(series, horizon, params, [("add", _reads_damped(params), None)])


@ForecastRegistry.register("holt_winters_add")
class HoltWintersAddMethod(ETSArimaMethod):
    PARAMS: List[Dict[str, Any]] = [_SEASONALITY, _ALPHA, _BETA, _GAMMA, _DAMPED]
    _seasonal = "add"

    @property
    def name(self) -> str:
        return "holt_winters_add"

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        damped = _reads_damped(params)
        if params.get("seasonality") is None and season_in_use(params, series.values, seasonality) < 2:
            return _smooth(series, horizon, params, [("add", damped, None)])
        period = _seasonal_period(seasonality, len(series), "Holt-Winters", kwargs.get("timeframe"))
        return _smooth(series, horizon, params, [("add", damped, self._seasonal)], period)


@ForecastRegistry.register("holt_winters_mul")
class HoltWintersMulMethod(HoltWintersAddMethod):
    _seasonal = "mul"

    @property
    def name(self) -> str:
        return "holt_winters_mul"


@ForecastRegistry.register("ets")
class ETSMethod(ETSArimaMethod):
    """Exponential smoothing that finds out whether the history has a trend or a season."""

    PARAMS: List[Dict[str, Any]] = [
        _SEASONALITY,
        {
            "name": "trend", "type": "str|null",
            "description": "Trend: auto, add, mul or none (default: auto, only if the history shows one).",
        },
        {
            "name": "seasonal", "type": "str|null",
            "description": "Season: auto, add, mul or none (default: auto, only if the history shows one).",
        },
        _DAMPED, _ALPHA, _BETA, _GAMMA,
    ]

    @property
    def name(self) -> str:
        return "ets"

    @staticmethod
    def _part(params: Mapping[str, Any], name: str) -> Optional[str]:
        """Read one part of the model. None stands for leaving it out."""
        text = str(params.get(name, "auto")).strip().lower()
        for value, spellings in {
            "auto": ("auto",), "add": ("add", "a", "additive"), "mul": ("mul", "m", "multiplicative"),
            None: ("", "none", "null", "nil"),
        }.items():
            if text in spellings:
                return value
        raise ValueError(f"Invalid ETS {name}: {params[name]!r} (use auto, add, mul or none)")

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        trend, seasonal, damped = self._part(params, "trend"), self._part(params, "seasonal"), _reads_damped(params)
        period = season_in_use(params, series.values, seasonality) if seasonal == "auto" else 1
        seasons = [None, "add"] if period > 1 and len(series) >= 2 * period else [None]
        if seasonal != "auto":
            seasons = [seasonal]
            if seasonal:
                period = _seasonal_period(seasonality, len(series), "An ETS season", kwargs.get("timeframe"))
        trends = [None, "add"] if trend == "auto" else [trend]
        choices = [(part, damped and part is not None, season) for season in seasons for part in trends]
        return _smooth(series, horizon, params, choices, period)


_ARIMA_TREND = {
    "name": "trend", "type": "str",
    "description": "Constant and trend: n, c, t or ct (default: n, or c without differencing).",
}


def _typical_size(values: np.ndarray) -> float:
    size = float(np.std(values))
    return size if np.isfinite(size) and size > 0 else 1.0


def _seasonal_order(values: np.ndarray, seasonality: Any, params: Dict[str, Any]) -> Tuple[int, ...]:
    """The seasonal part of the model, if the user asks for one or the history shows a season."""
    if params.get("seasonal_order") is not None:
        return tuple(int(value) for value in params["seasonal_order"])
    given = [params.get(name) for name in "PDQ"]
    orders = tuple(int(value or 0) for value in given)
    asked = any(orders) or params.get("seasonality") is not None
    season = int(seasonality or 0) if asked else season_in_use(params, values, seasonality)
    if season > _LONGEST_AUTOMATIC_SEASON and params.get("seasonality") is None:
        if asked:
            raise ValueError(
                f"A seasonal ARIMA with a season of {season} bars takes minutes to fit. "
                "Give a shorter seasonality, for example 4 or 24, or use arima."
            )
        season = 0
    if all(value is None for value in given):
        orders = (0, 1, 1)
    # A season of one bar is no season, which statsmodels only accepts as zero.
    return (*orders, season) if season > 1 and any(orders) else (0, 0, 0, 0)


def arima_trend(order: Sequence[int], seasonal_order: Sequence[int] = ()) -> str:
    """Constant to use by default.

    Once differences are taken, a constant is a trend that never ends. On past
    prices of 15 markets, it made the errors 2.5% larger. Without differences, the
    model needs the constant to return to the average instead of to zero.
    """
    return "n" if order[1] or any(seasonal_order[1:2]) else "c"


@ForecastRegistry.register("arima")
class ARIMAMethod(ETSArimaMethod):
    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": True}

    PARAMS: List[Dict[str, Any]] = [
        {"name": "order", "type": "tuple", "description": "(p,d,q) order (optional)."},
        {"name": "p", "type": "int", "description": "AR order (default: 1)."},
        {"name": "d", "type": "int", "description": "Differencing order (default: 1)."},
        {"name": "q", "type": "int", "description": "MA order (default: 1)."},
        _ARIMA_TREND,
        {"name": "alpha", "type": "float", "description": "CI alpha (default: 0.05)."},
    ]

    @property
    def name(self) -> str:
        return "arima"
        
    @property
    def category(self) -> str:
        return "arima"

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        return self._forecast_sarimax(series, horizon, seasonality, params, seasonal=False, exog_future=exog_future, **kwargs)

    def _forecast_sarimax(self, series, horizon, seasonality, params, seasonal, exog_future=None, **kwargs):
        if not _SM_SARIMAX_AVAILABLE:
            raise RuntimeError("SARIMAX requires statsmodels")

        vals = series.values.astype(float)
        if params.get('order') is not None:
            order = tuple(int(value) for value in params['order'])
        else:
            order = tuple(1 if params.get(name) is None else int(params[name]) for name in "pdq")

        seasonal_order = _seasonal_order(vals, seasonality, params) if seasonal else (0, 0, 0, 0)
        trend = params.get('trend') or arima_trend(order, seasonal_order)
        ci_alpha = kwargs.get('ci_alpha', params.get('alpha', 0.05))
        
        exog_used = kwargs.get('exog_used')
        if exog_used is None:
            exog_used = params.get('exog_used')
        exog_future_arr = kwargs.get('exog_future')  # This might come from kwargs or explicit arg
        if exog_future_arr is None:
            exog_future_arr = params.get('exog_future')
        
        # The interface defines exog_future as Optional[pd.DataFrame], but some
        # call sites still pass numpy arrays, so handle both.
        
        exog_u = exog_used
        exog_f = exog_future_arr if exog_future_arr is not None else exog_future
        
        if isinstance(exog_u, pd.DataFrame):
            exog_u = exog_u.values
        if isinstance(exog_f, pd.DataFrame):
            exog_f = exog_f.values

        # Counted in typical moves from the average, the model is the same but the search
        # for its weights ends. With raw prices, one fit in six gave up. The averages have
        # to stay if neither differences nor a constant can stand for them.
        centred = bool(order[1] or seasonal_order[1] or 'c' in str(trend))
        unit = _typical_size(np.diff(vals)) if vals.size > 1 else 1.0
        level = float(np.mean(vals)) if centred else 0.0
        if exog_u is not None:
            exog_u = np.asarray(exog_u, dtype=float)
            exog_units = np.array([_typical_size(column) for column in exog_u.T])
            exog_levels = exog_u.mean(axis=0) if centred else 0.0
            exog_u = (exog_u - exog_levels) / exog_units
            if exog_f is not None:
                exog_f = (np.asarray(exog_f, dtype=float) - exog_levels) / exog_units

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = _SARIMAX(
                (vals - level) / unit,
                order=order,
                seasonal_order=seasonal_order,
                trend=str(trend),
                enforce_stationarity=True,
                enforce_invertibility=True,
                exog=exog_u,
                concentrate_scale=True,
            )
            # ARIMA(0,1,0), which repeats the last price, has no weights to search for.
            res = model.fit(method='lbfgs', disp=False, maxiter=100) if model.k_params else model.smooth([])
            found = getattr(res, "mle_retvals", None) or {}
            # A search that starts at the best weights cannot improve them and reports a
            # failure. The slope of the likelihood tells it from a real one.
            if found.get("converged") is False and not np.max(np.abs(found.get("gopt", np.inf))) < 0.01:
                raise RuntimeError(
                    f"{self.name.upper()} maximum-likelihood fit did not converge; "
                    "adjust the order or use a more stable forecast method."
                )
            
            if exog_f is not None:
                pred = res.get_forecast(steps=int(horizon), exog=exog_f)
            else:
                pred = res.get_forecast(steps=int(horizon))
                
        pm = pred.predicted_mean
        f_vals = np.asarray(pm, dtype=float) * unit + level
        
        ci = None
        metadata: Optional[Dict[str, Any]] = None
        _alpha = float(ci_alpha) if ci_alpha is not None else 0.05
        try:
            ci_df = pred.conf_int(alpha=_alpha)
            ci_arr = np.asarray(ci_df) * unit + level
            if ci_arr.ndim == 2 and ci_arr.shape[1] >= 2:
                ci = (ci_arr[:, 0], ci_arr[:, 1])
            else:
                warning_text = "Confidence interval output did not include two numeric bounds."
                metadata = _build_ci_diagnostics(
                    provider=self.name,
                    requested=True,
                    available=False,
                    status="unavailable",
                    alpha=_alpha,
                    warning=warning_text,
                    interval_columns=list(getattr(ci_df, "columns", [])),
                )
                metadata["ci_warning"] = warning_text
        except Exception as ex:
            warning_text = f"Failed to compute confidence intervals: {ex}"
            metadata = _build_ci_diagnostics(
                provider=self.name,
                requested=True,
                available=False,
                status="failed",
                alpha=_alpha,
                warning=warning_text,
                error=str(ex),
                error_type=type(ex).__name__,
            )
            metadata["ci_warning"] = warning_text
            
        params_used = {"order": tuple(order), "seasonal_order": tuple(seasonal_order), "trend": str(trend)}
        if exog_u is not None:
            params_used["exog"] = {"n_features": int(exog_u.shape[1])}
            
        return ForecastResult(forecast=f_vals, ci_values=ci, params_used=params_used, metadata=metadata)

@ForecastRegistry.register("sarima")
class SARIMAMethod(ARIMAMethod):
    PARAMS: List[Dict[str, Any]] = [
        {"name": "order", "type": "tuple", "description": "(p,d,q) order (optional)."},
        {"name": "seasonal_order", "type": "tuple", "description": "(P,D,Q,m) order (optional)."},
        {"name": "p", "type": "int", "description": "AR order (default: 1)."},
        {"name": "d", "type": "int", "description": "Differencing order (default: 1)."},
        {"name": "q", "type": "int", "description": "MA order (default: 1)."},
        {"name": "P", "type": "int", "description": "Seasonal AR order (default: 0)."},
        {"name": "D", "type": "int", "description": "Seasonal differencing order (default: 1 with a season)."},
        {"name": "Q", "type": "int", "description": "Seasonal MA order (default: 1 with a season)."},
        _SEASONALITY,
        _ARIMA_TREND,
        {"name": "alpha", "type": "float", "description": "CI alpha (default: 0.05)."},
    ]

    @property
    def name(self) -> str:
        return "sarima"

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        return self._forecast_sarimax(series, horizon, seasonality, params, seasonal=True, exog_future=exog_future, **kwargs)


