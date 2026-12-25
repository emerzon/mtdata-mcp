from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.forecasting.theta import ThetaModel

from ...utils.coercion import UNPARSED_BOOL, parse_bool_like
from ..forecast_registry import ForecastRegistry
from ..forecast_validation import forecast_count
from ..interface import ForecastMethod, ForecastResult
from ..series_traits import season_in_use, seasonal_period, wanders

_SEASONALITY = {
    "name": "seasonality", "type": "int",
    "description": "Bars after which the pattern repeats, or 0 for none (default: a day of bars, if the history shows a pattern).",
}


class ClassicalMethod(ForecastMethod):
    """Base class for classical methods."""
    
    @property
    def category(self) -> str:
        return "classical"
        
    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": False}

@ForecastRegistry.register("naive")
class NaiveMethod(ClassicalMethod):
    """The value stays where it is. For returns that means none, and not the last return again."""

    PARAMS: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "naive"

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        *,
        quantity: str = "price",
        **kwargs
    ) -> ForecastResult:
        if len(series) == 0:
            raise ValueError("Naive forecast requires at least 1 data point")
        last_val = 0.0 if quantity == "return" else float(series.iloc[-1])
        f_vals = np.full(int(horizon), last_val, dtype=float)
        return ForecastResult(forecast=f_vals, params_used={})

@ForecastRegistry.register("drift")
class DriftMethod(ClassicalMethod):
    """The average change of the history goes on. For returns, that is the average return."""

    MIN_POINTS = 2
    PARAMS: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "drift"

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        *,
        quantity: str = "price",
        **kwargs
    ) -> ForecastResult:
        vals = np.asarray(series.values, dtype=float)
        n = int(vals.size)
        if n < self.MIN_POINTS:
            raise ValueError(
                f"DriftMethod requires at least {self.MIN_POINTS} data points, got {n}"
            )
        if not np.all(np.isfinite(vals)):
            raise ValueError("DriftMethod requires all series values to be finite")
        if quantity == "return":
            average = float(np.mean(vals))
            return ForecastResult(forecast=np.full(int(horizon), average), params_used={"slope": average})
        slope = (float(vals[-1]) - float(vals[0])) / float(n - 1)
        f_vals = float(vals[-1]) + slope * np.arange(1, int(horizon) + 1, dtype=float)
        return ForecastResult(forecast=f_vals, params_used={"slope": slope})

@ForecastRegistry.register("seasonal_naive")
class SeasonalNaiveMethod(ClassicalMethod):
    PARAMS: List[Dict[str, Any]] = [
        {"name": "seasonality", "type": "int", "description": "Bars to repeat (default: a day of bars)."},
    ]

    @property
    def name(self) -> str:
        return "seasonal_naive"

    def asked_season(self, params: Dict[str, Any], seasonality: int) -> Optional[int]:
        return seasonality

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        m = int(seasonality)
        if m <= 0 or len(series) < m:
            raise ValueError("Insufficient data for seasonal_naive")
        
        last_season = np.asarray(series.values[-m:], dtype=float)
        if not np.all(np.isfinite(last_season)):
            raise ValueError("SeasonalNaive forecast requires last m values to be finite")
        reps = int(math.ceil(int(horizon) / float(m)))
        f_vals = np.tile(last_season, reps)[: int(horizon)]
        return ForecastResult(forecast=f_vals, params_used={"seasonality": m})

@ForecastRegistry.register("theta")
class ThetaMethod(ClassicalMethod):
    PARAMS: List[Dict[str, Any]] = [_SEASONALITY]

    @property
    def name(self) -> str:
        return "theta"

    @property
    def supports_features(self) -> Dict[str, bool]:
        # The library's forecast is a path without a range.
        return {"price": True, "return": True, "volatility": True, "ci": False}

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        vals = np.asarray(series.values, dtype=float)
        n = int(vals.size)
        if n == 0:
            raise ValueError("Theta forecast requires at least 1 data point")
        if not np.all(np.isfinite(vals)):
            raise ValueError("Theta forecast requires all series values to be finite")
        if set(params) - {"seasonality"}:
            raise ValueError(
                "Theta takes no parameter but seasonality; smoothing is fitted "
                "by the canonical Theta model."
            )
        m = season_in_use(params, vals, seasonality)
        seasonal = m > 1
        if seasonal:
            seasonal_period(m, n, "theta", kwargs.get("timeframe"))
        # Counted from the last value, or season, because the library finds a steep trend in values that never change.
        level = vals[-m:].mean()
        model = ThetaModel(
            pd.Series(vals - level),
            period=m if seasonal else None,
            deseasonalize=seasonal,
            use_test=False,
            method="additive",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a history without any move has no variance
            fitted = model.fit(use_mle=False, disp=False)
        f_vals = level + fitted.forecast(int(horizon), theta=2.0).to_numpy(dtype=float)
        return ForecastResult(
            forecast=f_vals,
            params_used={
                "backend": "statsmodels",
                "model_name": "ThetaModel",
                "alpha": float(fitted._alpha),
                "trend_slope": float(fitted._b0),
                "theta": 2.0,
                "seasonality": m if seasonal else 0,
            },
        )

@ForecastRegistry.register("fourier_ols")
class FourierOLSMethod(ClassicalMethod):
    PARAMS: List[Dict[str, Any]] = [
        _SEASONALITY,
        {
            "name": "terms", "type": "int",
            "description": "Waves in the pattern (default: 1, if the history shows a pattern). A number is used in any case.",
        },
        {"name": "trend", "type": "bool", "description": "Continue the straight trend of the history (default: False)."},
    ]

    @property
    def name(self) -> str:
        return "fourier_ols"

    @staticmethod
    def _terms(params: Dict[str, Any]) -> Optional[int]:
        return None if params.get("terms") is None else forecast_count("terms", params["terms"], minimum=0)

    def asked_season(self, params: Dict[str, Any], seasonality: int) -> Optional[int]:
        # Whoever asks for waves gets them, although prices nearly never show a pattern.
        return seasonality if self._terms(params) else super().asked_season(params, seasonality)

    def forecast(
        self, 
        series: pd.Series, 
        horizon: int, 
        seasonality: int, 
        params: Dict[str, Any], 
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        """Fit seasonal waves, and a trend if wanted, and continue them from the last value.

        One wave without a trend made the smallest errors in tests on past prices of
        many markets. More waves and a trend mostly repeat the noise of the history.
        Without a season or a trend, the forecast repeats the last price.
        """
        vals = np.asarray(series.values, dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError("FourierOLS forecast requires all series values to be finite")
        n = int(vals.size)
        asked, terms = self.asked_season(params, seasonality), self._terms(params)
        period = season_in_use(params, vals, seasonality) if asked is None else asked
        trend = parse_bool_like(params.get('trend'), allow_none=True)
        if trend is UNPARSED_BOOL:
            raise ValueError("fourier_ols trend must be true or false.")
        waves = min(1 if terms is None else terms, period // 2)
        if waves:
            # Waves fitted to less than two full cycles copy the shape of the history
            # instead of finding a pattern that repeats.
            seasonal_period(period, n, "fourier_ols", kwargs.get("timeframe"))

        tt = np.arange(1, n + int(horizon) + 1, dtype=float)
        columns = [np.ones(tt.size)]
        if trend:
            columns.append(tt)
        for k in range(1, waves + 1):
            w = 2.0 * math.pi * k / period
            columns.append(np.sin(w * tt))
            columns.append(np.cos(w * tt))
        X = np.column_stack(columns)

        coef, _, _, _ = np.linalg.lstsq(X[:n], vals, rcond=None)
        curve = X @ coef
        f_vals = curve[n:]
        misses = vals - curve[:n]
        # Prices wander away from any fitted curve, so the last miss carries over
        # to the next bars. Returns scatter around it, and their last miss doesn't.
        if wanders(misses):
            f_vals = f_vals + misses[-1]
        return ForecastResult(
            forecast=f_vals.astype(float, copy=False), 
            params_used={
                "seasonality": period if waves else 0,
                "terms": waves,
                "trend": bool(trend),
            },
        )
