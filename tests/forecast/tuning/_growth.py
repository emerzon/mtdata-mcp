"""A method whose best setting is known: it lets the last price grow by a fixed rate."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from mtdata.forecast.forecast_registry import (
    ForecastMethod,
    ForecastRegistry,
    _cached_forecast_methods_snapshot,
)
from mtdata.forecast.interface import ForecastResult
from mtdata.forecast.requests import ForecastTuneOptunaRequest
from mtdata.forecast.tune import run_forecast_tuning


class Growth(ForecastMethod):
    PARAMS = [{"name": "rate", "type": "float", "description": "Growth per bar."}]
    supports_features = {"price": True, "return": True, "volatility": False, "ci": False}
    name = "growth"
    category = "classical"
    required_packages: list = []
    # Without a rate, the price stays where it is, or the method fails.
    needs_a_rate = False
    highest_rate = np.inf

    def forecast(self, series, horizon, seasonality, params, exog_future=None, **kwargs) -> ForecastResult:
        if "rate" not in params and self.needs_a_rate:
            raise ValueError("growth needs a rate.")
        rate = float(params.get("rate", 0.0))
        if rate > self.highest_rate:
            raise ValueError("The rate is too high.")
        path = float(series.iloc[-1]) * np.exp(rate * np.arange(1, horizon + 1))
        return ForecastResult(forecast=path, params_used={"rate": rate})


def registered(method=Growth):
    """Offer the method as long as the generator lives. For fixtures."""
    ForecastRegistry.register(method.name)(method)
    yield method
    del ForecastRegistry._methods[method.name]
    _cached_forecast_methods_snapshot.cache_clear()


def row_of(answer: Dict[str, Any], settings: str) -> Dict[str, Any]:
    """The row of some settings in the answer."""
    return next(row for row in answer["ranked_settings"] if row["settings"] == settings)


def tune(request_type: Any = ForecastTuneOptunaRequest, **settings: Any) -> Dict[str, Any]:
    """Look for the growth rate at 20 test points, unless told otherwise.

    Each test begins where the one before it ended, so that a test can say which bars fail.
    """
    settings = {"steps": 20, "spacing": settings.get("horizon", 12), **settings}
    if "methods" not in settings:
        settings = {"methods": ["growth"], "search_space": {"rate": {"min": 0, "max": 0.002, "type": "float"}}, **settings}
    return run_forecast_tuning(request_type(symbol="TEST", **settings))
