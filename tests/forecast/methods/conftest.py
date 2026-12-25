"""The public forecast_generate on bars that a test makes up."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases.generate import run_forecast_generate


@pytest.fixture
def ask(monkeypatch):
    """Answers a request for these bars, of which only as many are loaded as the forecast asks for."""

    def ask(bars: pd.DataFrame, **settings) -> dict:
        def load(symbol, timeframe, need, *_, **__):
            return bars.tail(need).reset_index(drop=True)

        monkeypatch.setattr(forecast_engine, "_fetch_history", load)
        monkeypatch.setattr(forecast_engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
        request = {"symbol": "EURUSD", "horizon": 3, "detail": "standard", "model_cache": "ephemeral", **settings}
        return run_forecast_generate(ForecastGenerateRequest(**request), log_events=False)

    return ask


@pytest.fixture
def forecast(ask):
    """The path that a method forecasts."""

    def forecast(bars: pd.DataFrame, method: str, **settings) -> np.ndarray:
        rows = ask(bars, method=method, **settings)["forecast"]
        return np.array([row["return"] if "return" in row else row["value"] for row in rows])

    return forecast
