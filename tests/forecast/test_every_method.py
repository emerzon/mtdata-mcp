"""Every method gets the same histories through the public use case, and has to give a sensible answer."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine
from mtdata.forecast.exceptions import ForecastResultError
from mtdata.forecast.forecast_registry import (
    PRETRAINED_METHODS,
    get_available_forecast_methods,
)
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases.generate import run_forecast_generate

METHODS = [name for name in get_available_forecast_methods() if name not in PRETRAINED_METHODS]


def _bars(closes) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "time": 1_796_000_400.0 + 3600.0 * np.arange(len(closes)), "open": closes, "high": closes, "low": closes,
        "close": closes, "tick_volume": 500.0,
    })


@pytest.fixture
def ask(monkeypatch):
    """The path that a method forecasts from these bars."""

    def ask(bars, method, *, horizon=3, **settings):
        monkeypatch.setattr(
            forecast_engine, "_fetch_history", lambda symbol, timeframe, need, *_, **__: bars.tail(need).reset_index(drop=True),
        )
        monkeypatch.setattr(forecast_engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
        request = ForecastGenerateRequest(
            symbol="EURUSD", method=method, horizon=horizon, model_cache="ephemeral", **settings,
        )
        rows = run_forecast_generate(request, log_events=False)["forecast"]
        assert len(rows) == horizon
        return np.array([row["return" if request.quantity == "return" else "value"] for row in rows])

    return ask


@pytest.mark.parametrize("method", METHODS)
def test_what_never_moved_stays_where_it_is(ask, method):
    # theta expected 11.93 after a price of 3.75, and three methods failed.
    flat = _bars(np.full(400, 3.75))
    if method == "analog":
        with pytest.raises(ForecastResultError, match="did not move, so there is nothing to compare"):
            ask(flat, method)
        return
    np.testing.assert_allclose(ask(flat, method), 3.75, rtol=1e-9)
    np.testing.assert_allclose(ask(flat, method, quantity="return"), 0, atol=1e-9)
    np.testing.assert_allclose(ask(flat, method, target_spec={"column": "tick_volume"}), 500, rtol=1e-9)
