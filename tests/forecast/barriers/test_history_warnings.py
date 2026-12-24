"""What the history loader warns about has to reach the user of every barrier tool."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import (
    barrier_backtest,
    barriers_optimization,
    barriers_probabilities,
)
from mtdata.forecast.requests import ForecastBarrierBacktestRequest

WARNING = "The broker has only 600 of 2,000 bars."
PAIR = {"tp_pct": 0.5, "sl_pct": 0.5}


@pytest.fixture(autouse=True)
def short_history(monkeypatch):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.001, 600)))
    frame = pd.DataFrame({"time": 1_780_000_000 + np.arange(600) * 3600.0, "open": close, "high": close * 1.001, "low": close * 0.999, "close": close})
    frame.attrs["warnings"] = [WARNING]
    for module in (barriers_probabilities, barriers_optimization):
        monkeypatch.setattr(module, "_fetch_history", lambda *args, **kwargs: frame.copy())
        monkeypatch.setattr(module, "_get_tick_size", lambda symbol: 0.01)
        monkeypatch.setattr(module, "_get_live_reference_price", lambda symbol, direction: (None, None))
    monkeypatch.setattr(barrier_backtest, "fetch_history", lambda *args, **kwargs: frame.copy())
    monkeypatch.setattr(barrier_backtest, "get_tick_size", lambda symbol: 0.01)
    monkeypatch.setattr(barrier_backtest, "resolve_forecast_symbol", lambda symbol: (symbol, None))


def test_simulated_probabilities():
    answer = barriers_probabilities.forecast_barrier_hit_probabilities("TEST", "H1", 6, direction="long", params={"n_sims": 500}, **PAIR)
    assert WARNING in answer["warnings"]


def test_the_closed_formula():
    answer = barriers_probabilities.forecast_barrier_closed_form("TEST", "H1", 6, direction="long", barrier=101.0)
    assert WARNING in answer["warnings"]


@pytest.mark.parametrize("method", ["mc_gbm_bb", "ensemble"])
def test_the_optimizer_says_it_once(method):
    answer = barriers_optimization.forecast_barrier_optimize(
        "TEST", "H1", 6, method=method, direction="long", params={"n_sims": 500, "seed": 1},
    )
    assert answer["warnings"].count(WARNING) == 1


def test_the_backtest():
    request = ForecastBarrierBacktestRequest(
        symbol="TEST", lookback=100, horizon=4, steps=3, n_sims=200, barrier={"unit": "pct", "take_profit": 1, "stop_loss": 1},
    )
    assert barrier_backtest.run_barrier_backtest(request)["warnings"] == [WARNING]
