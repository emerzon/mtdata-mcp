"""What the history loader warns about has to reach the user of every barrier tool."""

import numpy as np
import pytest

from mtdata.forecast import barrier_backtest
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import (
    forecast_barrier_closed_form,
    forecast_barrier_hit_probabilities,
)
from mtdata.forecast.requests import ForecastBarrierBacktestRequest

from ._helpers import walk

WARNING = "The broker has only 600 of 2,000 bars."


@pytest.fixture(autouse=True)
def short_history(market):
    frame = walk(600, candles=True)
    frame.attrs["warnings"] = [WARNING]
    market(frame, tick=0.01)
    return frame


def test_the_odds_of_a_pair():
    answer = forecast_barrier_hit_probabilities("TEST", "H1", 6, tp_pct=0.5, sl_pct=0.5)
    assert answer["warnings"].count(WARNING) == 1


def test_the_odds_of_a_level():
    assert WARNING in forecast_barrier_closed_form("TEST", "H1", 6, barrier=101.0)["warnings"]


@pytest.mark.parametrize("method", ["mc_gbm_bb", "ensemble"])
def test_the_optimizer_says_it_once(method):
    answer = forecast_barrier_optimize("TEST", "H1", 6, method=method, params={"n_sims": 500, "seed": 1})
    assert answer["warnings"].count(WARNING) == 1


def test_the_backtest(short_history, monkeypatch):
    monkeypatch.setattr(barrier_backtest, "fetch_history", lambda *args, **kwargs: short_history.copy())
    monkeypatch.setattr(barrier_backtest, "get_tick_size", lambda symbol: 0.01)
    monkeypatch.setattr(barrier_backtest, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    request = ForecastBarrierBacktestRequest(
        symbol="TEST", lookback=100, horizon=4, steps=3, spread_bps=1, commission_bps_per_side=0,
        barrier={"unit": "pct", "take_profit": 1, "stop_loss": 1},
    )
    assert barrier_backtest.run_barrier_backtest(request)["warnings"] == [WARNING]


def test_a_last_close_without_a_price_is_refused(short_history, market):
    short_history.loc[short_history.index[-1], "close"] = np.nan
    market(short_history)
    for tool, levels in (
        (forecast_barrier_hit_probabilities, {"tp_pct": 1, "sl_pct": 1}), (forecast_barrier_closed_form, {"barrier": 101}),
        (forecast_barrier_optimize, {}),
    ):
        assert "Latest close is non-finite" in tool("TEST", **levels)["error"]
        market(short_history, bid=100, ask=100)
        assert "error" not in tool("TEST", **levels)
        market(short_history)


def test_a_history_of_a_few_bars_is_refused(market):
    market(walk(9))
    for result in (forecast_barrier_hit_probabilities("TEST", tp_pct=1, sl_pct=1), forecast_barrier_optimize("TEST")):
        assert "Insufficient history" in result["error"] and result["error_code"] == "insufficient_data"
