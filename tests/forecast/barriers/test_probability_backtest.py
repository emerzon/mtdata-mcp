import inspect
import math

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import barrier_backtest as engine
from mtdata.forecast.barrier_metrics import probability_scores
from mtdata.forecast.requests import ForecastBarrierBacktestRequest


def test_brier_log_loss_and_sequential_reference():
    rows = [{"probabilities": {"tp": 0.5, "sl": 0.5, "timeout": 0}, "outcome": actual,
             "net_return_pct": pnl, "ambiguous": False} for actual, pnl in [("tp", 1), ("sl", -2)]]
    scores = probability_scores(rows)
    assert scores["brier_score"] == 0.5
    assert scores["base_rate_brier_score"] == pytest.approx((2 / 3 + 0.875) / 2)
    assert scores["log_loss"] == pytest.approx(math.log(2))
    assert scores["ece"] == 0
    assert scores["realized_ev_pct"] == -0.5
    assert scores["sample_status"] == "limited"


def experiment(**options):
    return ForecastBarrierBacktestRequest(
        symbol="EURUSD", lookback=20, horizon=2, steps=2, n_sims=200, detail="full",
        barrier={"unit": "pct", "take_profit": 1, "stop_loss": 1}, **options,
    )


def test_anchor_never_uses_future_and_ohlc_labels_include_ties(monkeypatch):
    frame = pd.DataFrame(np.full((24, 4), 100.0), columns=["open", "high", "low", "close"])
    frame["time"] = np.arange(24)
    frame.loc[20, "high"] = 102
    frame.loc[22, ["high", "low"]] = [102, 98]
    monkeypatch.setattr(engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    monkeypatch.setattr(engine, "get_tick_size", lambda symbol: 0.01)
    monkeypatch.setattr(engine, "fetch_history", lambda *args, **kwargs: frame)
    request = experiment(same_bar_policy="neutral", cost_bps=5)
    result = engine.run_barrier_backtest(request)
    first, second = result["forecasts"]
    assert [first["anchor_time"], second["anchor_time"]] == ["1970-01-01T00:00:19Z", "1970-01-01T00:00:21Z"]
    assert [first["outcome"], second["outcome"]] == ["tp", "tie"]
    assert result["metrics"]["realized_ev_pct"] == pytest.approx(0.45)
    frame.loc[20, ["close", "low"]] = [97, 96]
    assert engine.walk_forward(request, frame)[0]["probabilities"] == first["probabilities"]
    with pytest.raises(ValueError, match="increasing"):
        engine.walk_forward(request, frame.iloc[::-1])
    with pytest.raises(ValueError, match="spacing"):
        experiment(spacing=1)


def test_percentage_levels_are_snapped_before_observing_high(monkeypatch):
    frame = pd.DataFrame(np.full((24, 4), 100.0), columns=["open", "high", "low", "close"])
    frame.loc[20, "high"] = 101
    monkeypatch.setattr(engine, "get_tick_size", lambda symbol: 0.25)
    request = experiment()
    request.barrier.take_profit = 1.1
    row = engine.walk_forward(request, frame)[0]
    assert row["tp_price"] == 101 and row["outcome"] == "tp"


def test_short_gap_precedes_both_touches():
    assert engine.observed_exit(
        np.array([[103, 105, 98, 99]]), anchor=100, tp=99, sl=101, policy="tp_first",
    ) == ("sl", 103, False, 1)


def test_backtest_tool_reports_history_error(monkeypatch):
    from mtdata.core import forecast

    monkeypatch.setattr(forecast, "_forecast_connection_error", lambda: None)
    monkeypatch.setattr(forecast, "_should_isolate_forecast_operation", lambda *args: False)
    monkeypatch.setattr(engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    monkeypatch.setattr(engine, "fetch_history", lambda *args, **kwargs: pd.DataFrame())
    out = inspect.unwrap(forecast.forecast_barrier_backtest)(experiment())
    assert out["success"] is False
    assert "24 completed bars" in out["error"]
