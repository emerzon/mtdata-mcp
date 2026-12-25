"""Forecast candidates turn past forecasts into signals without seeing the future."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics import strategy_validate as engine
from mtdata.analytics.requests import StrategyCandidate, StrategyValidateRequest
from mtdata.analytics.strategy_validate import _forecast_signal, validate_strategies

from ._broker import Broker, bars_from

HORIZON = 12


def _frame(count=600):
    return bars_from(100 + np.sin(np.arange(count) / 4))


def _candidate(method="naive", *, horizon=1, params=None, **fields):
    return StrategyCandidate(
        id="forecast", type="forecast_threshold", method=method, horizon=horizon, params={} if params is None else params, **fields
    )


def _validate(broker, *candidates, **settings):
    settings = {"lookback": 400, "n_splits": 2, "spread_bps": 0.0, "slippage_bps": 0.0, "commission_bps_per_side": 0.0, **settings}
    candidates = [{"type": "forecast_threshold", "method": "naive", **candidate} for candidate in candidates]
    return validate_strategies(StrategyValidateRequest(symbol="TEST", candidates=candidates, **settings), broker)


def _forecasting(monkeypatch, forecast):
    execute = Mock(side_effect=forecast)
    monkeypatch.setattr("mtdata.forecast.forecast.execute_forecast", execute)
    return execute


def test_each_forecast_sees_only_the_bars_before_it(monkeypatch):
    frame = _frame(35)
    execute = _forecasting(monkeypatch, lambda **_: {"expected_return": 0.01})
    signal = _forecast_signal(frame, _candidate(params={"lookback": 30}), "TEST", "H1")
    # From the first bar with 30 closes up to the last one that leaves a bar to trade.
    assert signal[signal.notna()].index.tolist() == [29, 30, 31, 32, 33]
    for anchor, call in zip(range(29, 34), execute.call_args_list, strict=True):
        history = call.kwargs["prefetched_df"]
        assert history.index.tolist() == list(range(anchor - 29, anchor + 1))
        assert pd.Timestamp(call.kwargs["as_of"]).timestamp() == history["time"].iloc[-1] + 3600
        assert call.kwargs["model_cache"] == "ephemeral"


def test_forecasts_are_as_far_apart_as_they_look_ahead(monkeypatch):
    _forecasting(monkeypatch, lambda **_: {"expected_return": 0.01})
    signal = _forecast_signal(_frame(100), _candidate(horizon=5, params={"lookback": 30}), "TEST", "H1")
    assert signal[signal.notna()].index.tolist() == list(range(29, 95, 5))


@pytest.mark.parametrize("method", ["naive", "theta"])
def test_training_history_defaults_to_that_of_a_live_forecast(monkeypatch, method):
    execute = _forecasting(monkeypatch, lambda **_: {"expected_return": 0.01})
    _forecast_signal(_frame(1_100), _candidate(method, horizon=HORIZON), "TEST", "H1")
    bars = [len(call.kwargs["prefetched_df"]) for call in execute.call_args_list]
    # The first forecasts use the history that there is, if it has at least 50 bars.
    assert bars == [min(1_000, 50 + HORIZON * number) for number in range(len(bars))]
    assert bars[-1] == 1_000


def test_each_method_of_an_ensemble_learns_from_as_much_as_in_a_live_forecast():
    # analog looks for matches in 5,000 bars. drift, which learns from 1,000, got all of them here, but not live.
    rises, falls = np.linspace(100, 200, 4_500), np.linspace(200, 160, 1_000)
    noise = np.random.default_rng(2).normal(0, 0.01, 5_500)
    candidate = _candidate("ensemble", horizon=HORIZON, params={"methods": "analog,drift", "weights": "0,1"})
    signal = _forecast_signal(bars_from(np.r_[rises, falls] + noise), candidate, "TEST", "H1", first_signal=5_480)
    assert signal.dropna().tolist() == [-1.0]


@pytest.mark.parametrize("path", [[101], [np.nan, 101], [[101, 102]], [100, 101, 102]])
def test_an_incomplete_price_path_gives_no_signal(monkeypatch, path):
    execute = _forecasting(monkeypatch, lambda **_: {"forecast_price": path, "expected_return": 0.05})
    signal = _forecast_signal(_frame(), _candidate(horizon=2), "TEST", "H1")
    assert signal.isna().all()
    assert signal.attrs["forecast_failure"]["failure_stage"] == "forecast_execution"
    assert execute.call_count == 1


def test_a_price_forecast_is_compared_with_the_last_close(monkeypatch):
    moves = iter([0.004, 0.006, -0.004, -0.006])

    def forecast(**settings):
        return {"forecast_price": [1.0, settings["prefetched_df"]["close"].iloc[-1] * (1 + next(moves))]}

    _forecasting(monkeypatch, forecast)
    candidate = _candidate(horizon=2, params={"lookback": 30}, long_above=0.005, short_below=-0.005)
    signal = _forecast_signal(_frame(38), candidate, "TEST", "H1")
    assert signal.dropna().tolist() == [0.0, 1.0, 0.0, -1.0]


@pytest.mark.parametrize("method, params, match", [
    ("no_such_model", {"lookback": 30}, "Unknown method"),
    ("theta", {"alpha": 0.3}, "alpha"),
    ("naive", {"lookback": 0}, "positive integer"),
    ("naive", {"lookback": 2.5}, "positive integer"),
    ("sf_simpleses", {}, "Unknown method"),
])
def test_configuration_errors_come_before_any_forecast(monkeypatch, method, params, match):
    execute = _forecasting(monkeypatch, lambda **_: pytest.fail("nothing to forecast"))
    signal = _forecast_signal(_frame(), _candidate(method, params=params), "TEST", "H1")
    error = signal.attrs["forecast_failure"]
    assert error["failure_stage"] == "configuration"
    assert match in error["first_error"]["error"]
    assert error["failed_anchor_count"] == 0
    execute.assert_not_called()


@pytest.mark.parametrize("failure", [
    RuntimeError("Backend failed"),
    {"error": "Backend failed", "error_code": "backend_failure"},
    {"success": False, "error_code": "unavailable"},
    {"forecast_price": [float("nan")]},
])
def test_a_failing_model_is_reported_and_not_asked_again(monkeypatch, failure):
    def forecast(**_):
        if isinstance(failure, Exception):
            raise failure
        return failure

    execute = _forecasting(monkeypatch, forecast)
    result = _validate(Broker(_frame()), {"id": "bad", "params": {"lookback": 30}}, detail="full")
    row = result["rankings"][0]
    assert row["evaluation_status"] == "failed"
    assert row["failure_stage"] == "forecast_execution"
    assert row["first_error"]["error"]
    assert row["failed_anchor_count"] == 1
    assert row["remaining_anchors_skipped"] == row["eligible_anchor_count"] - 1 > 0
    assert result["error_code"] == "strategy_validation_no_evaluable_candidates"
    assert result["candidate_counts"]["failed"] == 1
    assert "candidate errors" in result["remediation"]
    assert execute.call_count == 1
    if isinstance(failure, dict) and "error_code" in failure:
        assert row["first_error"]["error_code"] == failure["error_code"]


def test_forecasts_look_as_far_ahead_as_a_trade_lasts(monkeypatch):
    execute = _forecasting(monkeypatch, lambda **_: {"expected_return": 0.01})
    _validate(Broker(_frame()), {"id": "auto"}, {"id": "own", "horizon": 3}, barrier={"horizon": 7})
    assert {call.kwargs["horizon"] for call in execute.call_args_list} == {3, 7}


def test_the_evaluated_bars_shrink_to_the_forecasts_that_were_made(monkeypatch):
    monkeypatch.setattr(engine, "_QUICK_FORECAST_LIMIT", 50)
    _forecasting(monkeypatch, lambda **settings: {"expected_return": 0.01 if settings["prefetched_df"].index[-1] % 2 else -0.01})
    limited = {"id": "limited", "horizon": 1, "params": {"lookback": 20}}
    result = _validate(Broker(_frame()), limited, barrier={"horizon": 1}, detail="full")
    row, = result["rankings"]
    assert row["evaluation_status"] == "complete"
    assert row["forecast_limit"] == 50
    # Each forecast is traded on the bar after it, and the last bar cannot start a trade.
    assert result["validation"]["bars_evaluated"] == 50
    assert row["signal_counts"] == {"long": 25, "short": 25, "neutral": 0}
    assert row["trades"] == 50
    assert "at most 50 forecasts" in result["warnings"][0]


def test_thresholds_that_are_never_crossed_are_explained(monkeypatch):
    _forecasting(monkeypatch, lambda **_: {"expected_return": 0.0})
    quiet = {"id": "quiet", "horizon": 1, "long_above": 0.01, "short_below": -0.01}
    result = _validate(Broker(_frame()), quiet, barrier={"horizon": 1}, detail="full")
    row, = result["rankings"]
    assert row["evaluation_status"] == "insufficient_data"
    assert row["insufficient_data_reason"] == "threshold_not_crossed"
    assert row["minimum_trades_required"] == 10
    assert (row["signal_counts"]["long"], row["signal_counts"]["short"]) == (0, 0)
    assert result["success"] is False
    assert result["error_code"] == "strategy_validation_no_evaluable_candidates"
    assert result["candidate_counts"] == {"requested": 1, "complete": 0, "insufficient_data": 1, "failed": 0}
