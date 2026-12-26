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
    # The first forecasts use the history that there is, if it has at least 50 bars. They lie 13 bars apart, because with
    # 12 they would all start at the same two hours of the day.
    assert bars == [min(1_000, 50 + 13 * number) for number in range(len(bars))]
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
    signal = _forecast_signal(_frame(47), candidate, "TEST", "H1")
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


def test_a_wrong_history_length_is_explained_for_a_period_too():
    """With a start, no bars were asked for before it, and the loader refused that with a message about its own count."""
    result = _validate(Broker(_frame()), {"id": "bad", "method": "naive", "params": {"lookback": 0}}, start="2024-01-02")
    assert result["error_code"] == "strategy_validation_no_evaluable_candidates"
    assert result["rankings"][0]["error_code"] == "invalid_forecast_configuration"
    assert result["warnings"] == ["Candidate bad failed: lookback must be a positive integer"]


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


def _by_turns(**settings):
    """Long after an odd bar, short after an even one."""
    return {"expected_return": 0.01 if settings["prefetched_df"].index[-1] % 2 else -0.01}


@pytest.mark.parametrize("method, params, most", [
    ("theta", {}, 500), ("ensemble", {}, 500), ("ensemble", {"methods": "theta,ses"}, 500),
    # Weights from recent errors take six more forecasts of each method, and arima is not quick.
    ("ensemble", {"mode": "rmse_weighted"}, 200), ("ensemble", {"methods": "theta,arima"}, 200), ("arima", {}, 200),
    ("sarima", {}, 50), ("ensemble", {"methods": "theta,sarima"}, 50),
])
def test_forecasts_are_spread_over_all_bars_and_fewer_if_they_take_long(monkeypatch, method, params, most):
    execute = _forecasting(monkeypatch, _by_turns)
    signal = _forecast_signal(_frame(3_000), _candidate(method, params=params), "TEST", "H1", first_signal=100)
    made = signal.dropna().index
    assert most // 2 < execute.call_count == len(made) <= most
    # The first and the last bar that can be traded.
    assert (made[0], made[-1]) == (100, pytest.approx(2_998, abs=signal.attrs["spacing"]))


def test_a_forecast_candidate_leaves_the_period_as_it_was_asked_for(monkeypatch):
    """All rules were once tested on the last bars only, for which the forecasts sufficed."""
    monkeypatch.setitem(engine._FORECAST_LIMITS, "quick", 50)
    _forecasting(monkeypatch, _by_turns)
    broker = Broker(_frame(1_200))
    cross = {"id": "cross", "type": "builtin_strategy", "strategy": "sma_cross", "method": None}
    forecasts = {"id": "forecasts", "horizon": 1, "params": {"lookback": 20}}
    for period, first, bars in (({"lookback": 1_000}, "2024-01-09T08:00:00Z", 1_000), ({"start": "2024-01-20"}, "2024-01-20T00:00:00Z", 744)):
        result = _validate(broker, forecasts, cross, barrier={"horizon": 1}, detail="full", **period)
        assert (result["validation"]["evaluation_start"], result["validation"]["bars_evaluated"]) == (first, bars)
        assert "warnings" not in result
        row = next(row for row in result["rankings"] if row["id"] == "forecasts")
        spacing = row["effective_parameters"]["spacing"]
        assert row["trades"] == sum(row["signal_counts"].values()) == pytest.approx(bars / spacing, abs=1)


@pytest.mark.parametrize("method, cleaned", [("chronos2", True), ("naive", False)])
def test_graphics_memory_is_released_after_large_models(monkeypatch, method, cleaned):
    _forecasting(monkeypatch, _by_turns)
    monkeypatch.setattr("mtdata.forecast.gpu_runtime._pytorch_is_built_for_a_gpu", lambda: True)
    released = Mock()
    monkeypatch.setattr("mtdata.forecast.gpu_runtime.cleanup_forecast_gpu_runtime", released)
    assert _validate(Broker(_frame()), {"id": "large", "method": method}, barrier={"horizon": 5})["success"] is True
    assert released.called is cleaned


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
