import math

import pytest

from mtdata.forecast import tune


def _score(monkeypatch, method, metric="avg_rmse", **envelope):
    result = {**envelope, "results": {"theta": {"success": True, **method}}}
    monkeypatch.setattr(tune, "_forecast_backtest", lambda **kw: result)
    return tune._eval_candidate(
        symbol="S", timeframe="H1", method="theta", horizon=2, steps=5, spacing=2,
        candidate_params={}, metric=metric, mode="min",
    )


@pytest.mark.parametrize("invalid", [
    {"successful_tests": 0}, {"num_tests": False}, {"failed_tests": "bad"},
    {"successful_tests": 1.5, "num_tests": 1.5}, {"successful_tests": 2**53 + 1, "num_tests": 2**53},
    {"status": "cancelled"}, {"error": "no usable anchors"},
])
def test_tuning_rejects_bad_coverage_even_with_a_finite_metric(monkeypatch, invalid):
    score, result = _score(monkeypatch, {"avg_rmse": 0.01, **invalid})
    assert score == math.inf
    assert result["error_code"] == "incomplete_anchor_coverage"


def test_failed_backtest_envelope_cannot_supply_fitness(monkeypatch):
    assert _score(monkeypatch, {"avg_rmse": 0.01}, success=False)[0] == math.inf
    assert _score(monkeypatch, {"avg_rmse": 0.01})[0] == 0.01


@pytest.mark.parametrize("metric, value", [
    ("avg_rmse", -1), ("avg_mae", False), ("avg_directional_accuracy", 1.1),
    ("win_rate", True), ("max_drawdown", -0.1), ("win_rate", -1),
])
def test_impossible_metrics_cannot_win_a_search(monkeypatch, metric, value):
    assert _score(monkeypatch, {metric: value, "trades_observed": 30}, metric)[0] == math.inf


@pytest.mark.parametrize("invalid", [
    {"trades_observed": 30.5}, {"trades_observed": True}, {"metrics_available": False},
    {"metrics_reliability": "unknown"},
])
def test_trading_fitness_requires_verifiable_samples(monkeypatch, invalid):
    method = {"sharpe_ratio": 3., "trades_observed": 30, **invalid}
    assert _score(monkeypatch, method, "sharpe_ratio")[0] == math.inf
    assert not tune._has_trading_fitness_metrics(method)


def test_single_trading_metric_does_not_require_unrelated_composite_fields(monkeypatch):
    method = {"metrics": {"calmar_ratio": 1.5, "trades_observed": 30}}
    assert _score(monkeypatch, method, "calmar_ratio")[0] == 1.5
