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
