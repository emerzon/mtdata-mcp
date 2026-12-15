import pytest

from mtdata.core.report.utils import (
    has_complete_forecast_backtest_coverage,
    pick_best_forecast_method,
)
from mtdata.core.report_templates.basic import _complete_backtest_ranking


@pytest.mark.parametrize("invalid", [
    {"failed_tests": float("nan")}, {"successful_tests": float("inf")},
    {"successful_tests": 1.5}, {"successful_tests": True}, {"successful_tests": 0},
    {"num_tests": None}, {"num_tests": -1}, {"status": "error"}, {"error": "missing anchors"},
    {"num_tests": 2**53, "successful_tests": 2**53 + 1},
])
def test_malformed_coverage_is_not_legacy_missing_coverage(invalid):
    bad = {"success": True, "avg_rmse": 0.01, **invalid}
    good = {"success": True, "avg_rmse": 0.1}
    assert not has_complete_forecast_backtest_coverage(bad)
    results = {"bad": bad, "good": good}
    assert pick_best_forecast_method({"results": results}) == ("good", good)
    assert _complete_backtest_ranking(results)[1] == ["bad"]


@pytest.mark.parametrize("rmse", [None, -0.01, float("inf"), float("-inf"), "nan", False, "broken"])
def test_invalid_rmse_never_ranks_even_as_the_only_candidate(rmse):
    results = {"bad": {"success": True, "avg_rmse": rmse}}
    assert pick_best_forecast_method({"results": results}) is None
    assert _complete_backtest_ranking(results) == ([], ["bad"])


@pytest.mark.parametrize("accuracy", [1.1, -0.1, float("inf"), True, float("nan")])
def test_unobserved_directional_accuracy_cannot_win_a_tie_or_meet_a_threshold(accuracy):
    invalid = {"success": True, "avg_rmse": 1.0, "avg_directional_accuracy": accuracy}
    valid = {"success": True, "avg_rmse": 1.01, "avg_directional_accuracy": 0.0}
    results = {"invalid": invalid, "valid": valid}
    assert pick_best_forecast_method({"results": results}) == ("valid", valid)
    assert pick_best_forecast_method({"results": results}, min_directional_accuracy=0.6) is None
    ranking, _ = _complete_backtest_ranking(results)
    assert ranking[0]["avg_directional_accuracy"] is None
