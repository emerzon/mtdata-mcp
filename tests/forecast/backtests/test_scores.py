"""How past forecasts are scored, and when a method counts as better."""

import math

import numpy as np
import pytest

from mtdata.forecast.backtest_scores import (
    BENCHMARKS,
    backtest_units,
    compare_losses,
    directional_accuracy,
    error_metric,
    forecast_errors,
    is_ranked,
    judge,
    pooled_errors,
    qlike,
    rank_methods,
    recommend,
)


def test_errors_average_the_misses_of_every_bar():
    assert forecast_errors(np.array([3.0, -4.0])) == {"mae": 3.5, "rmse": pytest.approx(math.sqrt(12.5))}
    assert forecast_errors(np.zeros(3)) == {"mae": 0.0, "rmse": 0.0}


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200, 1e308])
def test_tiny_and_huge_misses_do_not_vanish_or_overflow(scale):
    errors = forecast_errors(np.array([1.0, 0.5]) * scale)
    assert errors["mae"] / scale == pytest.approx(0.75)
    assert errors["rmse"] / scale == pytest.approx(math.sqrt(0.625))
    average, squared = pooled_errors([(1, scale, scale), (1, scale / 2, scale / 2)])
    assert average / scale == pytest.approx(0.75)
    assert squared / scale == pytest.approx(math.sqrt(0.625))


def test_every_forecast_bar_counts_the_same():
    # Three bars that miss by 1, and one bar that misses by 5.
    assert pooled_errors([(3, 1.0, 1.0), (1, 5.0, 5.0)]) == (2.0, math.sqrt(7.0))
    assert pooled_errors([(3, 0.0, 0.0)]) == (0.0, 0.0)


def test_a_volatility_forecast_that_was_too_low_costs_more():
    assert qlike(0.02, 0.02) == 0.0
    assert qlike(0.01, 0.02) == pytest.approx(4 - math.log(4) - 1)
    assert qlike(0.01, 0.02) > qlike(0.04, 0.02) > 0
    # The loss depends on the ratio, not on how much the market moves.
    assert qlike(0.01, 0.02) == pytest.approx(qlike(0.1, 0.2))


def test_hopeless_volatility_forecasts_have_a_finite_loss():
    assert qlike(0.01, 0.0) is None
    assert math.isfinite(qlike(0.0, 0.02))
    assert qlike(0.0, 0.02) == qlike(1e-200, 0.02) > 1e20


def _losses(values):
    return dict(enumerate(np.asarray(values, dtype=float)))


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_errors_are_compared_at_the_same_test_points(scale):
    own, reference = _losses(np.array([1.0, 3.0]) * scale), _losses(np.array([2.0, 4.0, 1_000.0]) * scale)
    compared = compare_losses(own, reference, root=True)
    assert compared["error_vs_benchmark_pct"] == pytest.approx(100 * (math.sqrt(10 / 20) - 1))
    # Volatility losses are averaged as they are.
    assert compare_losses(own, reference, root=False)["error_vs_benchmark_pct"] == pytest.approx(100 * (4 / 6 - 1))


def test_nothing_can_be_compared_without_common_test_points():
    assert compare_losses({1: 1.0}, {2: 1.0}, root=True) == {"error_vs_benchmark_pct": None, "p_value": None}
    # One test point has a difference, but no evidence.
    assert compare_losses({1: 1.0}, {1: 2.0}, root=True)["p_value"] is None
    assert compare_losses({1: 1.0, 2: 1.0}, {1: 0.0, 2: 0.0}, root=True)["error_vs_benchmark_pct"] is None


def _verdicts(**rows):
    comparisons = {name: dict(zip(("error_vs_benchmark_pct", "p_value"), row)) for name, row in rows.items()}
    judge(comparisons)
    return comparisons


def test_a_method_is_better_only_if_the_gain_is_real_and_worth_having():
    rows = _verdicts(clear=(-8.0, 0.001))
    assert rows["clear"] == {"error_vs_benchmark_pct": -8.0, "p_value": 0.001, "verdict": "better"}
    assert _verdicts(lucky=(-8.0, 0.2))["lucky"]["verdict"] == "no_clear_difference"
    assert _verdicts(tiny=(-0.5, 0.001))["tiny"]["verdict"] == "no_clear_difference"
    assert _verdicts(unknown=(-8.0, None))["unknown"]["verdict"] == "no_clear_difference"
    # The chance of looking so good would be close to 1, which reads like no evidence at all.
    assert _verdicts(bad=(8.0, 0.999))["bad"] == {"error_vs_benchmark_pct": 8.0, "p_value": None, "verdict": "worse"}
    assert _verdicts(unsure=(8.0, 0.7))["unsure"]["verdict"] == "no_clear_difference"


def test_many_tried_methods_need_stronger_evidence():
    assert _verdicts(one=(-5.0, 0.03))["one"]["verdict"] == "better"
    rows = _verdicts(one=(-5.0, 0.03), two=(1.0, 0.6), three=(2.0, 0.7))
    assert rows["one"]["verdict"] == "no_clear_difference"
    assert rows["one"]["p_value"] == pytest.approx(0.09)
    # That holds for bad results, too.
    assert _verdicts(one=(5.0, 0.97))["one"]["verdict"] == "worse"
    rows = _verdicts(one=(5.0, 0.97), two=(1.0, 0.6), three=(2.0, 0.7))
    assert rows["one"]["verdict"] == "no_clear_difference"


def test_equally_good_methods_are_rarely_called_better_or_worse(monkeypatch):
    # The correction for several methods starts a garbage collection every time.
    monkeypatch.setattr("gc.collect", lambda *_args: 0)
    rng = np.random.default_rng(5)
    calls = {"better": 0, "worse": 0}
    for _ in range(400):
        # Errors with fat tails, as prices have them. The methods differ only by luck.
        common = np.abs(rng.standard_t(4, 50))
        reference = _losses(common + 0.3 * np.abs(rng.standard_t(4, 50)))
        comparisons = {
            method: compare_losses(_losses(common + 0.3 * np.abs(rng.standard_t(4, 50))), reference, root=True)
            for method in "abcdefgh"
        }
        judge(comparisons)
        for verdict in calls:
            calls[verdict] += any(row["verdict"] == verdict for row in comparisons.values())
    # Of these eight methods, one was called worse in 19% of the tests.
    assert max(calls.values()) / 400 <= 0.05


def _row(method, verdict="no_clear_difference", change=-5.0, p_value=0.01):
    return {"method": method, "verdict": verdict, "error_vs_benchmark_pct": change, "p_value": p_value}


def test_the_best_method_that_beats_the_benchmark_is_recommended():
    chosen = recommend("price", [_row("lucky"), _row("theta", "better"), _row("ses", "better")], 50)
    assert chosen["method"] == "theta"
    assert chosen["beats_benchmark"] is True
    assert "5% smaller" in chosen["explanation"]
    assert "p-value 0.01" in chosen["explanation"]
    assert "p-value below 0.0001" in recommend("price", [_row("theta", "better", p_value=0.0)], 50)["explanation"]


@pytest.mark.parametrize("quantity, method", [("price", "naive"), ("return", "naive"), ("volatility", "adaptive")])
def test_without_a_better_method_the_simplest_forecast_is_recommended(quantity, method):
    chosen = recommend(quantity, [_row("theta")], 50)
    assert chosen["method"] == method == BENCHMARKS[quantity]["method"]
    assert chosen["beats_benchmark"] is False
    assert "One test point" in recommend(quantity, [_row("theta")], 1)["explanation"]


@pytest.mark.parametrize("missed, reason", [
    ({"failed_tests": 1, "num_tests": 30}, "but 1 of its 30 forecasts failed, so it is not recommended"),
    ({"failed_tests": 0, "num_tests": 30}, "but some of its forecasts ended early, so it is not recommended"),
])
def test_a_better_method_that_missed_test_points_is_mentioned_but_not_recommended(missed, reason):
    """The answer said that no method was better, while the table called one of them better."""
    partial = {**_row("drift", "better", change=-62.6), "status": "partial", **missed}
    chosen = recommend("price", [{**_row("ses"), "status": "complete"}, partial], 30)
    assert (chosen["method"], chosen["beats_benchmark"]) == ("naive", False)
    assert chosen["explanation"].startswith(f"The errors of drift were 62.6% smaller than those of the benchmark, {reason}")
    complete = {**_row("theta", "better", change=-3.0), "status": "complete"}
    assert recommend("price", [complete, partial], 30)["method"] == "theta"


def test_direction_accuracy_shows_how_little_a_few_calls_prove():
    few = directional_accuracy([True] * 4 + [False])
    assert few["avg_directional_accuracy"] == 0.8
    assert few["directional_calls_made"] == 5
    # Four of five right calls are still possible for a coin.
    assert few["directional_accuracy_low_95"] == pytest.approx(0.3755, abs=1e-4)
    assert few["directional_accuracy_high_95"] == pytest.approx(0.9638, abs=1e-4)
    assert directional_accuracy([True] * 400 + [False] * 100)["directional_accuracy_low_95"] > 0.75
    assert directional_accuracy([]) == {"directional_calls_made": 0}


def test_methods_that_missed_test_points_come_last():
    results = {
        "partial": {"status": "partial", "avg_rmse": 0.1},
        "large": {"status": "complete", "avg_rmse": 3.0},
        "failed": {"status": "failed"},
        "small": {"status": "complete", "avg_rmse": 2.0},
        "no_loss": {"status": "complete", "avg_rmse": None},
    }
    assert rank_methods(results, "avg_rmse") == ["small", "large", "partial", "failed", "no_loss"]
    assert [name for name, row in results.items() if is_ranked(row, "avg_rmse")] == ["large", "small"]


def test_units_follow_the_quantity():
    assert backtest_units("price")["avg_rmse"] == "price"
    assert backtest_units("return")["avg_mae"] == "log_return"
    assert backtest_units("volatility")["avg_rmse"] == "return_fraction"
    assert backtest_units("volatility")[error_metric("volatility")] == "dimensionless"
    assert error_metric("price") == error_metric("return") == "avg_rmse"
