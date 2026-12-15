import json
import math

import pytest

from mtdata.forecast import tune
from mtdata.forecast.optimize import composite_fitness_score
from mtdata.forecast.requests import ForecastOptimizeHintsRequest


@pytest.mark.parametrize("weights", [
    {}, {"win_rate": 0}, {"unknown": 1}, {"win_rate": False}, {"win_rate": True},
    {"avg_return": 2, "win_rate": -.1}, {"avg_return": math.inf}, {"avg_return": math.nan},
])
def test_bad_weights_rejected_before_starting_any_search(weights):
    with pytest.raises(ValueError, match="fitness_weights"):
        ForecastOptimizeHintsRequest(symbol="S", fitness_metric="composite", fitness_weights=weights)
    with pytest.raises(ValueError, match="fitness_weights"):
        tune.genetic_search_optimize_hints(symbol="S", fitness_metric="composite", fitness_weights=weights)


def test_single_metric_cannot_ignore_composite_weights():
    with pytest.raises(ValueError, match="fitness_metric='composite'"):
        ForecastOptimizeHintsRequest(symbol="S", fitness_weights={"avg_rmse": 1})


def test_weighted_inverse_rmse_respects_relative_weights_without_overflow():
    metrics = {"avg_rmse": 1., "win_rate": .7}
    assert composite_fitness_score(metrics, weights={"avg_rmse": 1}) == .5
    for scale in (1e308, 1e-310):
        assert composite_fitness_score(metrics, weights={"avg_rmse": scale, "win_rate": scale}) == pytest.approx(.6)


@pytest.mark.parametrize("metric,weight,value", [
    ("max_drawdown", "inverse_max_drawdown", None), ("max_drawdown", "inverse_max_drawdown", -1.),
    ("max_drawdown", "inverse_max_drawdown", False), ("win_rate", "win_rate", 2.),
    ("sharpe_ratio", "sharpe_ratio", True), ("avg_return_per_trade", "avg_return", True),
])
def test_invalid_composite_components_get_no_credit(metric, weight, value):
    assert composite_fitness_score({metric: value}, weights={weight: 1}) == 0.


def _hint_search(monkeypatch, metrics, **kwargs):
    monkeypatch.setattr(tune, "_forecast_backtest", lambda **kw: {
        "results": {"theta": {"success": True, "avg_rmse": .25, "metrics": metrics}},
    })
    return tune.genetic_search_optimize_hints(
        symbol="S", timeframes=["H1"], methods=["theta"], population=2, generations=1, steps=30,
        fitness_metric="composite", **kwargs,
    )


def test_custom_composite_cannot_use_unrelated_metrics_as_evidence(monkeypatch):
    result = _hint_search(monkeypatch, {"trades_observed": 40, "win_rate": .8},
                          fitness_weights={"inverse_max_drawdown": 1., "win_rate": 0.})
    hint = result["hints"][0]
    assert hint["fitness_comparable"] is False
    assert hint["missing_fitness_metrics"] == ["max_drawdown"]
    assert hint["forecast_accuracy_score"] == pytest.approx(.8)
    row = result["history_tail"][0]
    assert row["fallback_candidates"] == 2 and row["comparable_candidates"] == 0
    assert row["best_fitness_score"] is row["avg_fitness_score"] is None


def test_explicit_error_only_weight_never_claims_trading_evidence(monkeypatch):
    result = _hint_search(monkeypatch, {}, fitness_weights={"avg_rmse": 1.})
    hint = result["hints"][0]
    assert hint["fitness_source"] == "forecast_error_composite"
    assert hint["fitness_score"] == pytest.approx(.8)
    assert "sample_warning" not in hint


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


@pytest.mark.parametrize("hints", [True, False])
@pytest.mark.parametrize("crossover, mutation", [(0., 0.), (1., 0.), (1., 1.)])
def test_genetic_offspring_stay_within_their_method_space(monkeypatch, hints, crossover, mutation):
    candidates = []

    def evaluate(**kwargs):
        candidates.append(kwargs["candidate_params"])
        return 0.2, {}

    monkeypatch.setattr(tune, "_eval_candidate", evaluate)
    spaces = {
        method: {key: {"type": "categorical", "choices": [value]} for key in ("window", method)}
        for method, value in (("alpha", 10), ("beta", 99))
    }
    options = dict(symbol="S", methods=list(spaces), horizon=2, steps=4, spacing=2, population=10,
                   generations=6, seed=8, crossover_rate=crossover, mutation_rate=mutation, metric="avg_rmse")
    if hints:
        options["fitness_metric"] = options.pop("metric")
        tune.genetic_search_optimize_hints(
            **options, timeframes=["H1"], search_space={"_method_spaces": spaces},
        )
    else:
        tune.genetic_search_forecast_params(**options, timeframe="H1", method=None, search_space=spaces)
    assert {row["method"] for row in candidates} == set(spaces)
    for row in candidates:
        method = row["method"]
        value = 10 if method == "alpha" else 99
        assert row == {"method": method, "window": value, method: value}


def test_genetic_history_displays_true_metric_direction_and_no_failure_sentinels(monkeypatch):
    scores = iter([-0.75, math.inf])
    monkeypatch.setattr(tune, "_eval_candidate", lambda **kw: (next(scores), {}))
    result = tune.genetic_search_forecast_params(
        symbol="S", timeframe="H1", method="theta", horizon=2, steps=5, spacing=2,
        metric="avg_directional_accuracy", mode="max", population=2, generations=1, search_space={},
    )
    assert result["best_score"] == 0.75
    assert [row["score"] for row in result["history_tail"]] == [0.75, None]
    json.dumps(result, allow_nan=False)


def test_hint_history_averages_only_measured_scores(monkeypatch):
    scores = iter([0.75, math.inf])
    monkeypatch.setattr(tune, "_eval_candidate", lambda **kw: (next(scores), {}))
    result = tune.genetic_search_optimize_hints(
        symbol="S", methods=["theta"], fitness_metric="avg_rmse", population=2, generations=1,
    )
    row = result["history_tail"][0]
    assert row["avg_score"] == row["best_score"] == 0.75
    assert row["failed_candidates"] == row["scored_candidates"] == 1
    json.dumps(result, allow_nan=False)


def test_hint_history_excludes_noncomparable_fallbacks_from_average(monkeypatch):
    samples = iter([30, 1])
    monkeypatch.setattr(tune, "_forecast_backtest", lambda **kw: {
        "results": {"theta": {
            "success": True, "avg_rmse": .2, "win_rate": .6, "trades_observed": next(samples),
        }},
    })
    result = tune.genetic_search_optimize_hints(
        symbol="S", methods=["theta"], fitness_metric="composite", fitness_weights={"win_rate": 1},
        population=2, generations=1,
    )
    row = result["history_tail"][0]
    assert row["fallback_candidates"] == row["comparable_candidates"] == 1
    assert row["avg_fitness_score"] == row["best_fitness_score"] == pytest.approx(.6)


def test_hint_history_reports_maximized_metric_in_its_original_units(monkeypatch):
    scores = iter([-.8, -.6])
    monkeypatch.setattr(tune, "_eval_candidate", lambda **kw: (next(scores), {}))
    result = tune.genetic_search_optimize_hints(
        symbol="S", methods=["theta"], fitness_metric="avg_directional_accuracy", population=2, generations=1,
    )
    row = result["history_tail"][0]
    assert result["search_summary"]["history_score_direction"] == "higher_is_better"
    assert row["best_score"] == result["hints"][0]["fitness_score"] == .8
    assert row["avg_score"] == pytest.approx(.7)


@pytest.mark.parametrize("cutoff,completed", [(5, 0), (6, 1), (7, 1), (8, 2)])
def test_timeout_counts_only_whole_generations_and_only_when_work_remains(monkeypatch, cutoff, completed):
    evaluations = 0

    def evaluate(**kwargs):
        nonlocal evaluations
        evaluations += 1
        return .25, {}

    monkeypatch.setattr(tune, "_eval_candidate", evaluate)
    monkeypatch.setattr(tune.time, "monotonic", lambda: float(evaluations))
    result = tune.genetic_search_optimize_hints(
        symbol="S", methods=["theta"], population=4, generations=2,
        fitness_metric="avg_rmse", max_search_time_seconds=cutoff,
    )
    assert result["search_summary"]["evaluations_planned"] == 8
    assert result["evaluations_completed"] == cutoff
    assert result["partial"] is (cutoff < 8)
    assert result["search_summary"]["generations_completed"] == completed
    assert result["history_tail"][-1]["complete"] is (cutoff % 2 == 0)


def test_top_hints_include_candidates_that_did_not_survive_elitism(monkeypatch):
    evaluated = []

    def evaluate(**kwargs):
        evaluated.append(kwargs["candidate_params"]["window"])
        return float(len(evaluated)), {}

    monkeypatch.setattr(tune, "_eval_candidate", evaluate)
    result = tune.genetic_search_optimize_hints(
        symbol="S", methods=["theta"], timeframes=["H1"], population=6, generations=2, top_n=4,
        fitness_metric="avg_rmse", seed=12, mutation_rate=1,
        search_space={"_method_spaces": {"theta": {"window": {"type": "int", "min": 1, "max": 1000}}}},
    )
    assert [row["fitness_score"] for row in result["hints"]] == [1., 2., 3., 4.]
    assert [row["method_params"]["window"] for row in result["hints"]] == evaluated[:4]
