"""Searches in which Optuna chooses the distances."""

import warnings
from unittest.mock import patch

import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

from ._helpers import FREE, RESEARCH, bars, pair_table, walk

pytest.importorskip("optuna")
RANGE = {"tp_min": 0.2, "tp_max": 1.0, "sl_min": 0.2, "sl_max": 1.0}


def _search(**params):
    objective = params.pop("objective", "ev")
    return forecast_barrier_optimize(
        "BTCUSD", objective=objective, **RESEARCH,
        params={**FREE, **RANGE, "optimizer": "optuna", "n_trials": 12, "viable_only": False, **params},
    )


@pytest.mark.parametrize("params", [
    {}, {"sampler": "random", "pruner": "none"}, {"pruner": "hyperband"}, {"grid_style": "ratio"}, {"refine": True},
])
def test_trials_stay_within_the_range_of_the_grid(market, params):
    market(walk(1000))
    result = _search(**params)
    assert result["optuna"]["completed_trials"] == result["candidates_evaluated"] == 12
    table = pair_table(result)
    assert table.sl.between(0.199, 1.001).all()
    assert table.tp.between(0.199, 1.001).all() or params.get("grid_style") == "ratio"
    assert result["best"]["ev"] == table.ev.max()


@pytest.mark.parametrize("sampler", ["tpe", "random"])
def test_two_runs_with_the_same_seed_agree(market, sampler):
    """By default all cores took part, and the order in which they finished decided."""
    market(walk(1000))
    first, second = (_search(sampler=sampler, n_trials=30, seed=5) for _ in range(2))
    assert first["ranked_candidates"] == second["ranked_candidates"]
    other = _search(sampler=sampler, n_trials=30, seed=6)
    assert other["ranked_candidates"] != first["ranked_candidates"]


def test_the_front_of_several_goals_contains_the_best_pair(market):
    market(walk(1000))
    result = _search(optuna_pareto=True, pareto_limit=5, optuna_pareto_objectives={"ev": "maximize", "prob_loss": "minimize"})
    front = result["pareto_front"]
    assert 1 <= len(front) <= 5
    assert result["optuna"]["pareto_objectives"] == {"ev": "maximize", "prob_sl_first": "minimize"}
    assert [row["ev"] for row in front] == sorted((row["ev"] for row in front), reverse=True)
    assert result["best"]["ev"] == front[0]["ev"]


def test_a_pair_without_losses_ranks_first(market):
    market(bars([100.0 * 1.01**i for i in range(200)]))
    result = _search(objective="profit_factor", drift_mode="historical", sampler="random", n_trials=4)
    assert result["best"]["prob_sl_first"] == 0 and result["best"]["prob_tp_first"] == 1


def test_cmaes_without_its_package_explains_the_fix(market):
    market(walk())
    with patch("mtdata.forecast.barriers_optimization.find_spec", return_value=None):
        result = _search(sampler="cmaes")
    assert result["error_code"] == "missing_dependency" and "pip install cmaes" in result["error"]


def test_no_warnings_about_optuna_internals(market):
    market(walk())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _search(sampler="tpe")
    assert not [item for item in caught if "multivariate" in str(item.message).lower()]


def test_impossible_limits_end_without_a_pair(market):
    market(walk())
    result = _search(min_prob_win=0.99)
    assert result["status"] == "no_candidates" and "min_prob_win=0.99" in result["status_reason"]
