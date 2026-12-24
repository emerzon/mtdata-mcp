"""Scores under other assumptions, and checks of the chosen pair on past bars."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.barrier_robustness import (
    add_neighborhood_score,
    add_scenario_scores,
    boundary_check,
)
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.monte_carlo import simulate_bootstrap_mc

from ._helpers import FREE, RESEARCH, SIMULATORS, climb, pair_table, walk

COARSE = {**FREE, "viable_only": False, "tp_steps": 2, "sl_steps": 2}


def _search(**request):
    params = {**COARSE, **request.pop("params", {})}
    return forecast_barrier_optimize("BTCUSD", params=params, **{**RESEARCH, **request})


def test_boundary_corner_probes_only_outward_and_skips_fixed_axes():
    flags, probes = boundary_check({"tp": 2, "sl": 1}, [(1, 1), (2, 1), (2, 2)], 0.25)
    assert flags["tp_at_upper_bound"] and flags["sl_at_lower_bound"]
    assert probes == [(2, 0.75), (2.5, 1), (2.5, 0.75)]
    assert not boundary_check({"tp": 1, "sl": 2}, [(1, 2)], 0.2)[0]["at_boundary"]


def test_a_losing_scenario_is_not_dropped_but_a_missing_trend_only_counts_in_the_average():
    pair = pd.DataFrame([{"tp": 1.0, "sl": 1.0, "ev": 0.5, "ev_se": 0.1}])
    cases = pd.DataFrame([{"base": 0.5, "shock": 0.2, "zero_drift": -0.4}])
    row = add_scenario_scores(pair, cases, penalty=1).iloc[0]
    assert row["worst_case_ev"] == 0.2  # without a trend, every pair loses its costs
    assert row["robust_ev"] == pytest.approx(0.1 - np.std([0.5, 0.2, -0.4]))
    assert row["ev_lower_bound"] == pytest.approx(0.5 - 1.96 * 0.1)
    losing = add_scenario_scores(pair, cases.assign(shock=-0.3), penalty=0).iloc[0]
    assert losing["worst_case_ev"] == -0.3


def test_a_strong_trend_can_pass_the_worst_case(market):
    """With the case of no trend among them, its best possible value was minus the costs."""
    market(climb())
    result = _search(objective="worst_case_ev", params={"viable_only": True})
    assert result["status"] == "ok"
    assert result["best"]["worst_case_ev"] == min(
        value for name, value in result["best"]["scenario_ev"].items() if name != "zero_drift"
    ) > 0


def test_ranking_includes_the_stressed_cases(market):
    market(walk(1000, seed=2, growth=2e-4))
    result = _search(objective="worst_case_ev", params={"tp_steps": 3, "sl_steps": 3, "spread_bps": 1})
    worst = [
        min(value for name, value in row["scenario_ev"].items() if name != "zero_drift")
        for row in result["ranked_candidates"]
    ]
    assert worst == sorted(worst, reverse=True)
    cases = result["best"]["scenario_ev"]
    assert cases["zero_drift"] == pytest.approx(-0.01)
    assert cases["double_cost"] == pytest.approx(cases["base"] - 0.01)
    assert "window_500" in cases and "high_volatility" in cases


def test_a_pair_that_only_fails_the_stressed_cases_says_so(market):
    market(walk(1500, seed=1, growth=4e-4))
    result = _search(objective="robust_ev", params={"robust_penalty": 20})
    assert result["best"]["ev"] > 0 > result["best"]["robust_ev"]
    assert result["recommendation"] == "avoid"
    assert "robust_ev is -" in result["status_reason"] and "does not survive" in result["status_reason"]


def test_robust_objectives_need_one_model_that_can_be_stressed(market):
    market(walk())
    for method in ("heston", "auto", "ensemble"):
        assert "Robust objectives require" in _search(method=method, objective="robust_ev")["error"]


def test_drift_stress_scales_the_trend_in_use(market):
    market(climb())
    result = _search(horizon=6, params={"drift_shrinkage": 0.5, "enable_drift_stress": True})
    cases = {case["multiplier"]: case for case in result["checks"]["drift_stress"]}
    assert cases.keys() == {0, 0.5, 1, 1.5}
    assert cases[1]["trend_pct_per_bar"] == pytest.approx(0.1) == result["trend"]["used_pct_per_bar"]
    assert cases[0]["ev"] == pytest.approx(0, abs=1e-9) and cases[1]["ev"] == pytest.approx(result["best"]["ev"])
    assert cases[0]["prob_no_hit"] == pytest.approx(1)


@pytest.mark.parametrize("method", ["mc_gbm_bb", "heston"])
def test_checks_run_only_if_they_are_asked_for(market, method):
    market(walk(600, candles=True))
    simulated = {} if method == "mc_gbm_bb" else {"n_sims": 100}
    for flag, block in (
        ("enable_oos_validation", "walk_forward_oos"), ("enable_drift_stress", "drift_stress"),
        ("enable_sensitivity_analysis", "sensitivity_analysis"),
    ):
        assert set(_search(method=method, params={flag: True, "oos_folds": 2, **simulated})["checks"]) == {block}
    assert "checks" not in _search(method=method, params=simulated)


def test_sensitivity_moves_one_level_at_a_time(market):
    market(walk(1000, growth=2e-4))
    result = _search(params={"enable_sensitivity_analysis": True})
    rows = result["checks"]["sensitivity_analysis"]
    best = result["best"]
    assert [row["sl"] for row in rows["tp"]] == pytest.approx([best["sl"]] * 5)
    assert [row["tp"] / best["tp"] for row in rows["tp"]] == pytest.approx([0.8, 0.9, 1, 1.1, 1.2], abs=1e-3)
    assert rows["sl"][2]["ev"] == pytest.approx(best["ev"])


def test_the_robust_profile_runs_every_check(market):
    market(climb(1000))
    result = _search(params={"search_profile": "robust"})
    assert result["objective"] == "robust_ev"
    assert [window["bars"] for window in result["stability"]["windows"]] == [100, 250, 500]
    assert set(result["checks"]) == {"drift_stress", "sensitivity_analysis", "walk_forward_oos"}
    assert result["checks"]["walk_forward_oos"]["folds_completed"] > 0
    assert result["constraints_applied"] == {"max_prob_no_hit": 0.3, "min_prob_resolve": 0.7}
    assert "better_beyond" in result["boundary_analysis"] or not result["boundary_analysis"]["at_boundary"]


def test_a_better_pair_beyond_the_range_is_named(market):
    market(climb())
    # With a steady climb, a farther target always earns more.
    result = _search(params={"tp_min": 0.2, "tp_max": 0.4, "sl_min": 1, "sl_max": 2, "boundary_expansion": 0.2})
    check = result["boundary_analysis"]
    assert check["tp_at_upper_bound"] and check["better_beyond"]
    assert check["tp"] == pytest.approx(0.48, abs=0.005)
    # A probe that is merely as good is no improvement.
    tied = _search(objective="min_loss_prob", params={
        "tp_min": 0.2, "tp_max": 0.4, "sl_min": 1, "sl_max": 2, "boundary_expansion": 0.2, "drift_mode": "historical",
    })["boundary_analysis"]
    assert tied.get("better_beyond") is False


def _rising(market, objective, *, tick=0.0001, **params):
    """A market in which wide pairs pay their costs and narrow ones do not."""
    frame = walk(1500, seed=1, growth=4e-4)
    market(frame, bid=100.0, ask=100.0, tick=tick)
    return _search(as_of=None, objective=objective, params={
        "spread_bps": 8, "min_barrier_multiplier": 0, "tp_steps": 5, "sl_steps": 5, "boundary_expansion": 0.3, **params,
    })


def test_a_losing_pair_inside_the_range_is_not_better_beyond_it(market):
    """By the chance to win, the nearest target ranks first. It was named as better than the chosen pair and outside."""
    result = _rising(market, "prob_tp_first")
    assert result["ranked_candidates"][0]["ev"] < 0 < result["best"]["ev"]
    check = result["boundary_analysis"]
    assert check["better_beyond"] and check["tp"] == result["best"]["tp"]
    assert check["sl"] > result["search_config"]["sl_range"][1] * 1.2


def test_finer_steps_are_taken_around_the_chosen_pair(market):
    """They were taken around the first pair of the ranking, here one that does not pay its costs."""
    coarse, fine = (_rising(market, "prob_resolve", refine=refine)["best"] for refine in (False, True))
    assert coarse["viable"] and fine["viable"]
    assert fine["prob_resolve"] > coarse["prob_resolve"] + 0.02


def test_the_edge_of_the_range_is_noticed_with_coarse_ticks_as_well(market):
    # The farthest stop of 1.08 is rounded to 1.
    result = _rising(market, "ev", tick=0.2)
    assert result["best"]["sl"] == 1.0 and result["boundary_analysis"]["sl_at_upper_bound"]


def test_finer_steps_are_judged_together_with_the_first_ones(market):
    """Pairs next to the best one only had each other as neighbors, and a single one no neighbor to be marked down by."""
    result = _rising(market, "stability_adjusted_ev", refine=True)
    table = pair_table(result)
    assert len(table) == result["candidates_evaluated"] > 25
    again = add_neighborhood_score(table, penalty=1)
    np.testing.assert_allclose(table["stability_adjusted_ev"], again["stability_adjusted_ev"])


class TestPastBars:
    CHECK = {"enable_oos_validation": True, "tp_steps": 3, "sl_steps": 3}

    def _report(self, market, frame, horizon=8, **params):
        market(frame)
        return _search(horizon=horizon, params={**self.CHECK, "oos_folds": 3, **params})["checks"]["walk_forward_oos"]

    def test_the_choice_ignores_what_happened_later(self, market):
        frame = walk(600, candles=True)
        choices = []
        for shift in (1.0, 1.02):
            changed = frame.copy()
            # Only bars after the last entry move; the final close stays.
            changed.iloc[-8:-1, 1:] *= shift
            fold = self._report(market, changed)["folds"][-1]
            assert fold["entry_index"] == len(frame) - 9
            choices.append((fold["tp"], fold["sl"], fold["expected_ev"]))
        assert choices[0] == choices[1]

    def test_a_short_history_never_reuses_a_future_bar(self, market):
        folds = self._report(market, climb(80), horizon=10, oos_folds=5)["folds"]
        entries = [fold["entry_index"] for fold in folds]
        assert len(entries) == 2 and entries[-1] == 69 and entries[1] - entries[0] >= 10

    def test_results_come_from_the_bars_that_followed(self, market):
        frame = climb(500, candles=True)
        frame.loc[frame.index[-1], "low"] *= 0.97  # the last bar reaches every stop
        report = self._report(market, frame, horizon=6, drift_mode="historical", tp_min=1.5, tp_max=1.6, sl_min=0.5, sl_max=0.8)
        assert report["folds_completed"] == 3
        last = report["folds"][-1]
        assert last["path_basis"] == "historical_ohlc"
        assert last["realized_outcome"] == "sl" and last["realized_ev"] == pytest.approx(-last["sl"], abs=1e-3)
        # The others are closed at the horizon, six bars later.
        assert report["folds"][0]["realized_outcome"] == "timeout"
        assert report["folds"][0]["realized_ev"] == pytest.approx(100 * np.expm1(6 * 0.002))

    def test_a_trade_with_an_unknown_order_does_not_count(self, market):
        """It counted as one that loses its costs, although the option promises to leave it out."""
        frame = climb(500, candles=True)
        frame.loc[frame.index[-8], ["high", "low"]] *= [1.2, 0.8]  # the first bar after the last entry reaches every level
        careful, neutral = (self._report(market, frame, same_bar_policy=policy) for policy in ("sl_first", "neutral"))
        assert careful["folds"][-1]["realized_outcome"] == "sl" and careful["folds_completed"] == 3
        last = neutral["folds"][-1]
        assert (last["realized_outcome"], last["realized_ev"], neutral["folds_completed"]) == ("tie", None, 2)
        assert neutral["mean_realized_ev"] == pytest.approx(np.mean([fold["realized_ev"] for fold in neutral["folds"][:-1]]))

    def test_the_pairs_are_chosen_like_the_one_in_the_answer(self, market):
        """The check traded the first pair of the ranking, also if the search would have passed it over."""
        frame = walk(1500, seed=1, growth=4e-4, candles=True)
        last = float(frame.close.iloc[-1])
        market(frame, bid=last, ask=last)
        result = _search(as_of=None, objective="prob_tp_first", params={
            **self.CHECK, "spread_bps": 8, "min_barrier_multiplier": 0, "tp_steps": 5,
        })
        assert result["ranked_candidates"][0]["ev"] < 0 < result["best"]["ev"]
        assert all(fold["expected_ev"] > 0 for fold in result["checks"]["walk_forward_oos"]["folds"])

    def test_bars_without_candles_are_checked_at_closes(self, market):
        assert self._report(market, walk())["folds"][0]["path_basis"] == "historical_close_only"

    def test_losses_on_past_bars_block_a_review(self, market):
        frame = climb(1000, step=0.0004, candles=True)
        noise = np.random.default_rng(1).normal(0, 0.0004, 1000)
        for name in ("open", "high", "low", "close"):
            frame[name] *= np.exp(np.cumsum(noise))
        fall = np.r_[np.ones(950), np.exp(-0.004 * np.arange(1, 51))]
        frame[["open", "high", "low", "close"]] = frame[["open", "high", "low", "close"]].mul(fall, axis=0)
        market(frame)
        result = _search(params={**self.CHECK, "oos_holdout_bars": 50, "oos_folds": 4, "viable_only": True})
        assert result["checks"]["walk_forward_oos"]["mean_realized_ev"] < 0
        assert result["status"] == "ok" and result["recommendation"] == "avoid"
        assert "On past bars" in result["status_reason"]

    def test_the_bars_that_chose_the_model_cannot_check_it(self, market):
        market(walk())
        result = _search(method="auto", params={"selection_mode": "walk_forward", "enable_oos_validation": True})
        assert "Leave out enable_oos_validation" in result["error"]


def test_a_simulated_model_is_simulated_again_for_each_window(market):
    market(walk(600))
    with patch(f"{SIMULATORS}.simulate_bootstrap_mc", wraps=simulate_bootstrap_mc) as simulate:
        _search(method="bootstrap", objective="robust_ev", params={"n_sims": 50, "calibration_windows": [100, 200]})
    lengths = [len(call.args[0]) for call in simulate.call_args_list]
    assert lengths == [600, 100, 200, 100, 200]
