"""Scores, checks and rankings must describe trades that could really happen."""

import itertools
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import barriers_optimization as optimizer
from mtdata.forecast.barrier_outcomes import (
    barrier_path_payoffs,
    evaluate_barrier_path_outcomes,
    kelly_fractions,
)
from mtdata.forecast.barrier_sample import score_sample
from mtdata.forecast.barriers_optimization import (
    _BarrierBridgeInputs,
    _BarrierEvaluationContext,
    _objective_path_contributions,
    _observed_pair_result,
    _score_candidate_paths,
    forecast_barrier_optimize,
)

from ._helpers import _BARRIER_OPT_ROOT, _BarrierTestBase

RESEARCH = {"as_of": "2025-01-01", "viable_only": False}


def _coin_flip_paths(steps: int = 8) -> np.ndarray:
    """All equally likely paths of a fair walk: every exit rule earns exactly nothing."""
    return 100.0 + np.cumsum(list(itertools.product((-1.0, 1.0), repeat=steps)), axis=1)


def _random_walk(bars: int = 600, seed: int = 3, ohlc: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, bars)))
    frame = pd.DataFrame({"time": 1_700_000_000.0 + 3600 * np.arange(bars), "close": close})
    if ohlc:
        opening = np.r_[close[0], close[:-1]]
        reach = close * 0.0015 * rng.random((2, bars))
        frame["open"] = opening
        frame["high"] = np.maximum(opening, close) + reach[0]
        frame["low"] = np.minimum(opening, close) - reach[1]
    return frame


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize(("tp", "sl"), [(0.5, 2.5), (2.5, 0.5), (1.5, 1.5), (3.5, 1.5)])
def test_exits_seen_at_closes_keep_a_fair_game_fair(direction, tp, sl):
    paths = _coin_flip_paths()
    side = 1 if direction == "long" else -1
    outcomes = evaluate_barrier_path_outcomes(
        paths, tp_trigger=100 + side * tp, sl_trigger=100 - side * sl, direction=direction,
    )

    def ev(**fills):
        return barrier_path_payoffs(
            paths, outcomes, entry_price=100, reward=tp, risk=sl, direction=direction, mode="pct",
            tick_size=None, cost_per_trade=0, same_bar_policy="sl_first", **fills,
        ).gross.mean()

    assert ev(fill_at_close=True) == pytest.approx(0, abs=1e-12)
    if sl < tp:
        assert ev() > 0.05  # filling at the level invents this profit


def test_kelly_counts_a_target_smaller_than_costs_as_a_loss():
    assert kelly_fractions(0.97, 0.03, mean_win=0.01, mean_loss=1.0, cost=0.02) == (-1.0, -1.0)
    kelly, per_resolved = kelly_fractions(0.5, 0.3, mean_win=1.0, mean_loss=1.0)
    assert (kelly, per_resolved) == pytest.approx((0.2, 0.25))


@pytest.mark.parametrize("objective", [
    "ev", "ev_cond", "ev_per_bar", "edge", "prob_tp_first", "prob_resolve", "min_loss_prob",
    "kelly", "kelly_cond", "profit_factor", "utility",
])
@pytest.mark.parametrize("policy", ["sl_first", "tp_first", "neutral"])
def test_precision_check_measures_the_reported_metric(objective, policy):
    rng = np.random.default_rng(5)
    paths = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, (400, 6)), axis=1))
    context = _BarrierEvaluationContext(
        mode_val="pct", dir_long=True, last_price=100.0, tick_size=0.01, rr_min_val=None, rr_max_val=None,
        has_trading_costs=True, ev_deduct_cost=0.03, cost_per_trade=0.03, min_prob_win_val=None,
        max_prob_no_hit_val=None, min_prob_resolve_val=None, max_median_time_val=None,
        same_bar_policy=policy, fill_at_close=True,
    )
    bridge = _BarrierBridgeInputs(enabled=False, sigma=0.0, log_paths=None, uniform_tp=None, uniform_sl=None)
    scored = _score_candidate_paths(0.8, 0.6, paths, context=context, bridge_inputs=bridge)
    row, _ = optimizer._evaluate_barrier_candidate(0.8, 0.6, paths, context=context, bridge_inputs=bridge)
    values, _ = _objective_path_contributions(scored, objective, context=context)
    assert values.mean() == pytest.approx(row["prob_loss" if objective == "min_loss_prob" else objective])

    lossless = replace(scored, payoffs=replace(scored.payoffs, net=np.abs(scored.payoffs.net) + 1))
    if objective == "profit_factor":
        assert _objective_path_contributions(lossless, objective, context=context) is None


class TestOptimizerScoring(_BarrierTestBase):
    def _optimize(self, **request):
        request = {**RESEARCH, "horizon": 6, "method": "mc_gbm_bb", "top_k": 100, **request}
        request["params"] = {"seed": 4, "n_sims": 600, **request.get("params", {})}
        return forecast_barrier_optimize("BTCUSD", **request)

    def test_close_only_search_finds_no_edge_in_a_fair_walk(self):
        self._set_flat_history(100.0)
        grid = dict(tp_min=0.5, tp_max=3.5, tp_steps=4, sl_min=0.5, sl_max=3.5, sl_steps=4)
        with patch(f"{_BARRIER_OPT_ROOT}._simulate_gbm_mc", return_value={"price_paths": _coin_flip_paths()}):
            result = self._optimize(method="mc_gbm", horizon=8, params={"n_sims": 256}, **grid)
        self.assertEqual(result["exit_fill_basis"], "crossing_close")
        self.assertEqual(len(result["grid"]), 16)
        for row in result["grid"]:
            self.assertAlmostEqual(row["ev"], 0.0, places=10)

    def test_bridge_search_fills_at_the_level(self):
        self._set_barrier_history(_random_walk())
        self.assertEqual(self._optimize()["exit_fill_basis"], "barrier_level")
        conservative = self._optimize(params={"gap_aware_stops": True})
        self.assertEqual(conservative["exit_fill_basis"], "stops_at_adverse_crossing")

    def test_payoffs_use_the_tradable_tick(self):
        self._set_flat_history(1.0)
        with patch(f"{_BARRIER_OPT_ROOT}._simulate_gbm_mc", return_value={"price_paths": np.full((100, 6), 1.01)}):
            best = self._optimize(
                method="mc_gbm", tp_min=0.126, tp_max=0.126, tp_steps=1, sl_min=0.5, sl_max=0.5, sl_steps=1,
                params={"gap_aware_stops": True},
            )["best"]
        self.assertAlmostEqual(best["tp_price"], 1.0013)
        self.assertAlmostEqual(best["tp_effective"], 0.13)
        self.assertAlmostEqual(best["ev"], 0.13)

    def test_each_level_is_detected_once(self):
        self._set_barrier_history(_random_walk())
        detect = optimizer._brownian_bridge_hits
        with patch(f"{_BARRIER_OPT_ROOT}._brownian_bridge_hits", side_effect=detect) as detector:
            result = self._optimize(
                tp_min=0.4, tp_max=1.0, tp_steps=5, sl_min=0.4, sl_max=1.0, sl_steps=6,
                params={"bridge_mode": "independent"},
            )
        self.assertEqual(len(result["grid"]), 30)
        self.assertEqual(detector.call_count, 11)

    def test_requested_checks_run_without_the_full_robustness_set(self):
        self._set_barrier_history(_random_walk(ohlc=True))
        for flag, block in (
            ("enable_oos_validation", "walk_forward_oos"),
            ("enable_drift_stress", "drift_stress"),
            ("enable_bootstrap", "bootstrap_uncertainty"),
            ("enable_power_analysis", "power_analysis"),
        ):
            with self.subTest(flag):
                result = self._optimize(params={flag: True, "oos_folds": 2, "n_bootstrap": 20})
                self.assertIn(block, result["statistical_robustness"])
                self.assertNotIn("cross_seed_stability", result["statistical_robustness"])
        self.assertNotIn("statistical_robustness", self._optimize())

    def test_bootstrap_interval_describes_the_reported_kelly(self):
        self._set_barrier_history(_random_walk())
        result = self._optimize(method="mc_gbm", params={"enable_bootstrap": True, "n_bootstrap": 60})
        for metric in ("ev", "kelly", "kelly_cond", "ev_cond"):
            spread = result["statistical_robustness"]["bootstrap_uncertainty"][metric]
            self.assertLess(abs(spread["mean"] - result["best"][metric]), max(spread["std"], 1e-9), metric)

    def test_post_selection_estimate_averages_every_holdout_seed(self):
        self._set_barrier_history(_random_walk())
        result = self._optimize(params={"n_seeds_stability": 4})
        stats = result["statistical_robustness"]
        holdout = stats["post_selection_evaluation"]
        self.assertEqual(len(holdout["seeds"]), 4)
        self.assertAlmostEqual(holdout["metrics"]["ev"], stats["cross_seed_stability"]["metrics"]["ev"]["mean"])

    def test_precision_verdict_does_not_depend_on_the_unit(self):
        self._set_barrier_history(_random_walk())
        last = self.mock_fetch_history_opt.return_value["close"].iloc[-1]
        checks = []
        for mode, objective, scale in (
            ("pct", "ev", 1.0), ("ticks", "ev", last / 100 / 0.0001), ("pct", "ev_per_bar", 1.0),
        ):
            result = self._optimize(
                mode=mode, objective=objective, tp_steps=1, sl_steps=1, params={"enable_convergence_check": True},
                tp_min=0.8 * scale, tp_max=0.8 * scale, sl_min=0.6 * scale, sl_max=0.6 * scale,
            )
            check = result["statistical_robustness"]["convergence_diagnostic"]
            checks.append((check["converged"], check["ci_half_width"] / check["threshold"]))
        for converged, relative_width in checks[1:]:
            self.assertEqual(converged, checks[0][0])
            self.assertAlmostEqual(relative_width, checks[0][1], delta=0.05 * checks[0][1])

    def test_cmaes_without_its_package_explains_the_fix(self):
        self._set_barrier_history(_random_walk())
        with patch(f"{_BARRIER_OPT_ROOT}.find_spec", return_value=None):
            result = self._optimize(params={"optimizer": "optuna", "sampler": "cmaes", "n_trials": 3})
        self.assertEqual(result["error_code"], "missing_dependency")
        self.assertIn("pip install cmaes", result["error"])

    def test_optuna_accepts_repeated_pairs_without_losses(self):
        self._set_flat_history(1.0)
        with patch(f"{_BARRIER_OPT_ROOT}._simulate_gbm_mc", return_value={"price_paths": np.full((100, 6), 1.01)}):
            result = self._optimize(
                method="mc_gbm", objective="profit_factor", tp_min=0.5, tp_max=0.5, sl_min=0.5, sl_max=0.5,
                params={"optimizer": "optuna", "sampler": "random", "n_trials": 4},
            )
        self.assertNotIn("error", result)
        self.assertEqual(result["best"]["prob_tp_first"], 1.0)


class TestVolatilityIsNotProfit(_BarrierTestBase):
    """A price that is not expected to change offers no profit, however volatile it is."""

    def setUp(self):
        super().setUp()
        scale = np.r_[np.full(1440, 0.024), np.full(60, 0.06)]  # volatility rose recently
        returns = np.random.default_rng(3).normal(0, scale)
        returns -= np.log(np.exp(returns).mean())
        self._set_barrier_history(pd.DataFrame({"close": 100 * np.exp(np.cumsum(np.r_[0.0, returns]))}))

    def _optimize(self, direction, **request):
        params = {"seed": 1, "n_sims": 4000, **request.pop("params", {})}
        return forecast_barrier_optimize(
            "BTCUSD", timeframe="D1", horizon=12, direction=direction, viable_only=False,
            as_of="2025-01-01", params=params, **request,
        )

    def test_no_simulator_claims_one(self):
        for method in ("mc_gbm_bb", "mc_gbm", "hmm_mc", "garch", "heston", "jump_diffusion", "bootstrap"):
            for direction in ("long", "short"):
                with self.subTest(method=method, direction=direction):
                    grid = self._optimize(direction, method=method, top_k=200)["grid"]
                    self.assertLess(abs(np.mean([row["ev"] for row in grid])), 0.15)

    def test_stress_without_a_trend_favors_neither_direction(self):
        for direction in ("long", "short"):
            result = self._optimize(
                direction, method="mc_gbm_bb", objective="robust_ev", tp_min=20, tp_max=20, sl_min=20, sl_max=20,
                params={"mu": 1.0, "enable_drift_stress": True, "drift_stress_multipliers": [0]},
            )
            scenarios = result["best"]["scenario_ev"]
            stress = result["statistical_robustness"]["drift_stress"]["scenarios"][0]
            self.assertGreater(abs(scenarios["base"]), 1)
            self.assertLess(abs(scenarios["zero_drift"]), 0.15)
            self.assertLess(abs(stress["ev"]), 0.15)
            self.assertEqual(stress["drift_per_bar"], 0)

    def test_stress_with_more_volatility_adds_no_trend(self):
        for direction in ("long", "short"):
            result = self._optimize(
                direction, method="mc_gbm_bb", objective="robust_ev", tp_min=20, tp_max=20, sl_min=20, sl_max=20,
            )
            self.assertLess(abs(result["best"]["scenario_ev"]["high_volatility"]), 0.15)


class TestWalkForward(_BarrierTestBase):
    PARAMS = {"seed": 2, "n_sims": 300, "enable_oos_validation": True, "oos_folds": 3,
              "tp_steps": 3, "sl_steps": 3}

    def _folds(self, frame, **request):
        self._set_barrier_history(frame)
        result = forecast_barrier_optimize("BTCUSD", horizon=8, params=dict(self.PARAMS), **RESEARCH, **request)
        report = result["statistical_robustness"]["walk_forward_oos"]
        self.assertEqual(report["folds_completed"], 3)
        return report

    def test_results_come_from_raw_bars_even_when_the_model_sees_filtered_ones(self):
        frame = _random_walk(ohlc=True)
        report = self._folds(
            frame.copy(), denoise={"method": "ema", "params": {"alpha": 0.05}, "keep_original": False},
        )
        self.assertEqual(report["path_basis"], "historical_ohlc")
        context = _BarrierEvaluationContext(
            mode_val="pct", dir_long=True, last_price=float(frame["close"].iloc[-1]), tick_size=0.0001,
            rr_min_val=None, rr_max_val=None, has_trading_costs=False, ev_deduct_cost=0.0, cost_per_trade=0.0,
            min_prob_win_val=None, max_prob_no_hit_val=None, min_prob_resolve_val=None, max_median_time_val=None,
        )
        for fold in report["folds"]:
            expected = _observed_pair_result(
                frame, fold["entry_index"], 8, (fold["tp"], fold["sl"]), context=context,
            )
            self.assertEqual(fold["realized_outcome"], expected["realized_outcome"])
            self.assertAlmostEqual(fold["realized_ev"], expected["realized_ev"])

    def test_choices_ignore_what_happened_later(self):
        frame = _random_walk(ohlc=True)
        choices = []
        for shift in (1.0, 1.02):
            changed = frame.copy()
            # Only bars after the last entry move; the final close stays.
            changed.iloc[-8:-1, 1:] *= shift
            fold = self._folds(changed)["folds"][-1]
            self.assertEqual(fold["entry_index"], len(frame) - 9)
            choices.append((fold["tp"], fold["sl"], fold["selection_objective"]))
        self.assertEqual(choices[0], choices[1])


class TestEnsembleConsistency(_BarrierTestBase):
    PARAMS = {"ensemble_methods": ["mc_gbm", "mc_gbm_bb"], "seed": 2, "n_sims": 200, "tp_steps": 2, "sl_steps": 2}

    def test_members_share_one_quote_while_the_market_moves(self):
        self._set_barrier_history(_random_walk())
        last = float(self.mock_fetch_history_opt.return_value["close"].iloc[-1])
        quotes = ((last + 0.0001 * tick, "live_tick_ask") for tick in itertools.count())
        with patch(f"{_BARRIER_OPT_ROOT}._get_live_reference_price", side_effect=quotes) as getter, \
             patch(f"{_BARRIER_OPT_ROOT}._history_freshness_context", return_value={"history_policy_ok": True}), \
             patch(f"{_BARRIER_OPT_ROOT}._live_reference_time_context",
                   return_value={"reference_usable_for_live": True, "reference_price_stale": False}):
            result = forecast_barrier_optimize(
                "BTCUSD", method="ensemble", viable_only=False, params=dict(self.PARAMS),
            )
        self.assertNotIn("error", result)
        self.assertEqual(getter.call_count, 1)

    def test_concise_in_params_is_accepted(self):
        self._set_barrier_history(_random_walk())
        result = forecast_barrier_optimize(
            "BTCUSD", method="ensemble", params={**self.PARAMS, "concise": True}, **RESEARCH,
        )
        self.assertNotIn("error", result)

    def test_filters_are_applied_once(self):
        frame = _random_walk()
        denoise = {"method": "ema", "params": {"alpha": 0.2}, "keep_original": False}
        seen = {}
        simulate = optimizer._simulate_gbm_mc
        for method in ("mc_gbm", "ensemble"):
            self._set_barrier_history(frame.copy())
            with patch(f"{_BARRIER_OPT_ROOT}._simulate_gbm_mc", side_effect=simulate) as simulator:
                params = dict(self.PARAMS) if method == "ensemble" else {"seed": 2, "n_sims": 200}
                result = forecast_barrier_optimize("BTCUSD", method=method, params=params, denoise=denoise, **RESEARCH)
            self.assertNotIn("error", result)
            seen[method] = simulator.call_args_list[0].args[0]
        np.testing.assert_allclose(seen["ensemble"], seen["mc_gbm"])


def test_fixed_pair_scoring_is_fair_without_a_bridge():
    paths = _coin_flip_paths()
    with patch("mtdata.forecast.barrier_sample.run_barrier_method_simulations", return_value=[{"price_paths": paths}]):
        values = score_sample(
            np.full(50, 100.0), method="bootstrap", params={}, symbol="BTCUSD", timeframe="H1", anchor=100.0,
            tp=102.5, sl=99.5, horizon=8, seed=1, n_sims=256, same_bar_policy="sl_first",
        )
    assert values["gross_ev_pct"] == pytest.approx(0, abs=1e-12)
