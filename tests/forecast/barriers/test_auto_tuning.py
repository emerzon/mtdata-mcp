"""Defaults must fit the symbol, timeframe and horizon without manual settings."""

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.barrier_bridge import bridge_mode
from mtdata.forecast.barrier_calibration import path_inputs, with_drift
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import (
    forecast_barrier_closed_form,
    forecast_barrier_hit_probabilities,
)
from mtdata.forecast.barriers_shared import run_barrier_method_simulations

from ._helpers import _BARRIER_OPT_ROOT, _BarrierTestBase

RESEARCH = {"as_of": "2025-01-01"}
START = 1_700_006_400  # midnight UTC


def _prices(returns):
    return 100 * np.exp(np.cumsum(np.r_[0.0, returns]))


def _calibrate(returns, times=None, horizon=12, timeframe="H1", **params):
    return path_inputs("mc_gbm_bb", params, _prices(returns), "BTCUSD", timeframe, times, horizon=horizon)


def _average_sigma(scale, times=None, **params):
    """Average over independent histories, so no single draw decides the test."""
    draws = (np.random.default_rng(seed).normal(0, scale) for seed in range(20))
    return np.mean([_calibrate(returns, times, **params)["sigma"] for returns in draws])


def test_default_volatility_follows_recent_bars():
    scale = np.r_[np.full(1500, 0.001), np.full(400, 0.003)]
    assert _average_sigma(scale) == pytest.approx(0.003, rel=0.05)
    assert _average_sigma(scale, volatility_mode="historical") < 0.002


@pytest.mark.parametrize("last_hour, expected", [(11, 0.004), (23, 0.001)])
def test_default_volatility_anticipates_the_time_of_day(last_hour, expected):
    times = START + 3600 * np.arange(24 * 60 + last_hour + 1)
    scale = np.where((times[1:] % 86_400) // 3600 >= 12, 0.004, 0.001)
    assert _average_sigma(scale, times) == pytest.approx(expected, rel=0.25)
    # Without usable times it can only average over the whole day.
    all_day = _average_sigma(scale)
    assert abs(all_day / expected - 1) > 0.35
    assert _average_sigma(scale, times[1:]) == all_day


@pytest.mark.parametrize("method", ["mc_gbm", "mc_gbm_bb", "hmm_mc", "garch", "heston", "jump_diffusion", "bootstrap"])
def test_every_simulator_keeps_a_quarter_of_the_trend(method):
    returns = np.random.default_rng(1).normal(0.001, 0.002, 500)
    prices = _prices(returns)
    trend = math.log(np.exp(returns).mean())

    def simulate(params):
        inputs = path_inputs(method, params, prices, "BTCUSD", "H1", horizon=12)
        return inputs, run_barrier_method_simulations(
            method, prices, horizon=12, n_sims=2000, seed=3, params=params, path_inputs=inputs,
        )[0]["price_paths"] / prices[-1]

    for params, growth in (({}, trend / 4), ({"drift_mode": "zero"}, 0.0)):
        inputs, paths = simulate(params)
        assert inputs["price_drift"] == pytest.approx(growth)
        np.testing.assert_allclose(paths.mean(axis=0), np.exp(growth * np.arange(1, 13)))
    inputs, paths = simulate({"drift_mode": "historical"})
    assert inputs["mu"] == pytest.approx(returns.mean())
    assert np.log(paths[:, -1]).mean() / 12 == pytest.approx(returns.mean(), rel=0.1)


def test_only_gbm_takes_its_volatility_from_outside():
    with pytest.raises(ValueError, match="mc_gbm"):
        path_inputs("heston", {"volatility_mode": "ewma"}, _prices(np.full(50, 0.001)), "BTCUSD", "H1")


def test_tilting_a_history_changes_only_its_drift():
    prices = _prices(np.random.default_rng(5).normal(0.001, 0.002, 300))
    before, after = np.diff(np.log(prices)), np.diff(np.log(with_drift(prices, -0.0004)))
    assert with_drift(prices, -0.0004)[-1] == prices[-1]
    assert after.mean() == pytest.approx(-0.0004)
    np.testing.assert_allclose(after - after.mean(), before - before.mean(), atol=1e-12)


def test_one_extreme_bar_moves_the_default_less_than_ewma():
    calm = np.random.default_rng(4).normal(0, 0.001, 1000)
    shocked = calm.copy()
    shocked[-5] = 0.05
    change = {
        mode: _calibrate(shocked, volatility_mode=mode)["sigma"] / _calibrate(calm, volatility_mode=mode)["sigma"]
        for mode in ("adaptive", "ewma")
    }
    assert 1 < change["adaptive"] < 2 < change["ewma"]


def test_flat_history_stays_flat():
    assert _calibrate(np.zeros(100))["sigma"] == pytest.approx(1e-12)


def test_joint_bridge_is_used_where_order_matters():
    assert bridge_mode({}) == "adaptive"


class TestAutomaticGrid(_BarrierTestBase):
    def _optimize(self, **request):
        params = {"seed": 1, "n_sims": 100, **request.pop("params", {})}
        return forecast_barrier_optimize(
            "BTCUSD", horizon=12, viable_only=False, top_k=200, params=params, **RESEARCH, **request,
        )

    def _set_volatility(self, sigma, bars=1500):
        returns = np.random.default_rng(6).normal(0, sigma, bars)
        times = START + 3600.0 * np.arange(bars + 1)
        self._set_barrier_history(pd.DataFrame({"time": times, "close": _prices(returns)}))
        return path_inputs("mc_gbm_bb", {}, _prices(returns), "BTCUSD", "H1", times, horizon=12)["sigma"]

    def test_levels_scale_with_expected_movement(self):
        for true_sigma in (0.0004, 0.01):
            expected_move = self._set_volatility(true_sigma) * math.sqrt(12) * 100
            config = self._optimize()["search_config"]
            self.assertEqual(config["grid_style"], "volatility")
            self.assertEqual(config["vol_window"], "adaptive")
            np.testing.assert_allclose(np.array(config["tp_range"]) / expected_move, [0.5, 2.0], rtol=1e-3)
            np.testing.assert_allclose(np.array(config["sl_range"]) / expected_move, [0.4, 1.6], rtol=1e-3)

    def test_supplied_bounds_select_the_fixed_grid(self):
        self._set_volatility(0.002)
        for bounds in ({"tp_min": 0.7}, {"params": {"sl_max": 1.1}}):
            self.assertEqual(self._optimize(**bounds)["search_config"]["grid_style"], "fixed")
        explicit = self._optimize(grid_style="volatility", tp_min=0.7)
        self.assertEqual(explicit["search_config"]["grid_style"], "volatility")

    def test_every_mode_searches_the_same_prices(self):
        self._set_volatility(0.002)
        for floor in ({}, {"vol_floor_pct": 0.6}, {"vol_floor_ticks": 5000}):
            grids = {}
            for mode in ("pct", "ticks", "pips"):
                rows = self._optimize(mode=mode, grid_style="volatility", params=floor)["grid"]
                grids[mode] = sorted((round(row["tp_price"], 3), round(row["sl_price"], 3)) for row in rows)
            self.assertEqual(len(grids["pct"]), 63)
            np.testing.assert_allclose(grids["pct"], grids["ticks"], atol=2e-3)
            np.testing.assert_allclose(grids["pct"], grids["pips"], atol=2e-3)

    def test_requested_step_counts_apply(self):
        self._set_volatility(0.002)
        result = self._optimize(grid_style="volatility", params={"tp_steps": 3, "sl_steps": 2})
        self.assertEqual(len(result["grid"]), 6)

    def test_a_coarse_tick_never_lists_the_same_trade_twice(self):
        self._set_volatility(0.002)
        optuna = {"optimizer": "optuna", "n_trials": 20}
        with patch(f"{_BARRIER_OPT_ROOT}._get_tick_size", return_value=0.2):  # like a $5 stock quoted in cents
            for request in (
                {"refine": True}, {"method": "ensemble"}, {"params": optuna},
                {"params": {**optuna, "optuna_pareto": True}},
            ):
                with self.subTest(**request):
                    result = self._optimize(**request)
                    listed = [(row["tp_price"], row["sl_price"]) for row in result.get("pareto_front") or result["grid"]]
                    self.assertGreater(len(listed), 2)
                    self.assertEqual(len(listed), len(set(listed)))
            # The grid only sets Optuna's search range, so refinement may still try its pairs.
            refined = self._optimize(refine=True, params={**optuna, "n_trials": 2})
            self.assertGreater(refined["candidates_evaluated"], 2)

    def test_ensemble_members_search_the_single_model_grid(self):
        self._set_volatility(0.002)
        for method in ("mc_gbm", "ensemble"):
            result = self._optimize(method=method, search_profile="long", refine=False)
            config = result["search_config"]
            self.assertEqual((config["tp_steps"], config["sl_steps"]), (18, 20))
            self.assertEqual(result["candidates_evaluated"], 18 * 20)

    def test_ensemble_says_that_it_does_not_refine(self):
        self._set_volatility(0.002)
        result = self._optimize(method="ensemble", refine=True)
        self.assertFalse(result["compute_profile"]["refine"])
        self.assertTrue(any("refine" in warning for warning in result["warnings"]))

    def test_diagnostics_count_every_evaluated_pair(self):
        self._set_volatility(0.002)
        result = self._optimize(params={"min_ev": 1e9}, output_mode="full")
        self.assertEqual(result["candidates_evaluated"], 63)
        self.assertEqual(result["diagnostics"]["candidate_counts"]["candidates_evaluated"], 63)

    def test_no_level_is_narrower_than_twice_the_costs(self):
        self._set_volatility(0.0002)
        config = self._optimize(params={"spread_bps": 5})["search_config"]
        self.assertGreaterEqual(min(config["tp_range"][0], config["sl_range"][0]), 0.1)


class TestAutomaticMethod(_BarrierTestBase):
    TOOLS = (
        (forecast_barrier_hit_probabilities, {"tp_pct": 1, "sl_pct": 1}),
        (forecast_barrier_optimize, {"viable_only": False}),
    )

    def _run(self, tool, extra, **params):
        return tool("BTCUSD", horizon=12, method="auto", params={"n_sims": 100, "seed": 1, **params}, **extra, **RESEARCH)

    def test_jumpy_history_still_uses_the_most_accurate_simulator(self):
        returns = np.random.default_rng(7).standard_t(3, 600) * 0.004
        self._set_barrier_history(pd.DataFrame({"close": _prices(returns)}))
        for tool, extra in self.TOOLS:
            result = self._run(tool, extra)
            self.assertEqual(result["method_used"], "mc_gbm_bb")
            self.assertIn("historical tests", result["auto_reason"])

    def test_accepts_only_settings_its_models_use(self):
        for tool, extra in self.TOOLS:
            self.assertEqual(self._run(tool, extra, drift_mode="zero")["calibration"]["per_bar"]["price_drift"], 0)
            self.assertEqual(self._run(tool, extra, n_states=3)["error_code"], "unknown_parameter")

    def test_ensemble_averages_the_two_best_models(self):
        result = forecast_barrier_optimize(
            "BTCUSD", horizon=12, method="ensemble", viable_only=False, params={"n_sims": 100, "seed": 1}, **RESEARCH,
        )
        self.assertEqual(result["ensemble"]["methods"], ["mc_gbm_bb", "heston"])

    def test_every_model_reports_the_drift_it_was_stressed_from(self):
        for method in ("heston", "mc_gbm_bb"):
            result = forecast_barrier_optimize(
                "BTCUSD", horizon=12, method=method, viable_only=False, **RESEARCH,
                params={"n_sims": 100, "seed": 1, "enable_drift_stress": True},
            )
            drift = result["calibration"]["per_bar"]["price_drift"]
            stress = result["statistical_robustness"]["drift_stress"]
            self.assertAlmostEqual(drift, stress["historical_drift_per_bar"] / 4)
            self.assertEqual(stress["baseline_drift_per_bar"], drift)
            self.assertTrue(result["compute_profile"]["statistical_robustness"]["drift_stress_enabled"])


class TestClosedForm(_BarrierTestBase):
    def test_uses_the_same_estimates_as_the_simulation(self):
        single = forecast_barrier_closed_form("BTCUSD", horizon=12, barrier=1.2, **RESEARCH)
        simulated = forecast_barrier_hit_probabilities(
            "BTCUSD", horizon=12, tp_pct=1, sl_pct=1, params={"n_sims": 50}, **RESEARCH,
        )["calibration"]["per_bar"]
        bars = single["bars_per_year"]
        self.assertAlmostEqual(single["sigma_annual"], simulated["sigma"] * math.sqrt(bars))
        self.assertAlmostEqual(single["log_drift_annual"], simulated["mu"] * bars)
        # More volatility must not turn into a trend of its own.
        wild = forecast_barrier_closed_form("BTCUSD", horizon=12, barrier=1.2, sigma=2.0, **RESEARCH)
        self.assertAlmostEqual(wild["mu_annual"], single["mu_annual"])

    def test_filters_do_not_move_the_current_price(self):
        self.df.loc[self.df.index[-1], "close"] = 1.3
        last = float(self.df["close"].iloc[-1])
        result = forecast_barrier_closed_form(
            "BTCUSD", horizon=12, barrier=1.4, **RESEARCH,
            denoise={"method": "ema", "params": {"alpha": 0.05}, "keep_original": False},
        )
        self.assertEqual(result["denoise_status"], "applied")
        self.assertEqual(result["last_price"], last)
