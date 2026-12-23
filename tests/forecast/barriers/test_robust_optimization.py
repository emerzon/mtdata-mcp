from unittest.mock import patch

import numpy as np
import pandas as pd

from mtdata.forecast.barrier_robustness import boundary_check, score_scenarios
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

from ._helpers import _BarrierTestBase


def test_boundary_corner_probes_only_outward_and_skips_fixed_axes():
    flags, probes = boundary_check({"tp": 2, "sl": 1}, [(1, 1), (2, 1), (2, 2)], 0.25)
    assert flags["tp_at_upper_bound"] and flags["sl_at_lower_bound"]
    assert probes == [(2, 0.75), (2.5, 1), (2.5, 0.75)]
    assert not boundary_check({"tp": 1, "sl": 2}, [(1, 2)], 0.2)[0]["at_boundary"]


def test_losing_stress_is_not_dropped():
    row = {"tp": 1, "sl": 1, "ev": 0.5, "ev_se": 0.1}
    score_scenarios([row], {"shock": [{**row, "ev": -0.3}]}, penalty=1, extra_cost=0.2, objective="worst_case_ev")
    assert row["worst_case_ev"] == -0.3
    assert row["robust_ev"] < 0
    assert not row["robust_viable"]


class TestRobustGrid(_BarrierTestBase):
    def test_seed_replay_keeps_the_fixed_loser_when_every_pair_fails_reselection(self):
        self._set_flat_history(100)

        def simulate(prices, *, n_sims, horizon, seed, **kwargs):
            return {"price_paths": np.full((n_sims, horizon), 103 if seed == 42 else 97)}

        with patch("mtdata.forecast.barriers_optimization._simulate_gbm_mc", side_effect=simulate):
            result = forecast_barrier_optimize(
                "BTCUSD", horizon=2, method="mc_gbm", as_of="2025-01-01", min_prob_win=0.5,
                params={"seed": 42, "n_sims": 100, "tp_steps": 2, "sl_steps": 2,
                        "statistical_robustness": True, "target_ci_width": 0.2},
            )
        stats = result["statistical_robustness"]
        assert result["post_selection_holdout_ev"] < 0
        assert stats["cross_seed_stability"]["selection_stability"]["seeds_with_selection"] == 0
        assert "post_selection_ev_negative" in result["assessment"]["flags"]

    def test_short_holdout_never_reuses_a_future_bar(self):
        self._set_barrier_history(pd.DataFrame({"close": np.exp(np.arange(80) * 0.002)}))
        result = forecast_barrier_optimize(
            "BTCUSD", horizon=10, as_of="2025-01-01", viable_only=False,
            params={"seed": 11, "n_sims": 100, "tp_steps": 2, "sl_steps": 2,
                    "statistical_robustness": True, "enable_oos_validation": True,
                    "target_ci_width": 0.2, "oos_folds": 5},
        )
        walk = result["statistical_robustness"]["walk_forward_oos"]
        entries = [f["entry_index"] for f in walk["folds"]]
        assert len(entries) == 2 and entries[-1] == 69
        assert entries[1] - entries[0] >= 10

    def test_tied_boundary_probe_is_not_an_improvement(self):
        self._set_barrier_history(pd.DataFrame({"close": np.exp(np.arange(500) * 0.002)}))
        result = forecast_barrier_optimize(
            "BTCUSD", objective="prob_tp_first", as_of="2025-01-01",
            params={"boundary_expansion": 0.15, "n_sims": 100, "tp_steps": 2, "sl_steps": 2},
        )
        check = result["boundary_analysis"]
        assert check["viable_probes"] > 0
        assert check["boundary_sensitive"] is False
        assert check["tp_shift"] == check["sl_shift"] == 0

    def test_stress_uses_calibrated_drift_and_keeps_low_resolution_scenarios(self):
        self._set_barrier_history(pd.DataFrame({"close": np.exp(np.arange(500) * 0.002)}))
        result = forecast_barrier_optimize(
            "BTCUSD", horizon=6, as_of="2025-01-01", viable_only=False, min_prob_win=0.5,
            params={"seed": 32, "n_sims": 100, "tp_steps": 2, "sl_steps": 2,
                    "drift_mode": "shrunk", "drift_shrinkage": 0.5,
                    "statistical_robustness": True, "target_ci_width": 0.2},
        )
        stress = result["statistical_robustness"]["drift_stress"]
        self.assertAlmostEqual(stress["baseline_drift_per_bar"], 0.001)
        assert stress["scenarios"][0]["multiplier"] == 0
        assert stress["scenarios"][0]["prob_no_hit"] == 1

    def test_robust_profile_runs_window_and_holdout_checks(self):
        self._set_barrier_history(pd.DataFrame({"close": np.exp(np.arange(500) * 0.002)}))
        result = forecast_barrier_optimize(
            "BTCUSD", search_profile="robust", viable_only=False, as_of="2025-01-01",
            params={"tp_steps": 2, "sl_steps": 2, "seed": 42, "n_sims": 100, "target_ci_width": 0.2},
        )
        assert result["objective"] == "robust_ev"
        assert result["stability"]["windows_tested"] == 3
        assert result["statistical_robustness"]["walk_forward_oos"]["folds_completed"] > 0
        convergence = result["statistical_robustness"]["convergence_diagnostic"]
        assert convergence["objective"] == "ev"
        assert convergence["ranking_objective"] == "robust_ev"

    def test_holdout_loss_is_not_filtered_by_win_rate(self):
        prices = np.exp(np.arange(500) * 0.002)
        prices[-1] *= 0.97
        self._set_barrier_history(pd.DataFrame({"close": prices}))
        result = forecast_barrier_optimize(
            "BTCUSD", horizon=6, as_of="2025-01-01", viable_only=False, min_prob_win=0.5,
            params={"seed": 32, "n_sims": 100, "tp_steps": 2, "sl_steps": 2,
                    "tp_min": 1.1, "tp_max": 1.15, "sl_min": 0.5, "sl_max": 0.8, "drift_mode": "historical",
                    "statistical_robustness": True, "enable_oos_validation": True,
                    "target_ci_width": 0.2, "oos_folds": 2},
        )
        walk = result["statistical_robustness"]["walk_forward_oos"]
        assert walk["folds_completed"] == 2
        assert walk["folds"][-1]["realized_outcome"] == "sl"

    def test_ranking_includes_stressed_paths(self):
        result = forecast_barrier_optimize(
            "BTCUSD", objective="worst_case_ev", viable_only=False, as_of="2025-01-01",
            params={"seed": 32, "n_sims": 100, "tp_steps": 3, "sl_steps": 3, "boundary_expansion": 0.1},
        )
        best = result["best"]
        assert best["worst_case_ev"] == max(min(r["scenario_ev"].values()) for r in result["results"])
        assert "window_250" in best["scenario_ev"]
