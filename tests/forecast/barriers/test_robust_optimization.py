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
    def test_ranking_includes_stressed_paths(self):
        result = forecast_barrier_optimize(
            "BTCUSD", objective="worst_case_ev", viable_only=False, as_of="2025-01-01",
            params={"seed": 32, "n_sims": 100, "tp_steps": 3, "sl_steps": 3, "boundary_expansion": 0.1},
        )
        best = result["best"]
        assert best["worst_case_ev"] == max(min(r["scenario_ev"].values()) for r in result["results"])
        assert "window_250" in best["scenario_ev"]
