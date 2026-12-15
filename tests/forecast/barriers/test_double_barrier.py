import math

import numpy as np
import pytest

from mtdata.forecast.barrier_analytic import double_barrier_gbm
from mtdata.forecast.barrier_bridge import joint_hits, uses_joint
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import _BarrierTestBase


def test_symmetric_survival_matches_spectral_solution():
    # Absorbing heat equation on (-1, 1), evaluated at the origin.
    for sigma in (0.15, 0.7, 2.5, 12):
        p = double_barrier_gbm(1, math.e, 1 / math.e, mu=0, sigma=sigma, horizon=1)
        survival = 4 / math.pi * sum(
            (-1)**j / (2*j+1) * math.exp(-((2*j+1) * sigma * math.pi)**2 / 8) for j in range(100)
        )
        assert p["prob_no_hit"] == pytest.approx(survival, abs=1e-12)
        assert p["prob_tp_first"] == pytest.approx(p["prob_sl_first"])


def test_drift_sign_and_extreme_parameters():
    p = double_barrier_gbm(1, math.e, 1 / math.e, mu=0.7, sigma=1, horizon=1)
    assert p["prob_tp_first"] / p["prob_sl_first"] == pytest.approx(math.exp(1.4))
    for sigma in (0, 1e-12, 0.1, 20):
        short = double_barrier_gbm(100, 99, 102, mu=-1e6, sigma=sigma, horizon=12)
        assert short["prob_tp_first"] == pytest.approx(1)
        assert sum(short.values()) == pytest.approx(1)


def test_joint_bridge_orders_opposite_crossing_before_an_outside_close():
    logs = np.tile([0, 0.35], (1000, 1))
    up, down = joint_hits(logs, math.exp(0.3), math.exp(-0.3), 1, np.arange(1000)[:, None] / 1000)
    assert (up ^ down).all()
    assert 0.35 < down.mean() < 0.5
    assert not uses_joint("adaptive", 102, 98, 0.001)


class TestJointBridge(_BarrierTestBase):
    def test_tight_asymmetric_pair_against_analytic(self):
        args = dict(symbol="BTCUSD", as_of="2025-01-01", horizon=2, direction="short",
                    method="mc_gbm_bb", params={"seed": 15, "n_sims": 20000, "bridge_mode": "adaptive",
                                               "sigma": 0.3, "drift_mode": "zero"})
        for out in (forecast_barrier_hit_probabilities(**args, tp_pct=0.1, sl_pct=0.2),
                    forecast_barrier_optimize(**args, tp_min=0.1, tp_max=0.1, sl_min=0.2, sl_max=0.2,
                                              viable_only=False)):
            assert out["bridge_joint_first_passage"]
            assert out.get("best", out)["prob_same_bar"] == 0
            assert out["analytic_reference"]["max_absolute_difference"] < 0.012
