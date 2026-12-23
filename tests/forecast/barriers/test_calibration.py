import math

import numpy as np
import pytest

from mtdata.forecast.barrier_calibration import path_inputs
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import _BarrierTestBase


class TestAnnualOverrides(_BarrierTestBase):
    def test_overrides_scale_and_move_bridge_probability(self):
        self._set_flat_history()
        def odds(sigma):
            return forecast_barrier_hit_probabilities(
                "BTCUSD", horizon=1, tp_pct=0.5, sl_pct=0.5,
                params={"mu": 0, "sigma": sigma, "n_sims": 5000, "seed": 9},
            )

        self.assertGreater(odds(0.05)["prob_no_hit"], 0.99)
        result = odds(0.5)
        self.assertAlmostEqual(result["sim_meta"]["sigma"][0], 0.5 / math.sqrt(8760))
        # Continuous monitoring crosses more frequently than close-only sampling.
        self.assertLess(result["prob_no_hit"], 0.4)


def test_estimators_distinguish_recent_shock_from_normal_noise():
    returns = np.array([-0.001, 0, 0.001] * 60 + [0.09])
    prices = np.exp(np.cumsum(np.r_[0, returns]))

    def estimate(**params):
        return path_inputs("mc_gbm", params, prices, "BTCUSD", "M5")

    robust = estimate(volatility_mode="robust", drift_mode="shrunk")
    recent = estimate(volatility_mode="ewma", drift_mode="ewma")
    assert robust["sigma"] < returns.std() < recent["sigma"]
    trend = math.log(np.exp(returns).mean())
    assert robust["price_drift"] == pytest.approx(trend / 4)
    assert 0 < estimate(drift_mode="adaptive")["price_drift"] < trend < recent["price_drift"]
    fair = estimate(drift_mode="zero")
    assert fair["price_drift"] == 0
    assert fair["mu"] == pytest.approx(-fair["sigma"] ** 2 / 2)
    with pytest.raises(ValueError, match="manual"):
        estimate(drift_mode="zero", mu=0.5)
