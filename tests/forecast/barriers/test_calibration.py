import math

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
