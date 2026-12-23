import numpy as np
import pandas as pd

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import _BarrierTestBase


class TestStability(_BarrierTestBase):
    def test_grid_full_window_replays_all_seeds_and_draws(self):
        returns = np.random.default_rng(42).normal(0, 0.001, 500)
        self._set_barrier_history(pd.DataFrame({"close": np.exp(np.cumsum(returns))}))
        result = forecast_barrier_optimize(
            "BTCUSD", horizon=12, as_of="2025-01-01", viable_only=False,
            params={"calibration_windows": [100, 500], "n_sims": 150, "n_seeds": 3,
                    "seed": 13, "tp_steps": 2, "sl_steps": 2},
        )
        full = result["stability"]["windows"][-1]
        for metric in ("prob_tp_first", "prob_sl_first", "prob_no_hit"):
            self.assertEqual(full[metric], result["best"][metric])

    def test_drift_flip_on_same_geometry(self):
        prices = np.exp(np.cumsum([0.003] * 400 + [-0.003] * 100))
        self._set_barrier_history(pd.DataFrame({"close": prices}))
        result = forecast_barrier_hit_probabilities(
            "BTCUSD", horizon=12, tp_pct=1, sl_pct=1, as_of="2025-01-01",
            params={"calibration_windows": [100, 500], "n_sims": 400, "drift_mode": "historical"},
        )
        stability = result["stability"]
        self.assertFalse(stability["direction_consistent"])
        self.assertGreater(stability["probability_range"], 0.8)
        self.assertEqual(stability["windows"][-1]["prob_tp_first"], result["prob_tp_first"])
