from unittest.mock import patch

import numpy as np
import pandas as pd

from mtdata.forecast.barrier_selection import model_scores, performance_weights
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import _BarrierTestBase


def test_penalizes_unstable_performance_and_sparse_regime():
    rows = [{"probabilities": {"tp": 0.9, "sl": 0.1, "timeout": 0}, "outcome": label,
             "ambiguous": False, "regime": "high", "net_return_pct": 0} for label in ["tp"]*30 + ["sl"]*30]
    scores = model_scores(rows, "low", neutral=False)
    assert scores["regime_brier"] is None
    assert scores["half_brier_gap"] > 1
    assert scores["penalized_loss"] > scores["brier_score"]
    weights = performance_weights({"status": "validated", "scores": {
        "stable": {"penalized_loss": 0.3}, "unstable": scores,
    }})
    assert weights["stable"] > weights["unstable"] >= 0.1
    assert np.isclose(sum(weights.values()), 1)


class TestModelSelection(_BarrierTestBase):
    def trending(self):
        tick_size = patch("mtdata.forecast.barrier_backtest.get_tick_size", return_value=0.0001)
        tick_size.start()
        self.addCleanup(tick_size.stop)
        close = 100 * np.exp(np.arange(500) * 0.002)
        self._set_barrier_history(pd.DataFrame(dict(open=close, low=close, high=close, close=close)))

    def test_auto_uses_same_anchors_for_grid_and_pair(self):
        self.trending()
        # Only a model that keeps the whole trend can predict this steady climb.
        args = dict(symbol="BTCUSD", method="auto", horizon=3, as_of="2025-01-01",
                    params={"selection_mode": "walk_forward", "n_sims": 200, "drift_mode": "historical"})
        pair = forecast_barrier_hit_probabilities(**args, tp_pct=0.4, sl_pct=0.4)
        grid = forecast_barrier_optimize(**args, tp_min=0.4, tp_max=0.4, sl_min=0.4, sl_max=0.4)
        for out in (pair, grid):
            evidence = out["model_selection"]
            assert evidence["status"] == "validated" and evidence["steps"] == 60
            assert evidence["selected"] == out["method_used"]
            assert out["history_bars_used"] == evidence["lookback"]
            assert len(evidence["scores"]) == 3

    def test_short_history_keeps_heuristic(self):
        out = forecast_barrier_hit_probabilities(
            "BTCUSD", method="auto", tp_pct=1, sl_pct=1, horizon=20, as_of="2025-01-01",
            params={"selection_mode": "walk_forward"},
        )
        assert out["model_selection"]["reason"] == "insufficient_completed_ohlc"
        assert out["method_used"] != "auto"

    def test_performance_ensemble_requires_complete_evidence(self):
        args = dict(symbol="BTCUSD", horizon=3, method="ensemble", as_of="2025-01-01",
                    tp_min=0.4, tp_max=0.4, sl_min=0.4, sl_max=0.4, viable_only=False,
                    params={"ensemble_agg": "performance", "n_sims": 200, "drift_mode": "historical"})
        fallback = forecast_barrier_optimize(**args)
        assert fallback["ensemble"]["agg"] == "median"
        assert fallback["model_selection"]["status"] == "fallback"
        self.trending()
        result = forecast_barrier_optimize(**args)
        assert result["ensemble"]["agg"] == "weighted_mean"
        assert np.isclose(sum(result["ensemble"]["weights"].values()), 1)
        assert result["model_selection"]["steps"] == 60
