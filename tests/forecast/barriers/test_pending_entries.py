import numpy as np

from mtdata.forecast.barrier_entries import BarrierEntry, pending_paths
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import _BarrierTestBase


class TestEntry(_BarrierTestBase):
    def test_pending_short_no_fills(self):
        self._set_flat_history()
        order = {"type": "sell_limit", "price": 2, "expiry_bars": 3}
        result = forecast_barrier_hit_probabilities("BTCUSD", direction="short", entry=order, tp_pct=1, sl_pct=1)
        assert result["status"] == "no_fills" and result["prob_expired"] == 1
        assert result["conditional_on_fill"] is None

    def test_conditional_and_unconditional_denominators(self):
        self._set_barrier_history(self.df)
        order = {"type": "sell_limit", "price": float(self.df.close.iloc[-1]) * 1.002, "expiry_bars": 4}
        kwargs = dict(symbol="BTCUSD", direction="short", entry=order, horizon=5, params={"seed": 2})
        for result in (forecast_barrier_hit_probabilities(**kwargs, tp_pct=0.5, sl_pct=0.5),
                       forecast_barrier_optimize(**kwargs, search_profile="fast", viable_only=False)):
            assert 0 < result["prob_fill"] < 1
            self.assertAlmostEqual(result["unconditional"]["prob_fill_and_tp_first"],
                                   result["prob_fill"] * result["conditional_on_fill"]["prob_tp_first"])

    def test_entry_independent_of_market_and_spread_not_double_charged(self):
        options = dict(symbol="BTCUSD", direction="short", entry={"price": 45950, "spread": 5})
        r = forecast_barrier_hit_probabilities(**options, tp_abs=45050, sl_abs=46550)
        assert r["simulation_reference_price"] == 45955
        assert r["last_price"] == 45950 and not r["tradable"]
        grid = forecast_barrier_optimize(**options, viable_only=False, search_profile="fast")
        assert grid["simulation_reference_price"] == 45955
        assert grid["trading_costs"]["payoff_deduction"] == 0
        assert grid["best"]["tp_price"] < 45950 < grid["best"]["sl_price"]


def test_cancellation_expiry_and_post_fill_sequencing():
    paths = np.array([[98., 104, 106, 107], [101, 103, 103, 100], [100, 101, 103, 99]])
    order = BarrierEntry(type="sell_limit", price=103, expiry_bars=2, invalidation_price=99)
    after, stats = pending_paths(paths, order, bid=100, calibration_anchor=100, horizon=2)
    assert stats["prob_fill"] == stats["prob_cancelled"] == stats["prob_expired"] == 1 / 3
    np.testing.assert_allclose(after, [[100, 10000 / 103]])
