from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import _BarrierTestBase


class TestEntry(_BarrierTestBase):
    def test_entry_independent_of_market_and_spread_not_double_charged(self):
        options = dict(symbol="BTCUSD", direction="short", entry={"price": 45950, "spread": 5})
        r = forecast_barrier_hit_probabilities(**options, tp_abs=45050, sl_abs=46550)
        assert r["simulation_reference_price"] == 45955
        assert r["last_price"] == 45950 and not r["tradable"]
        grid = forecast_barrier_optimize(**options, viable_only=False, search_profile="fast")
        assert grid["simulation_reference_price"] == 45955
        assert grid["trading_costs"]["payoff_deduction"] == 0
        assert grid["best"]["tp_price"] < 45950 < grid["best"]["sl_price"]
