"""Orders that wait for a price, and trades from an assumed price."""

import numpy as np
import pytest

from mtdata.forecast.barrier_entries import BarrierEntry, pending_paths
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import RESEARCH, bars, by_the_clock, walk

NO_FILL = {"type": "sell_limit", "price": 200, "expiry_bars": 3}


def _pair(**request):
    return forecast_barrier_hit_probabilities("BTCUSD", tp_pct=0.5, sl_pct=0.5, **request)


def _search(**request):
    return forecast_barrier_optimize("BTCUSD", params={"search_profile": "fast", **request.pop("params", {})}, **request)


@pytest.mark.parametrize("tool", [_pair, _search])
def test_an_order_that_never_fills_has_no_odds(market, tool):
    market(bars(np.full(200, 100.0)))
    result = tool(direction="short", entry=NO_FILL)
    assert (result["status"], result["recommendation"]) == ("no_fills", "avoid")
    assert result["prob_expired"] == 1 and result["prob_fill"] == 0
    assert "prob_tp_first" not in result and "best" not in result and "unconditional" not in result


@pytest.mark.parametrize("tool", [_pair, _search])
def test_odds_only_count_orders_that_fill(market, tool):
    frame = walk(1000)
    market(frame)
    order = {"type": "sell_limit", "price": 100.2, "expiry_bars": 4}
    result = tool(direction="short", entry=order, horizon=5, params={"seed": 2})
    odds = result.get("best", result)
    assert 0 < result["prob_fill"] < 1
    assert sum(odds[f"prob_{name}"] for name in ("tp_first", "sl_first", "no_hit")) == pytest.approx(1)
    assert result["unconditional"]["prob_fill_and_tp_first"] == pytest.approx(result["prob_fill"] * odds["prob_tp_first"])
    # Paths are needed to see the fill, also with the model that is exact otherwise.
    assert result["calculation"] == "simulated"
    if "best" in result:
        assert result["ev_per_order"] == pytest.approx(result["prob_fill"] * odds["ev"])


def test_an_order_rarely_fills_while_the_market_is_calm(market):
    """The calm hours before noon looked as busy as the average of the wait and the trade."""
    order = {"type": "sell_limit", "price": 100.3, "expiry_bars": 5}
    fills = []
    for last_hour in (6, 12):  # the wait ends before noon, or takes place after it
        market(by_the_clock(last_hour))
        fills.append(_pair(direction="short", entry=order, horizon=12, **RESEARCH)["prob_fill"])
    assert fills[0] < 0.05 and fills[1] > 0.5


def test_an_assumed_price_replaces_the_market_and_brings_its_own_spread(market):
    market(walk(), bid=99, ask=99.1)
    entry = {"price": 45_950, "spread": 5}
    pair = forecast_barrier_hit_probabilities("BTCUSD", direction="short", entry=entry, tp_abs=45_050, sl_abs=46_550)
    grid = _search(direction="short", entry=entry)
    for result in (pair, grid):
        assert (result["reference_price"], result["simulation_reference_price"]) == (45_950, 45_955)
        assert result["reference_price_source"] == "hypothetical_entry"
        assert result["recommendation"] == "avoid" and "live_reference_quote_not_used" in result["execution_blockers"]
    assert grid["trading_costs"]["cost_per_trade"] == pytest.approx(100 * 5 / 45_950)
    assert grid["trading_costs"]["spread_source"] == "entry"
    assert grid["best"]["tp_price"] < 45_950 < grid["best"]["sl_price"]
    # Without one, the costs are not known, instead of zero.
    unknown = _search(entry={"price": 45_950})["trading_costs"]
    assert unknown["spread_source"] == "missing" and "spread" in unknown["missing_assumptions"]


def test_cancellation_expiry_and_post_fill_sequencing():
    paths = np.array([[98.0, 104, 106, 107], [101, 103, 103, 100], [100, 101, 103, 99]]) / 100
    order = BarrierEntry(type="sell_limit", price=103, expiry_bars=2, invalidation_price=99)
    after, steps, stats = pending_paths(paths, order, bid=100, horizon=2)
    assert stats["prob_fill"] == stats["prob_cancelled"] == stats["prob_expired"] == 1 / 3
    np.testing.assert_allclose(after, [[1, 100 / 103]])
    assert steps.tolist() == [[2, 3]] and stats["median_fill_bars"] == 2


@pytest.mark.parametrize(("kind", "price", "filled"), [
    ("sell_limit", 101, "rises"), ("buy_stop", 101, "rises"), ("buy_limit", 99, "falls"), ("sell_stop", 99, "falls"),
])
def test_every_kind_of_order_waits_for_its_side_of_the_market(kind, price, filled):
    paths = np.array([[1.005, 1.015, 1.02], [0.995, 0.985, 0.98]])  # one rises, the other falls
    after, steps, stats = pending_paths(paths, BarrierEntry(type=kind, price=price, expiry_bars=2), bid=100, horizon=1)
    row = 0 if filled == "rises" else 1
    assert stats["prob_fill"] == 0.5 and steps.tolist() == [[2]]
    np.testing.assert_allclose(after, [[paths[row, 2] / paths[row, 1]]])


def test_a_buy_order_fills_when_the_ask_gets_there():
    # The bid falls to 98.9 at once, but the ask is 0.2 above it.
    paths = np.array([[0.989, 0.987, 0.98]])
    order = {"type": "buy_limit", "price": 99, "expiry_bars": 2}
    fills = [pending_paths(paths, BarrierEntry(spread=spread, **order), bid=100, horizon=1)[2]["median_fill_bars"] for spread in (0, 0.2)]
    assert fills == [1, 2]


def test_a_waiting_order_excludes_what_needs_a_filled_one(market):
    market(walk())
    order = {"type": "buy_limit", "price": 99.8, "expiry_bars": 4}
    assert "already filled" in _pair(entry=order, params={"calibration_windows": [100, 200]})["error"]
    for request in ({"method": "ensemble"}, {"objective": "robust_ev"}, {"params": {"enable_drift_stress": True}}):
        assert "pending order needs a single model" in _search(entry=order, **request)["error"]


def test_a_spread_is_given_once(market):
    market(walk())
    result = _search(entry={"price": 100, "spread": 0.05}, params={"spread_bps": 5})
    assert "either in entry or as a cost" in result["error"]
    assert "error" not in _search(entry={"price": 100, "spread": 0.05}, params={"commission_bps": 5})


def test_an_order_on_the_wrong_side_is_refused(market):
    market(walk())
    assert "disagrees with direction" in _pair(entry={"type": "buy_limit", "price": 99, "expiry_bars": 2}, direction="short")["error"]
    result = _pair(entry={"type": "buy_limit", "price": 101, "expiry_bars": 2}, **RESEARCH)
    assert result["error_type"] == "simulation_failure" and "beyond the starting" in result["error"]
