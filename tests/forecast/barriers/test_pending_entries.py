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
    assert result["status"] == "no_fills" and "not filled" in result.get("verdict", result.get("status_reason"))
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


@pytest.mark.parametrize("tool", [_pair, _search])
@pytest.mark.parametrize("live, source", [(True, "live_quote"), (False, "last_quote")])
@pytest.mark.parametrize("direction, kind, price", [("long", "buy_limit", 99.8), ("short", "sell_limit", 100.2)])
def test_a_waiting_order_pays_the_present_spread(market, tool, live, source, direction, kind, price):
    """Nobody named one, so it cost nothing, and a waiting order looked better than the same trade at the market."""
    market(walk(), bid=99.95, ask=100.05, reference_usable_for_live=live)
    order = {"type": kind, "price": price, "expiry_bars": 4}
    settings = {"direction": direction, "params": {"seed": 1, "drift_mode": "zero"}}

    free, given = (tool(entry={**order, "spread": spread}, **settings) for spread in (0.0, 0.1))
    result = tool(entry=order, **settings)

    ev = [answer.get("ev_pct", answer.get("ev_per_order")) for answer in (free, given, result)]
    assert ev[0] > ev[1] == pytest.approx(ev[2])
    assert result["prob_fill"] == given["prob_fill"]
    assert result["entry"]["spread"] == pytest.approx(0.1)
    assert result.get("spread_source", result.get("trading_costs", {}).get("spread_source")) == source
    assert "reference_bid" not in result  # The order has its own price.


@pytest.mark.parametrize("tool", [_pair, _search])
@pytest.mark.parametrize("request_", [RESEARCH, {"entry": {"price": 100.0}}])
def test_the_present_spread_is_no_spread_of_the_past_or_of_an_assumed_fill(market, tool, request_):
    market(walk(), bid=99.95, ask=100.05)
    order = {"type": "buy_limit", "price": 99.8, "expiry_bars": 4}

    result = tool(**{"entry": order, **request_})

    assert not result["entry"].get("spread")
    assert result.get("spread_source", result.get("trading_costs", {}).get("spread_source")) == "missing"


@pytest.mark.parametrize("tool, judged_by", [(_pair, "verdict and ev_pct"), (_search, "status_reason and best.ev")])
@pytest.mark.parametrize("entry", [{"type": "buy_limit", "price": 99.8, "expiry_bars": 4}, {"price": 100.0, "spread": 0.1}])
def test_an_order_that_waits_is_not_called_one_to_avoid(market, tool, judged_by, entry):
    """It was called so every time, because no live price was used. Prompts take that for a ban."""
    market(walk(growth=0.004), bid=99.95, ask=100.05)
    result = tool(entry=entry, horizon=24, params={"drift_mode": "historical", "seed": 1})

    assert "recommendation" not in result and "usable_for_live_trading" not in result
    assert result["execution_blockers"] == []
    assert result["note"] == f"There is no recommendation for an assumed or waiting entry. {judged_by} say what it is worth."
    assert result.get("ev_pct", result.get("best", {}).get("ev")) > 0


def test_an_assumed_price_replaces_the_market_and_brings_its_own_spread(market):
    market(walk(), bid=99, ask=99.1)
    entry = {"price": 45_950, "spread": 5}
    pair = forecast_barrier_hit_probabilities("BTCUSD", direction="short", entry=entry, tp_abs=45_050, sl_abs=46_550)
    grid = _search(direction="short", entry=entry)
    for result in (pair, grid):
        assert (result["reference_price"], result["simulation_reference_price"]) == (45_950, 45_955)
        assert result["reference_price_source"] == "hypothetical_entry"
    assert grid["trading_costs"]["spread"] == pytest.approx(100 * 5 / 45_950)
    assert grid["trading_costs"]["spread_source"] == "entry"
    assert grid["best"]["tp_price"] < 45_950 < grid["best"]["sl_price"]
    # Without one, the costs are not known, instead of zero.
    unknown = _search(entry={"price": 45_950})["trading_costs"]
    assert unknown["spread_source"] == "missing" and "spread" in unknown["missing_assumptions"]
    for spread, included in (({}, "all costs except spread"), ({"spread": 0}, "all costs")):
        basis = f"after {included}; commission and slippage are assumed"
        assert _pair(entry={"price": 100.0, **spread})["ev_basis"] == basis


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
    waiting = _search(entry={"type": "buy_limit", "price": 99.8, "expiry_bars": 4}, params={"spread_bps": 5})
    assert waiting["trading_costs"]["spread_source"] == "given" and "spread" not in waiting["entry"]
    assert "error" not in _search(entry={"price": 100, "spread": 0.05}, params={"commission_bps": 5})


def test_an_order_on_the_wrong_side_is_refused(market):
    market(walk())
    assert "disagrees with direction" in _pair(entry={"type": "buy_limit", "price": 99, "expiry_bars": 2}, direction="short")["error"]
    result = _pair(entry={"type": "buy_limit", "price": 101, "expiry_bars": 2}, **RESEARCH)
    assert result["error_type"] == "simulation_failure" and "beyond the starting" in result["error"]
