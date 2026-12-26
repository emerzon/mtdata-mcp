"""What trades cost: the spread moves the price at which they are closed, the rest is deducted."""

import numpy as np
import pytest

from mtdata.forecast.barrier_costs import quoted_costs, with_given_costs
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities
from mtdata.forecast.requests import ForecastBarrierOptimizeRequest
from mtdata.forecast.use_cases.barriers import run_forecast_barrier_optimize

from ._helpers import bars, pair_table, walk

FLAT = {"drift_mode": "zero"}
ONE = {"tp_min": 0.5, "tp_max": 0.5, "sl_min": 0.4, "sl_max": 0.4, "tp_steps": 1, "sl_steps": 1}


def _search(direction="long", mode="pct", **params):
    return forecast_barrier_optimize("EURUSD", direction=direction, mode=mode, params={**ONE, **FLAT, **params})


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize("unit", ["bps", "pct", "pips"])
def test_a_typed_in_spread_gives_the_same_odds_as_the_same_quote(market, direction, unit):
    frame = walk(last=1.1)
    entry = 1.1
    spread = 0.0004
    bid, ask = (entry - spread, entry) if direction == "long" else (entry, entry + spread)
    market(frame, bid=bid, ask=ask)
    quoted = _search(direction, commission_bps=0, slippage_bps=0)
    market(frame, bid=entry, ask=entry)
    size = {"pct": 100 * spread / entry, "bps": 10_000 * spread / entry, "pips": spread / 0.0001}[unit]
    typed = _search(direction, commission_bps=0, slippage_bps=0, **{f"spread_{unit}": size})
    for name in ("prob_tp_first", "prob_sl_first", "ev"):
        assert typed["best"][name] == pytest.approx(quoted["best"][name], abs=1e-12)
    assert typed["simulation_reference_price"] == pytest.approx(quoted["simulation_reference_price"])
    assert typed["trading_costs"]["cost_per_trade"] == pytest.approx(quoted["trading_costs"]["cost_per_trade"])
    assert (typed["trading_costs"]["spread_source"], quoted["trading_costs"]["spread_source"]) == ("given", "live_quote")


def test_the_spread_lowers_the_odds_and_other_costs_only_the_result(market):
    market(walk(last=1.1))
    free = _search(spread_bps=0, commission_bps=0, slippage_bps=0)["best"]
    fees = _search(spread_bps=0, commission_bps=1, slippage_bps=2)["best"]
    spread = _search(spread_bps=3, commission_bps=0, slippage_bps=0)["best"]
    assert fees["prob_tp_first"] == free["prob_tp_first"]
    assert spread["prob_tp_first"] < free["prob_tp_first"] - 0.01
    for paid in (fees, spread):
        assert paid["ev"] == pytest.approx(-0.03) == paid["ev_without_trend"]


@pytest.mark.parametrize("live", [True, False])
def test_the_reported_spread_is_the_one_in_the_odds(market, live):
    """An old quote charged its spread while the answer said that it was missing."""
    market(walk(last=1.1), bid=1.0998, ask=1.1001, reference_usable_for_live=live)
    result = _search()
    costs = result["trading_costs"]
    gap = result["reference_price"] - result["simulation_reference_price"]
    assert costs["spread"] == pytest.approx(100 * gap / result["reference_price"]) and gap > 0
    assert costs["spread_source"] == ("live_quote" if live else "last_quote")
    assert result["best"]["ev"] == pytest.approx(-costs["cost_per_trade"])
    pair = forecast_barrier_hit_probabilities("EURUSD", tp_pct=0.5, sl_pct=0.4, params=FLAT)
    assert pair["ev_pct"] == pytest.approx(-costs["cost_per_trade"])


def test_commission_and_slippage_are_learned_as_in_the_other_tools(market):
    """The barrier tools counted only the spread, so they saw a twelfth of the costs of a trade idea for the same trade."""
    market(walk(last=1.1), bid=1.1, ask=1.1001, commission=0.3)
    learned = 2 * (0.3 + 0.2) / 100  # percent, for two fills
    spread = 100 * 0.0001 / 1.1001
    search, pair = _search(), forecast_barrier_hit_probabilities("EURUSD", tp_pct=0.5, sl_pct=0.4, params=FLAT)
    for costs, name in ((search["trading_costs"], "cost_per_trade"), (pair["trading_costs"], "cost_per_trade_pct")):
        assert costs[name] == pytest.approx(spread + learned)
        assert costs["assumed"] == ["commission", "slippage"] and "missing_assumptions" not in costs
    assert search["best"]["ev"] == pytest.approx(-spread - learned) == pair["ev_pct"]
    assert _search(commission_bps=1)["trading_costs"]["assumed"] == ["slippage"]


def test_an_account_that_never_traded_the_symbol_does_not_know_its_commission(market):
    market(walk(last=1.1), bid=1.1, ask=1.1001, commission=None)
    said = "No commission is charged, because none could be learned from past deals in EURUSD on this account."
    pair = forecast_barrier_hit_probabilities("EURUSD", tp_pct=0.5, sl_pct=0.4, params=FLAT)
    assert pair["ev_basis"] == "after all costs except commission; slippage is assumed"
    for answer in (_search(), pair):
        assert answer["trading_costs"]["missing_assumptions"] == ["commission"]
        warning, = (item for item in answer["warnings"] if "code" in item and item["code"] == "commission_unavailable")
        assert warning["message"].startswith(said)
    for answer in (_search(commission_bps=0), forecast_barrier_hit_probabilities(
        "EURUSD", tp_pct=0.5, sl_pct=0.4, params=FLAT, commission_bps=0,
    )):
        assert "missing_assumptions" not in answer["trading_costs"] and "warnings" not in answer


@pytest.mark.parametrize("direction", ["long", "short"])
def test_an_inverted_quote_has_no_spread(market, direction):
    """The bid of an old quote can lie above the ask. That looked like a gain in the odds and like a cost in the answer."""
    market(walk(last=1.1), bid=1.1002, ask=1.1, reference_usable_for_live=False)
    result = _search(direction, slippage_bps=0)
    assert result["best"]["ev"] == pytest.approx(0, abs=1e-9) and result["best"]["ev_without_trend"] == 0
    assert result["trading_costs"]["spread_source"] == "missing" and result["recommendation"] == "avoid"


def test_stops_that_fill_beyond_their_level_cost_more_than_the_spread(market):
    """Without a trend, such a pair loses more than its costs, but the answer said that it loses just them."""
    market(walk(last=1.1), bid=1.0999, ask=1.1)
    plain, careful = (_search(gap_aware_stops=gaps, enable_drift_stress=True) for gaps in (False, True))
    assert careful["best"]["ev_without_trend"] == pytest.approx(careful["best"]["ev"])
    assert careful["best"]["ev_without_trend"] == careful["checks"]["drift_stress"][0]["ev"]
    assert careful["best"]["ev_without_trend"] < 1.5 * plain["best"]["ev_without_trend"] < 0
    # It takes a stronger trend to pay for that, too.
    assert careful["trend"]["needed_pct_per_bar"] > 1.5 * plain["trend"]["needed_pct_per_bar"]


def test_costs_that_the_user_did_not_name_are_listed_with_the_options_that_set_them(market):
    market(walk(last=1.1))
    result = _search()
    assert (result["trading_costs"]["missing_assumptions"], result["trading_costs"]["assumed"]) == (
        ["spread"], ["commission", "slippage"],
    )
    assert "Set --spread-bps, --commission-bps-per-side, --slippage-bps to what you really pay, 0 for nothing." in (
        result["remediation"]["next_steps"]
    )
    known = _search(spread_pct=0, commission_pct=0, slippage_pct=0)
    assert not known["trading_costs"].keys() & {"missing_assumptions", "assumed"}
    assert "--spread-bps" not in " ".join(known["remediation"]["next_steps"])


def test_costs_are_reported_in_the_unit_of_the_distances(market):
    market(walk(last=1.1), tick=0.00001)
    given = {"spread_bps": 2.0, "slippage_bps": 0.5}
    pct = _search(**given)["trading_costs"]
    assert (pct["spread"], pct["slippage"], pct["cost_per_trade"]) == pytest.approx((0.02, 0.005, 0.025))
    for mode, size, distance in (("pips", 0.0001, 50), ("ticks", 0.00001, 500)):
        levels = {"tp_min": distance, "tp_max": distance, "sl_min": distance, "sl_max": distance}
        costs = _search(mode=mode, **{**given, **levels})["trading_costs"]
        assert costs["cost_per_trade"] == pytest.approx(0.00025 * 1.1 / size)
    # A pip is the usual one, whatever steps the broker trades in.
    levels = {"tp_min": 50, "tp_max": 50, "sl_min": 50, "sl_max": 50}
    assert _search(mode="pips", spread_pips=1, slippage_bps=0, **levels)["trading_costs"]["cost_per_trade"] == pytest.approx(1)


def test_pip_costs_need_a_forex_symbol(market):
    market(bars(np.full(200, 40_000.0)), tick=0.01, pip=None)
    result = _search(spread_pips=2)
    assert result["error_code"] == "invalid_input" and "spread_pips needs a forex symbol" in result["error"]


@pytest.mark.parametrize(("name", "value"), [
    ("spread_pct", -0.01), ("commission_bps", float("nan")), ("slippage_pips", float("inf")), ("spread_bps", "much"),
])
def test_impossible_costs_are_refused(market, name, value):
    market(walk())
    result = _search(**{name: value})
    assert result["error_code"] == "invalid_input" and name in result["error"]


def test_a_spread_larger_than_the_price_is_refused():
    with pytest.raises(ValueError, match="larger than the price"):
        with_given_costs(quoted_costs(1.0, None, "missing"), {"spread_pct": 100}, long=True, pip_size=None)


def test_no_level_is_narrower_than_twice_the_costs(market):
    market(walk(sigma=0.0002, last=1.1), tick=0.00001)
    result = forecast_barrier_optimize("EURUSD", viable_only=False, params={**FLAT, "spread_bps": 5, "slippage_bps": 1})
    table = pair_table(result)
    assert table[["tp", "sl"]].min().min() >= 0.12 * 0.99
    for name, value in (("tp_range", 0.12), ("sl_range", 0.12)):
        assert result["search_config"][name][0] == pytest.approx(value)


def test_request_options_are_charged_per_fill_or_round_trip_as_named():
    def params_of(**options):
        return run_forecast_barrier_optimize(
            ForecastBarrierOptimizeRequest(symbol="EURUSD", **options), parse_kv_or_json=lambda value: value or {},
            barrier_optimize_impl=lambda **arguments: {"error": arguments["params"]},
        )["error"]

    given = {"spread_bps": 1.5, "slippage_bps": 0.4, "commission_bps_per_side": 0.25}
    assert params_of(**given) == {"spread_bps": 1.5, "slippage_bps": 0.8, "commission_bps": 0.5}
    conflict = params_of(slippage_bps=0.4, params={"slippage_bps": 0.4})
    assert "Conflicting slippage_bps: 0.4 means 0.8 for a round trip" in conflict
