"""Searches that average several models."""

from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

from ._helpers import FREE, RESEARCH, SHARED, SIMULATORS, bars, walk

MEMBERS = {"ensemble_methods": ["mc_gbm", "bootstrap"], "n_sims": 40}
PAIR = {"tp_min": 0.2, "tp_max": 0.6, "tp_steps": 2, "sl_min": 0.5, "sl_max": 0.5, "sl_steps": 1}


def _search(**request):
    params = {**FREE, "viable_only": False, **request.pop("params", {})}
    return forecast_barrier_optimize("BTCUSD", method="ensemble", params=params, **{**RESEARCH, **request})


def _simulated(name, *closes):
    """Let one simulator return the same path every time."""
    def run(prices, *, n_sims, **settings):
        return {"price_paths": prices[-1] * np.tile(closes, (n_sims, 1))}
    return patch(f"{SIMULATORS}.{name}", side_effect=run)


def test_the_default_averages_the_two_best_models(market):
    market(walk(1000))
    result = _search(params={"n_sims": 200, "seed": 1})
    assert result["method"] == "ensemble"
    assert result["ensemble"] == {"methods": ["mc_gbm_bb", "heston"], "agg": "median"}
    members = result["best"]["member_metrics"]
    assert result["best"]["ev"] == pytest.approx(np.mean([members[name]["ev"] for name in members]))
    assert sum(result["best"][f"prob_{name}"] for name in ("tp_first", "sl_first", "no_hit")) == pytest.approx(1)
    # One member is simulated, so paths, seed and their error matter.
    assert result["calculation"] == "simulated" and result["best"]["ev_se"] > 0


def test_weights_change_the_pair_that_is_chosen(market):
    market(bars(np.full(200, 100.0)))
    with _simulated("simulate_gbm_mc", 1.003, 0.99), _simulated("simulate_bootstrap_mc", 1.0021, 1.0061):
        best = {
            heavy: _search(horizon=2, params={
                **MEMBERS, **PAIR, "ensemble_agg": "weighted_mean", "ensemble_weights": {heavy: 10},
            }) for heavy in ("mc_gbm", "bootstrap")
        }
        equal = _search(horizon=2, params={**MEMBERS, **PAIR, "ensemble_agg": "weighted_mean"})
    assert best["mc_gbm"]["best"]["tp"] == pytest.approx(0.2) and best["bootstrap"]["best"]["tp"] == pytest.approx(0.6)
    assert best["mc_gbm"]["ensemble"]["weights"] == pytest.approx({"mc_gbm": 10 / 11, "bootstrap": 1 / 11})
    assert equal["ensemble"]["weights"] == {"mc_gbm": 0.5, "bootstrap": 0.5}


def test_a_member_that_fails_is_left_out_with_its_reason(market):
    market(walk(1000))
    with patch(f"{SIMULATORS}.simulate_bootstrap_mc", side_effect=ValueError("too few blocks")):
        some = _search(params=MEMBERS)
        with patch(f"{SIMULATORS}.simulate_gbm_mc", side_effect=RuntimeError("singular matrix")):
            none = _search(params=MEMBERS)
    assert some["ensemble"]["methods"] == ["mc_gbm"]
    assert "bootstrap is not part of the ensemble: too few blocks" in some["warnings"]
    assert none["error_type"] == "simulation_failure"
    assert "too few blocks" in none["error"] and "singular matrix" in none["error"]


def test_members_share_one_quote(market, monkeypatch):
    market(walk(1000))
    quotes = []

    def moving_quote(symbol):
        quotes.append(symbol)
        price = 100 + len(quotes) / 100
        return {"reference_bid": price, "reference_ask": price, "reference_usable_for_live": True}

    monkeypatch.setattr(f"{SHARED}._live_reference_time_context", moving_quote)
    assert "error" not in _search(as_of=None, params=MEMBERS)
    assert len(quotes) == 1


def test_it_says_what_it_does_not_do(market):
    market(walk(1000))
    result = _search(params={**MEMBERS, "refine": True, "calibration_windows": [100, 200], "enable_drift_stress": True})
    assert "An ensemble only searches the grid. Not used: refine, calibration_windows, checks." in result["warnings"]
    assert not {"checks", "stability"} & result.keys() and result["search_config"]["refine"] is False
    assert not any("only searches the grid" in text for text in _search(params={**MEMBERS, "search_profile": "long", **PAIR})["warnings"])


@pytest.mark.parametrize(("params", "words"), [
    ({"ensemble_methods": "mc_gbm,magic"}, "magic"),
    ({"ensemble_agg": "performance", "ensemble_weights": {"mc_gbm": 2}}, "cannot be combined"),
])
def test_impossible_ensembles_are_refused(market, params, words):
    market(walk())
    assert words in _search(params=params)["error"]
