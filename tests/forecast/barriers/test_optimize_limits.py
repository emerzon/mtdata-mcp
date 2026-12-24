"""Limits that a pair has to meet, and requests that make no sense."""

import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

from ._helpers import FREE, RESEARCH, pair_table, walk

LIMITS = {
    "rr_min": "rr", "rr_max": "rr", "min_prob_win": "prob_tp_first", "max_prob_no_hit": "prob_no_hit",
    "min_prob_resolve": "prob_resolve", "max_median_time": "t_hit_resolve_median", "min_ev": "ev",
    "min_edge": "edge_vs_breakeven", "min_kelly": "kelly",
}


def _search(**request):
    params = {**FREE, "viable_only": False, **request.pop("params", {})}
    return forecast_barrier_optimize("BTCUSD", params=params, **{**RESEARCH, **request})


@pytest.mark.parametrize("name", LIMITS)
def test_every_limit_removes_the_pairs_that_miss_it(market, name):
    market(walk(1500, seed=1, growth=4e-4))
    column, lowest = LIMITS[name], "min" in name
    limit = float(pair_table(_search())[column].median())
    result = _search(params={name: limit})
    table = pair_table(result)
    slack = 0.01 * limit if column == "rr" else 1e-9
    assert 0 < len(table) < result["candidates_evaluated"] == 63
    assert (table[column] >= limit - slack if lowest else table[column] <= limit + slack).all()
    assert result["constraints_applied"] == {name: limit}


@pytest.mark.parametrize("method", ["mc_gbm_bb", "mc_gbm", "ensemble"])
def test_limits_that_no_pair_meets_are_named(market, method):
    """Ensembles crashed here, and single models blamed the market instead of the limits."""
    market(walk())
    result = _search(method=method, params={"rr_min": 1000, "min_prob_win": 0.9, "n_sims": 50})
    assert (result["status"], result["recommendation"]) == ("no_candidates", "avoid")
    assert result["status_reason"] == "No pair meets the limits rr_min=1000, min_prob_win=0.9."
    assert "best" not in result and result["ranked_candidates"] == []
    assert result["candidates_evaluated"] == 63
    assert "constraints_applied" in result["remediation"]["next_steps"][0]


def test_a_spread_wider_than_every_level_is_the_reason_given(market):
    market(walk(last=1.1), bid=1.09, ask=1.1)
    result = forecast_barrier_optimize("EURUSD", params={
        "tp_min": 0.1, "tp_max": 0.2, "sl_min": 0.1, "sl_max": 0.2, "min_barrier_multiplier": 0, "rr_min": 0.1,
    })
    assert result["status"] == "no_candidates"
    assert result["status_reason"] == "No level lies beyond the spread and above zero."


def test_objectives_that_ignore_open_trades_need_enough_resolved_ones(market):
    market(walk(1500))
    # In one bar, hardly any trade reaches a level this far away.
    far = {"tp_min": 0.8, "tp_max": 2, "sl_min": 0.8, "sl_max": 2}
    for objective in ("profit_factor", "min_loss_prob"):
        result = _search(objective=objective, horizon=1, params=far)
        assert result["status"] == "no_candidates" and "min_prob_resolve=0.2" in result["status_reason"]
        given = _search(objective=objective, horizon=1, params={**far, "min_prob_resolve": 0})
        assert given["constraints_applied"] == {"min_prob_resolve": 0} and given["best"]
    assert "constraints_applied" in _search() and _search()["constraints_applied"] == {}


@pytest.mark.parametrize(("request_changes", "words"), [
    ({"horizon": 0}, "Invalid horizon"), ({"direction": "sideways"}, "Invalid direction"), ({"mode": "points"}, "Invalid mode"),
    ({"method": "mystery"}, "mystery"), ({"objective": "luck"}, "Invalid objective: luck"), ({"top_k": 0}, "Invalid top_k"),
    ({"timeframe": "H7"}, "Invalid timeframe"), ({"params": {"n_sims": 0}}, "n_sims"),
    ({"params": {"search_profile": "quick"}}, "search_profile"), ({"params": {"tp_min": -1}}, "tp_min"),
    ({"params": {"drift_mode": "ewma"}}, "Unknown drift_mode: ewma"),
])
def test_nonsense_is_refused_with_its_name(market, request_changes, words):
    market(walk())
    assert words in _search(**request_changes)["error"]


def test_unknown_settings_are_refused_before_anything_is_loaded(market):
    loads = market(walk()).loads
    result = _search(params={"n_simz": 500})
    assert result["error_code"] == "unknown_parameter" and result["unknown_keys"] == ["n_simz"]
    assert "n_sims" in result["valid_keys"]
    # These switches of older versions had no use left.
    for name in ("return_grid", "enable_bootstrap", "enable_power_analysis", "n_seeds_stability", "bridge_mode", "tradable_only"):
        assert _search(params={name: True})["unknown_keys"] == [name]
    for name, method in (("ensemble_agg", "mc_gbm"), ("volatility_mode", "auto"), ("n_states", "heston")):
        assert _search(method=method, params={name: 1})["unknown_keys"] == [name]
    assert not loads


def test_a_direction_may_be_given_in_other_words(market):
    market(walk())
    assert _search(direction="sell")["direction"] == "short"


def test_ticks_and_pips_need_their_size(market):
    market(walk(), tick=None, pip=None)
    assert "Tick size unavailable" in _search(mode="ticks")["error"]
    assert "Pip size unavailable" in _search(mode="pips")["error"]
    assert "error" not in _search(mode="pct")


def test_a_same_bar_rule_without_past_bars_has_no_effect(market):
    market(walk())
    plain, ruled = _search(), _search(params={"same_bar_policy": "neutral"})
    assert ruled["best"] == plain["best"]
    assert any("same_bar_policy had no effect" in text for text in ruled["warnings"])
