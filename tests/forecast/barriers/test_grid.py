"""Distances that a search tries, and the prices that they stand for."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast.barrier_calibration import BarHistory, path_inputs
from mtdata.forecast.barrier_costs import TradeCosts
from mtdata.forecast.barrier_grid import Geometry, candidate_pairs
from mtdata.forecast.barrier_settings import SETTING_NAMES, search_settings
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.utils.barriers import get_pip_size

from ._helpers import FREE, RESEARCH, SHARED, bars, pair_table, walk


def _search(**request):
    params = {"viable_only": False, **FREE, **request.pop("params", {})}
    return forecast_barrier_optimize("BTCUSD", params=params, **RESEARCH, **request)


def _usual_move(frame, horizon=12):
    history = BarHistory.from_frame(frame, "BTCUSD", "H1")
    return 100 * path_inputs("mc_gbm_bb", {}, history, horizon=horizon).sigma * math.sqrt(horizon)


@pytest.mark.parametrize("sigma", [0.0004, 0.01])
def test_levels_scale_with_expected_movement(market, sigma):
    frame = walk(1500, sigma=sigma)
    market(frame)
    config = _search()["search_config"]
    assert config["grid_style"] == "volatility"
    np.testing.assert_allclose(np.array(config["tp_range"]) / _usual_move(frame), [0.5, 2.0], rtol=1e-3)
    np.testing.assert_allclose(np.array(config["sl_range"]) / _usual_move(frame), [0.4, 1.6], rtol=1e-3)


def test_a_missing_limit_comes_from_the_usual_range(market):
    """A stop of up to 0.4% was once searched together with targets of up to 1.5%, whatever the symbol did."""
    frame = walk(1500, sigma=0.0004)
    market(frame)
    move = _usual_move(frame)
    config = _search(params={"sl_max": 0.8 * move})["search_config"]
    assert config["grid_style"] == "fixed"
    np.testing.assert_allclose(config["tp_range"], [0.5 * move, 2 * move], rtol=1e-3)
    # The other end of the same side never crosses the given one, and keeps the usual width.
    np.testing.assert_allclose(config["sl_range"], [0.2 * move, 0.8 * move], rtol=1e-3)
    far = _search(params={"tp_min": 5 * move})["search_config"]["tp_range"]
    np.testing.assert_allclose(far, [5 * move, 20 * move], rtol=1e-3)
    # The stops of a ratio grid follow the same rule.
    ratio = _search(params={"grid_style": "ratio", "sl_min": move})["search_config"]
    np.testing.assert_allclose(ratio["sl_range"], [move, 4 * move], rtol=1e-3)


@pytest.mark.parametrize(("params", "words"), [
    ({"tp_min": 0.6, "tp_max": 0.3}, "tp_min (0.6) is larger than tp_max (0.3)"),
    ({"sl_min": 0.6, "sl_max": 0.3}, "sl_min (0.6) is larger than sl_max (0.3)"),
    ({"grid_style": "ratio", "ratio_min": 4, "ratio_max": 0.5}, "ratio_min (4) is larger than ratio_max (0.5)"),
    # All levels were 3 usual moves away or more, against a limit of 1.
    ({"vol_min_mult": 3, "vol_max_mult": 1}, "vol_min_mult (3) is larger than vol_max_mult (1)"),
])
def test_crossed_limits_are_an_error(market, params, words):
    market(walk())
    result = _search(params=params)
    assert result["error_code"] == "invalid_input" and words in result["error"]


def test_limits_that_the_grid_does_not_use_do_not_matter(market):
    """Reports fill in all four limits, whatever the grid."""
    market(walk())
    assert "error" not in _search(grid_style="volatility", params={"tp_min": 3, "tp_max": 1.5})


def test_supplied_limits_select_the_fixed_grid(market):
    market(walk())
    assert _search(params={"tp_min": 0.7})["search_config"]["grid_style"] == "fixed"
    assert _search(params={"sl_max": 1.1})["search_config"]["grid_style"] == "fixed"
    explicit = _search(grid_style="volatility", params={"tp_min": 0.7})
    assert explicit["search_config"]["grid_style"] == "volatility"


@pytest.mark.parametrize("floor", [{}, {"vol_floor_pct": 0.6}, {"vol_floor_ticks": 5000}, {"tp_min": None}])
def test_every_mode_searches_the_same_prices(market, floor):
    market(walk(1500))
    prices = {}
    for mode in ("pct", "ticks", "pips"):
        table = pair_table(_search(mode=mode, params=floor))
        prices[mode] = table[["tp_price", "sl_price"]].sort_values(["tp_price", "sl_price"]).to_numpy()
    assert len(prices["pct"]) == 63
    np.testing.assert_allclose(prices["pct"], prices["ticks"], atol=2e-3)
    np.testing.assert_allclose(prices["pct"], prices["pips"], atol=2e-3)


@pytest.mark.parametrize(("params", "count"), [
    ({"tp_steps": 3, "sl_steps": 2}, 6), ({"vol_steps": 3}, 15), ({"search_profile": "fast"}, 24),
    ({"search_profile": "fast", "tp_steps": 7, "sl_steps": 9}, 63), ({"fast_defaults": "yes"}, 24),
    ({"grid_style": "fixed"}, 63), ({"search_profile": "fast", "grid_style": "fixed"}, 16),
    ({"grid_style": "ratio"}, 72), ({"search_profile": "long", "refine": False}, 360),
])
def test_requested_step_counts_and_profiles_set_the_size(market, params, count):
    market(walk(1500), tick=1e-9)
    assert _search(params=params)["candidates_evaluated"] == count


def test_a_ratio_grid_multiplies_the_stop(market):
    market(walk())
    table = pair_table(_search(params={
        "grid_style": "ratio", "ratio_min": 1, "ratio_max": 2, "ratio_steps": 2, "sl_min": 0.5, "sl_max": 1,
        "sl_steps": 2, "refine": True, "refine_steps": 3,
    }))
    assert len(table) > 4
    assert table.rr.between(1 - 1e-6, 2 + 1e-6).all()


@pytest.mark.parametrize(("preset", "tp", "sl"), [
    ("scalp", [0.08, 0.6], [0.2, 1.2]), ("intraday", [0.25, 1.5], [0.25, 2.5]),
    ("swing", [0.6, 3.5], [0.5, 4.5]), ("position", [1, 8], [0.75, 6]),
])
def test_presets_are_percentages_in_every_mode(market, preset, tp, sl):
    market(walk())
    for mode, size in (("pct", 1.0), ("ticks", 0.0001), ("pips", 0.0001)):
        config = _search(mode=mode, preset=preset)["search_config"]
        assert config["grid_style"] == "preset"
        np.testing.assert_allclose(np.array(config["tp_range"]) * size, tp)
        np.testing.assert_allclose(np.array(config["sl_range"]) * size, sl)


def test_presets_and_grid_styles_must_fit_together_before_anything_is_loaded(market):
    loads = market(walk()).loads
    assert "only valid" in _search(params={"grid_style": "fixed", "preset": "scalp"})["error"]
    assert "preset is required" in _search(params={"grid_style": "preset"})["error"]
    assert not loads


def test_a_level_below_the_smallest_distance_is_not_searched(market):
    market(walk(), tick=0.001)
    kept = pair_table(_search(params={"tp_min": 0.1, "tp_max": 0.5, "tp_steps": 5, "sl_min": 0.3, "min_barrier_pct": 0.25}))
    assert sorted(set(kept.tp.round(6))) == [0.3, 0.4, 0.5]
    none = _search(mode="ticks", params={"tp_min": 1, "tp_max": 2, "sl_min": 1, "sl_max": 2, "min_barrier_ticks": 10})
    assert "at least 10 ticks away" in none["error"] and "min_barrier_ticks" in none["error"]
    wrong = _search(params={"min_barrier_pips": 2})
    assert "Use min_barrier_pct" in wrong["error"]


def test_distances_are_the_ones_really_traded(market):
    market(bars(np.full(200, 1.0)))
    best = _search(params={"tp_min": 0.126, "tp_max": 0.126, "tp_steps": 1, "sl_min": 0.5, "sl_max": 0.5})["best"]
    assert best["tp_price"] == pytest.approx(1.0013) and best["tp"] == pytest.approx(0.13)


@pytest.mark.parametrize("params", [
    {"refine": True}, {"optimizer": "optuna", "n_trials": 20},
    {"optimizer": "optuna", "n_trials": 20, "optuna_pareto": True},
])
def test_a_coarse_tick_never_lists_the_same_trade_twice(market, params):
    market(walk(), tick=0.2)  # like a $5 stock quoted in cents
    result = _search(params=params)
    rows = result.get("pareto_front") or result["ranked_candidates"]
    listed = [(row["tp_price"], row["sl_price"]) for row in rows]
    assert len(listed) > 2 and len(listed) == len(set(listed))


def test_a_level_inside_the_spread_would_end_the_trade_at_once():
    # Bought at the ask of 1.0002 while the bid is 1.
    geometry = Geometry(TradeCosts(1.0002, 1.0, spread=0.02), True, "pct", 0.00001, None)
    assert geometry.table([(1, 0.015), (1, 1)]).sl.round(3).tolist() == [1.0]
    short = Geometry(TradeCosts(1.0, 1.0002, spread=0.02), False, "pct", 0.00001, None)
    assert len(short.table([(1, 0.015)])) == 0
    assert len(short.table([(150, 1)])) == 0  # a target below zero


def test_a_broker_specific_forex_symbol_gets_the_usual_pip(market):
    market(walk(last=1.1))
    info = SimpleNamespace(point=0.00001, digits=5, path="Forex/Majors")
    with patch(f"{SHARED}._get_pip_size", side_effect=get_pip_size), \
         patch("mtdata.utils.barriers.get_symbol_info_cached", return_value=info):
        result = forecast_barrier_optimize(
            "BrokerPair", mode="pips",
            params={"tp_min": 10, "tp_max": 10, "sl_min": 10, "sl_max": 10, "spread_pips": 1, "slippage_pips": 0},
        )
    assert result["trading_costs"]["cost_per_trade"] == pytest.approx(1)
    assert result["best"]["tp"] == pytest.approx(10)


def test_settings_from_text_and_profiles():
    settings = search_settings({"fast_defaults": "yes", "viable_only": "0", "n_trials": "5"})
    assert (settings.search_profile, settings.viable_only, settings.n_trials) == ("fast", False, 5)
    assert search_settings({"search_profile": "long"}).refine is True
    assert search_settings({"search_profile": "long", "refine": "false"}).refine is False
    robust = search_settings({"search_profile": "robust", "enable_drift_stress": False})
    assert robust.enable_oos_validation and not robust.enable_drift_stress
    assert "grid_preset" in SETTING_NAMES and "live_price" in SETTING_NAMES
    for wrong in ({"tp_steps": 0}, {"n_sims": 1_000_001}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            search_settings(wrong)


def test_past_bars_in_a_check_scale_their_own_grid():
    calm, wild = (BarHistory.from_frame(walk(500, sigma=sigma), "BTCUSD", "H1") for sigma in (0.001, 0.004))
    geometry = Geometry(TradeCosts(100.0, 100.0), True, "pct", None, None)
    settings = search_settings({})
    assert max(candidate_pairs(settings, geometry, wild, 12)) > max(candidate_pairs(settings, geometry, calm, 12))
