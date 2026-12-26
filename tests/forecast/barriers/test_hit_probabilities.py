"""Odds and average result of one TP/SL pair."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.barrier_analytic import double_barrier_gbm
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import RESEARCH, SIMULATORS, bars, walk


def _pair(**request):
    levels = {} if any(name.startswith("tp_") for name in request) else {"tp_pct": 0.5, "sl_pct": 0.5}
    return forecast_barrier_hit_probabilities("EURUSD", **levels, **request)


def test_the_default_odds_are_those_of_the_exact_law(market):
    market(walk(1500))
    result = _pair(horizon=8, tp_pct=0.6, sl_pct=0.4, **RESEARCH)
    sigma = result["volatility_pct_per_bar"] / 100
    trend = result["trend"]["used_pct_per_bar"] / 100
    # Busy and calm hours change when a level is reached, but not whether.
    law = double_barrier_gbm(100, 100.6, 99.6, mu=trend - sigma**2 / 2, sigma=sigma, horizon=8)
    assert {name: result[name] for name in law} == pytest.approx(law)
    assert result["calculation"] == "exact" and "seed" not in result
    assert result["tp_hit_prob_by_t"][-1] == pytest.approx(result["prob_tp_first"])
    assert np.diff(result["sl_hit_prob_by_t"]).min() >= 0


def test_paths_and_seed_have_no_effect_on_exact_odds(market):
    market(walk())
    given, plain = _pair(params={"n_sims": 7, "seed": 3}), _pair()
    assert given["ev_pct"] == plain["ev_pct"]
    assert "n_sims and seed had no effect, because mc_gbm_bb is calculated exactly." in given["warnings"]


def test_the_result_is_shown_with_and_without_the_past_trend(market):
    """A pair with better odds for its stop was called a buy because of the odds alone."""
    frame = walk(1500, seed=1, growth=4e-4)
    market(frame, bid=99.98, ask=100)
    result = _pair(tp_pct=0.5, sl_pct=1.5, horizon=24)
    assert result["ev_pct"] > 0 > result["ev_without_trend_pct"]
    assert result["ev_without_trend_pct"] == pytest.approx(-0.02 - 0.004)
    level = result["odds_without_trend"]
    assert level["prob_tp_first"] < result["prob_tp_first"]
    assert sum(level.values()) == pytest.approx(1)
    zero = _pair(tp_pct=0.5, sl_pct=1.5, horizon=24, params={"drift_mode": "zero"})
    assert zero["ev_pct"] == pytest.approx(result["ev_without_trend_pct"])
    assert {name: zero[name] for name in level} == pytest.approx(level)
    # More wins than losses alone do not make it worth a trade.
    assert zero["prob_tp_first"] > zero["prob_sl_first"] and zero["recommendation"] == "avoid"


@pytest.mark.parametrize("levels", [
    {"tp_abs": 101, "sl_abs": 99}, {"tp_pct": 1, "sl_pct": 1}, {"tp_ticks": 100, "sl_ticks": 100}, {"tp_pips": 10, "sl_pips": 10},
])
def test_every_unit_leads_to_the_same_prices(market, levels):
    market(walk(), tick=0.01, pip=0.1)
    result = _pair(**levels)
    assert (result["tp_price"], result["sl_price"]) == pytest.approx((101, 99))


@pytest.mark.parametrize("direction", ["long", "short"])
def test_a_trade_starts_at_one_side_of_the_quote_and_ends_at_the_other(market, direction):
    market(walk(last=1.2), bid=1.2343, ask=1.2345)
    result = _pair(direction=direction)
    entry, closing = (1.2345, 1.2343) if direction == "long" else (1.2343, 1.2345)
    assert (result["reference_price"], result["simulation_reference_price"]) == (entry, closing)
    assert result["reference_price_source"] == ("live_tick_ask" if direction == "long" else "live_tick_bid")
    assert result["ev_without_trend_pct"] == pytest.approx(-100 * 0.0002 / entry - 0.004)
    # The search finds the same odds for the same pair.
    levels = {"tp_min": 0.5, "tp_max": 0.5, "sl_min": 0.5, "sl_max": 0.5}
    best = forecast_barrier_optimize("EURUSD", direction=direction, params=levels)["best"]
    for name in ("prob_tp_first", "prob_sl_first", "prob_no_hit"):
        assert best[name] == pytest.approx(result[name])


def test_a_level_inside_the_spread_is_refused(market):
    market(walk(last=1.0), bid=1.0, ask=1.0002, tick=0.00001)
    result = _pair(tp_abs=1.02, sl_abs=1.0001)
    assert (result["error_code"], result["breached_barrier"]) == ("barrier_inside_spread", "stop_loss")
    assert result["simulation_reference_price"] == 1.0 and "Move the level" in result["remediation"]
    assert "error" not in _pair(tp_abs=1.02, sl_abs=0.999)
    short = _pair(direction="short", tp_abs=0.98, sl_abs=1.0001)
    assert short["breached_barrier"] == "stop_loss" and "A short trade is closed at the ask" in short["error"]


def test_missing_quotes_are_reported(market):
    market(walk())
    result = _pair()
    assert result["reference_price_source"] == "close" and result["recommendation"] == "avoid"
    assert result["execution_blockers"] == ["live_reference_quote_not_used"]
    assert "There is no live quote, so levels are measured from the last close." in [warning["message"] for warning in result["warnings"]]
    assert result["ev_basis"] == "after all costs except spread; commission and slippage are assumed"
    # Looking back needs no quote, and no warning about it.
    assert "warnings" not in _pair(**RESEARCH)


def test_annual_settings_are_scaled_to_a_bar(market):
    market(bars(np.full(300, 100.0)))
    calm, wild = (
        _pair(horizon=1, params={"mu": 0, "sigma": sigma}, **RESEARCH) for sigma in (0.05, 0.5)
    )
    assert calm["prob_no_hit"] > 0.99 and wild["prob_no_hit"] < 0.75
    # The made-up market trades on weekends, too, so a year has 8,760 hours.
    assert wild["volatility_pct_per_bar"] == pytest.approx(100 * 0.5 / np.sqrt(8760))
    assert wild["trend"]["used_pct_per_bar"] == pytest.approx(100 * 0.5**2 / 2 / 8760)


@pytest.mark.parametrize("method", ["bootstrap", "garch", "heston", "hmm_mc", "jump_diffusion", "mc_gbm"])
def test_simulated_methods_state_their_error(market, method):
    if method == "garch":
        pytest.importorskip("arch")
    market(walk(1000))
    result = _pair(method=method, params={"n_sims": 300, "seed": 2**32 + 5}, **RESEARCH)
    assert (result["method"], result["calculation"], result["n_sims"], result["seed"]) == (method, "simulated", 300, 5)
    assert result["ev_pct_se"] > 0 and result["prob_se"] == pytest.approx(0.03, abs=0.01)
    assert any("only check simulated closes" in text for text in result["warnings"])
    repeated = _pair(method=method, params={"n_sims": 300, "seed": 5}, **RESEARCH)
    assert repeated["prob_tp_first"] == result["prob_tp_first"]


def test_regimes_that_the_history_does_not_show_are_reported(market):
    market(walk())
    paths = {"price_paths": np.full((10, 4), 100.0), "requested_n_states": 2, "fitted_n_states": 1}
    with patch(f"{SIMULATORS}.simulate_hmm_mc", return_value=paths):
        result = _pair(method="hmm_mc", horizon=4)
    assert result["n_states"] == 1
    assert "The history shows only 1 of the 2 regimes that were asked for." in result["warnings"]


def test_heston_uses_the_hours_that_a_stock_trades(market):
    times = [
        (day + pd.Timedelta(hours=13 + hour)).timestamp() for day in pd.date_range("2026-08-10", periods=5, freq="D") for hour in range(7)
    ]
    market(pd.DataFrame({"time": times, "close": np.linspace(340.0, 350.0, len(times))}))
    with patch(f"{SIMULATORS}.simulate_heston_mc", return_value={"price_paths": np.array([[351.0], [349.0]])}) as simulate:
        result = forecast_barrier_hit_probabilities(
            "TSLA.NAS", horizon=1, method="heston", tp_pct=1, sl_pct=1, as_of="2026-08-14T20:30:00Z",
        )
    assert result["success"] and simulate.call_args.kwargs["bars_per_year"] == 1764


@pytest.mark.parametrize(("request_changes", "words"), [
    ({"horizon": 0}, "Invalid horizon"), ({"direction": "sideways"}, "Invalid direction"), ({"method": "ensemble"}, "ensemble"),
    ({"timeframe": "H7"}, "Invalid timeframe"), ({"tp_abs": 0.5, "sl_abs": 90}, "absolute price levels, not offsets"),
    ({"tp_abs": float("nan"), "sl_abs": 90}, "invalid for the current price"), ({"tp_pct": 1, "sl_abs": 90}, "unit"),
    ({"params": {"n_sims": 0}}, "Invalid n_sims"), ({"tp_ticks": 5, "sl_ticks": 5}, "tick"),
    ({"params": {"n_sims": 1_000_001}}, "It must be from 1 to 1,000,000."),  # Ten million took more than 4 GB.
])
def test_nonsense_is_refused(market, request_changes, words):
    market(walk(), tick=None)
    assert words in _pair(**request_changes)["error"]


def test_unknown_parameters_are_refused_before_anything_is_loaded(market):
    loads = market(walk()).loads
    result = _pair(params={"n_simz": 5000})
    assert (result["error_code"], result["unknown_keys"]) == ("unknown_parameter", ["n_simz"])
    assert result["suggestions"]["n_simz"] == ["n_sims", "sims"]
    volatility = _pair(method="auto", params={"volatility_mode": "ewma"})
    assert volatility["error_code"] == "unknown_parameter" and "mc_gbm" in volatility["error"]
    assert _pair(params={"bridge_mode": "joint"})["unknown_keys"] == ["bridge_mode"]
    assert not loads


def test_a_direction_may_be_given_in_other_words(market):
    market(walk())
    assert _pair(direction="up")["direction"] == "long"


def test_a_same_bar_rule_changes_nothing_in_a_model_that_knows_the_order(market):
    market(walk())
    plain = _pair(**RESEARCH)
    for method in ("mc_gbm_bb", "mc_gbm"):
        ruled = _pair(same_bar_policy="neutral", method=method, params={"seed": 1} if method == "mc_gbm" else None, **RESEARCH)
        assert any("same_bar_policy had no effect" in text for text in ruled["warnings"])
    assert _pair(same_bar_policy="tp_first", **RESEARCH)["prob_tp_first"] == plain["prob_tp_first"]
