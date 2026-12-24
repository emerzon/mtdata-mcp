"""Models compared on past bars before one of them answers."""

from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast import barrier_backtest, barrier_selection
from mtdata.forecast.barrier_selection import (
    bars_to_compare,
    model_scores,
    performance_weights,
)
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import FREE, RESEARCH, climb, walk

COMPARE = {"selection_mode": "walk_forward"}
LEVELS = {"tp_min": 0.4, "tp_max": 0.4, "sl_min": 0.4, "sl_max": 0.4}


@pytest.fixture(autouse=True)
def tick_size(monkeypatch):
    monkeypatch.setattr("mtdata.forecast.barrier_backtest.get_tick_size", lambda symbol: 0.0001)


def _pair(**request):
    return forecast_barrier_hit_probabilities("BTCUSD", method="auto", tp_pct=0.4, sl_pct=0.4, **RESEARCH, **request)


def _search(method="auto", **request):
    params = {**FREE, **LEVELS, "viable_only": False, **request.pop("params", {})}
    return forecast_barrier_optimize("BTCUSD", method=method, params=params, **RESEARCH, **request)


def test_penalizes_unstable_performance_and_sparse_regime():
    rows = [{"probabilities": {"tp": 0.9, "sl": 0.1, "timeout": 0}, "outcome": label,
             "ambiguous": False, "regime": "high", "net_return_pct": 0} for label in ["tp"]*30 + ["sl"]*30]
    scores = model_scores(rows, "low")
    assert scores["regime_brier"] is None
    assert scores["half_brier_gap"] > 1
    assert scores["penalized_loss"] > scores["brier_score"]
    weights = performance_weights({"status": "validated", "scores": {
        "stable": {"penalized_loss": 0.3}, "unstable": scores,
    }})
    assert weights["stable"] > weights["unstable"] >= 0.1
    assert np.isclose(sum(weights.values()), 1)


def test_auto_takes_the_most_accurate_model_without_a_comparison(market):
    market(walk(sigma=0.004))
    for result in (_pair(), _search()):
        assert (result["method"], result["method_requested"]) == ("mc_gbm_bb", "auto")
        assert "historical tests" in result["auto_reason"] and "model_selection" not in result
    # It accepts only settings that all its models use.
    assert _pair(params={"drift_mode": "zero"})["trend"]["used_pct_per_bar"] == 0
    assert _pair(params={"n_states": 3})["error_code"] == "unknown_parameter"


def test_both_tools_compare_the_same_models(market):
    # Only a model that keeps the whole trend can predict this steady climb.
    market(climb(500, candles=True))
    given = {**COMPARE, "drift_mode": "historical"}
    for result in (_pair(horizon=3, params=given), _search(horizon=3, params=given)):
        evidence = result["model_selection"]
        assert evidence["status"] == "validated" and evidence["steps"] == 60
        assert evidence["selected"] == result["method"] and len(evidence["scores"]) == 3


def test_a_comparison_loads_more_bars_but_does_not_shorten_the_history_of_the_answer(market):
    """The answer once came from 500 bars instead of 2,000 after the comparison."""
    frame = walk(3000, candles=True)
    state = market(frame)
    result = _pair(params=COMPARE)
    assert state.loads[0][0] == bars_to_compare("H1", 12) == 2000 + 60 * 12
    assert result["history_bars_used"] == 2000
    assert result["model_selection"]["lookback"] == 2000 and result["model_selection"]["steps"] == 60
    plain = _pair()
    if result["method"] == plain["method"]:
        assert result["ev_pct"] == plain["ev_pct"]


def test_the_comparison_learns_from_as_much_as_the_live_answer(market):
    frame = walk(2800, candles=True)
    market(frame)
    seen = []
    learn = barrier_backtest.learn

    def watched(method, params, history, horizon, **settings):
        seen.append(len(history.closes))
        return learn(method, params, history, horizon, **settings)

    with patch("mtdata.forecast.barrier_backtest.learn", side_effect=watched):
        _pair(params=COMPARE)
    assert set(seen) == {2000}


def test_today_and_the_test_points_are_compared_over_as_many_bars(market):
    """On short bars, the regime of today came from up to 40,320 bars and that of each test point from 2,000."""
    market(walk(8800, seconds=300, candles=True))
    seen = []

    def watched(prices):
        seen.append(len(prices))
        return "normal"

    with patch.object(barrier_backtest, "volatility_regime", watched), patch.object(barrier_selection, "volatility_regime", watched):
        result = _pair(timeframe="M5", params=COMPARE)
    assert result["model_selection"]["lookback"] == 8064 and set(seen) == {2000}


@pytest.mark.parametrize(("frame", "horizon", "words"), [
    (walk(500, candles=True), 20, "there are too few bars for it"),
    (walk(2800), 12, "there are too few bars for it"),  # closes alone do not show touches
])
def test_a_comparison_that_decides_nothing_says_why(market, frame, horizon, words):
    market(frame)
    for result in (_pair(horizon=horizon, params=COMPARE), _search(horizon=horizon, params=COMPARE)):
        assert result["method"] == "mc_gbm_bb"
        warning = next(text for text in result["warnings"] if "comparison on past bars" in text)
        assert words in warning and warning.endswith("Used mc_gbm_bb.")


def test_a_comparison_without_a_better_model_keeps_the_default(market):
    market(walk(2800, candles=True))
    poor = {"brier_skill": -0.01, "penalized_loss": 1.0}
    with patch.object(barrier_selection, "model_scores", side_effect=lambda rows, regime: {**poor}):
        result = _pair(params=COMPARE)
    assert (result["method"], result["model_selection"]["reason"]) == ("mc_gbm_bb", "no_skill_over_base_rate")
    assert any("no model was better than the usual frequencies" in text for text in result["warnings"])


def test_a_comparison_leaves_out_trades_with_an_unknown_order(market):
    """Such a trade is neither a win nor a loss, and no model can forecast it."""
    frame = walk(2800, candles=True)
    # The first bar after some test points reaches both levels.
    wide = frame.index[-60 * 12::60]
    frame.loc[wide, "high"] *= 1.02
    frame.loc[wide, "low"] *= 0.98
    market(frame)
    evidence = _pair(params=COMPARE, same_bar_policy="neutral")["model_selection"]
    assert "errors" not in evidence and len(evidence["scores"]) == 3


def test_a_performance_ensemble_needs_complete_evidence(market):
    given = {"ensemble_agg": "performance", "n_sims": 200, "drift_mode": "historical"}
    market(climb(500))
    fallback = _search("ensemble", horizon=3, params=given)
    assert fallback["ensemble"]["agg"] == "median" and fallback["model_selection"]["status"] == "fallback"
    assert any("Used the median of the models." in text for text in fallback["warnings"])
    market(climb(500, candles=True))
    result = _search("ensemble", horizon=3, params=given)
    assert result["ensemble"]["agg"] == "weighted_mean" and result["model_selection"]["steps"] == 60
    assert np.isclose(sum(result["ensemble"]["weights"].values()), 1)


def test_every_reason_for_a_fallback_has_words():
    evidence = {"status": "fallback"}
    for reason in barrier_selection._FALLBACKS:
        text = barrier_selection.fallback_warning({**evidence, "reason": reason}, "mc_gbm_bb")[0]
        assert reason not in text and text.startswith("The comparison on past bars decided nothing, because")
    assert barrier_selection.fallback_warning(None, "mc_gbm_bb") == []
