"""A past trend is no reason to trade, and the reason given must be the one that applies."""

import pytest

from mtdata.forecast.barrier_verdict import judge
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities

from ._helpers import FREE, SHARED, walk


def _judge(ev=0.05, **changes):
    request = {
        "ev_error": 0.0, "cost": 0.01, "prob_tp": 0.4, "prob_open": 0.2, "trend_basis": "past", "t_value": 3.0,
        **changes,
    }
    return judge(ev=ev, **request)


def test_a_past_trend_leads_to_a_review_at_most():
    clear = _judge()
    assert (clear.viable, clear.recommendation) == (True, "review")
    assert "past trend" in clear.reason and "t = 3.0" in clear.reason
    # Chance alone explains this one.
    weak = _judge(t_value=1.9)
    assert (weak.viable, weak.recommendation) == (False, "avoid")
    assert "chance" in weak.reason
    assert _judge(t_value=-1.9).viable is False


def test_only_a_trend_from_the_user_leads_to_a_trade():
    assert _judge(trend_basis="given", t_value=0.1).recommendation == "trade"
    open_costs = _judge(trend_basis="given", missing_costs=["commission", "slippage"])
    assert open_costs.recommendation == "review"
    assert "commission and slippage are not included" in open_costs.reason
    learned = _judge(trend_basis="given", assumed_costs=["slippage"])
    assert learned.recommendation == "review" and "but slippage is assumed. Set what you really pay." in learned.reason
    assert _judge(trend_basis="given", prob_open=0.7).recommendation == "review"


@pytest.mark.parametrize(("changes", "words"), [
    ({"ev": -0.03}, ["Loses 0.03%", "0.02% because the trend runs against it", "0.01% for costs"]),
    ({"ev": -0.004}, ["Loses 0.004%", "the trend brings 0.006%", "costs take 0.01%"]),
    ({"trend_basis": "none", "ev": -0.01}, ["Without a trend", "loses its costs of 0.01%"]),
    ({"ev_error": 0.04}, ["error of the simulation"]),
    ({"prob_tp": 0.02}, ["Reaches its target in only 2%"]),
    ({"ev": -5, "cost": 2, "unit": "pips"}, ["Loses 5 pips", "3 pips because", "2 pips for costs"]),
])
def test_the_reason_names_what_speaks_against_a_pair(changes, words):
    verdict = _judge(**changes)
    assert verdict.recommendation == "avoid" and not verdict.viable
    for part in words:
        assert part in verdict.reason


def test_old_bars_block_every_recommendation(market, monkeypatch):
    """A live quote alone is not enough: the model has to know the last hours as well."""
    market(walk(1500), bid=100.0, ask=100.0)
    monkeypatch.setattr(f"{SHARED}._history_freshness_context", lambda frame, timeframe, **_: {"history_policy_ok": False})
    given = {"mu": 2.0}
    for result in (
        forecast_barrier_hit_probabilities("BTCUSD", tp_pct=0.8, sl_pct=0.6, params=given),
        forecast_barrier_optimize("BTCUSD", params={**FREE, **given}),
    ):
        assert result["recommendation"] == "avoid" and result["execution_blockers"] == ["model_history_outside_policy"]
        assert result["warnings"] == [
            {"code": "model_history_outside_policy", "message": "The last bars are too old for a live trade."},
        ]


def test_without_costs_the_reason_does_not_mention_any():
    assert "cost" not in _judge(ev=-0.02, cost=0).reason


def test_the_needed_trend_would_just_pay_the_costs(market):
    frame = walk(1500, growth=2e-4)
    last = float(frame.close.iloc[-1])
    market(frame, bid=last, ask=last * 1.0004)
    levels = {"tp_pct": 0.6, "sl_pct": 0.5, "horizon": 12}
    for direction in ("long", "short"):
        result = forecast_barrier_hit_probabilities("BTCUSD", direction=direction, **levels)
        trend = result["trend"]
        assert trend["needed_pct_per_bar"] * (1 if direction == "long" else -1) > 0
        assert trend["used_pct_per_bar"] == pytest.approx(trend["past_pct_per_bar"] / 4)
        # Feeding the needed trend back leaves next to nothing, compared with the costs.
        needed = trend["needed_pct_per_bar"] / 100 - (result["volatility_pct_per_bar"] / 100) ** 2 / 2
        paid = forecast_barrier_hit_probabilities(
            "BTCUSD", direction=direction, params={"mu": needed * 8760}, **levels,
        )
        assert abs(paid["ev_pct"]) < 0.05 * abs(result["ev_without_trend_pct"])


def test_both_tools_judge_the_same_pair_alike(market):
    frame = walk(1500, growth=3e-4, seed=1)
    last = float(frame.close.iloc[-1])
    market(frame, bid=last, ask=last)
    one = {"tp_min": 0.8, "tp_max": 0.8, "sl_min": 0.6, "sl_max": 0.6, "tp_steps": 1, "sl_steps": 1}
    verdicts = {}
    for given in ({}, {"mu": 2.0}, {"drift_mode": "zero"}):
        for costs in ({}, {"commission_bps": 0, "slippage_bps": 0}):
            pair = forecast_barrier_hit_probabilities("BTCUSD", tp_pct=0.8, sl_pct=0.6, params=given, **costs)
            search = forecast_barrier_optimize("BTCUSD", params={**one, **costs, **given})
            assert search["best"]["ev"] == pytest.approx(pair["ev_pct"])
            assert search["best"]["ev_without_trend"] == pytest.approx(pair["ev_without_trend_pct"])
            assert search["trend"] == pytest.approx(pair["trend"])
            assert search["status_reason"] == pair["verdict"]
            assert search["recommendation"] == pair["recommendation"]
            verdicts[(*given, *costs)] = pair["recommendation"]
    # Costs that nobody named are only assumed, and so nothing is recommended with them.
    assert (verdicts["mu",], verdicts["mu", "commission_bps", "slippage_bps"]) == ("review", "trade")
