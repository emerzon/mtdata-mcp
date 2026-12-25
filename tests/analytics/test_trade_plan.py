"""Costs and odds of a planned trade."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.trade_plan import Outlook, SidePlan
from mtdata.forecast.barrier_costs import quoted_costs

MOVE = 0.001


def _bars(count: int = 2_500, move: float = MOVE) -> pd.DataFrame:
    closes = 100.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0, move, count)))
    return pd.DataFrame({"time": 1_704_067_200 + 3_600.0 * np.arange(count), "close": closes})


def _plan(
    target: float, stop: float, *, spread: float = 0.0, fees: float = 0.0, long: bool = True,
    bars: Optional[pd.DataFrame] = None,
) -> SidePlan:
    """Exits and spread in typical moves, fees in percent of the price."""
    outlook = Outlook.from_bars(_bars() if bars is None else bars, "BTCUSD", "H1", 12)
    move, sign = outlook.typical_move, 1 if long else -1
    entry = 100.0
    costs = replace(quoted_costs(entry, entry * (1 - sign * spread * move), "live_quote"), commission=fees)
    return SidePlan(costs, entry * (1 - sign * stop * move), entry * (1 + sign * target * move), outlook)


def test_the_typical_move_grows_with_the_root_of_the_horizon():
    short, long = (Outlook.from_bars(_bars(), "BTCUSD", "H1", horizon) for horizon in (4, 16))

    assert short.typical_move == pytest.approx(2 * MOVE, rel=0.15)
    assert long.typical_move == pytest.approx(2 * short.typical_move, rel=0.05)
    # With large moves more frequent than in a normal distribution, 90% lie within 1.6 instead of 1.64 typical moves.
    assert short.usual_range / short.typical_move == pytest.approx(1.587, abs=0.001)


@pytest.mark.parametrize("long", [True, False])
@pytest.mark.parametrize("target, stop, spread", [(1.0, 1.0, 0.0), (1.0, 1.0, 0.3), (0.5, 1.4, 0.1)])
def test_odds_are_those_of_simulated_prices(target, stop, spread, long):
    plan = _plan(target, stop, spread=spread, long=long)
    steps = np.random.default_rng(1).normal(0.0, plan.outlook.typical_move / math.sqrt(1_200), (6_000, 1_200))
    paths = np.cumsum(steps, axis=1) + math.log(plan.costs.closing_price)
    above, below = max(plan.take_profit, plan.stop_loss), min(plan.take_profit, plan.stop_loss)
    up, down = paths >= math.log(above), paths <= math.log(below)
    first_up = np.where(up.any(axis=1), up.argmax(axis=1), 9_999)
    first_down = np.where(down.any(axis=1), down.argmax(axis=1), 9_999)
    seen = [(first_up < first_down).mean(), (first_down < first_up).mean()]

    odds = plan.odds()

    # Prices that are only looked at 1,200 times miss some touches, 2 of 100 or so.
    assert [odds["prob_tp_first"], odds["prob_sl_first"]] == pytest.approx(seen if long else seen[::-1], abs=0.03)
    assert odds["prob_no_hit"] == pytest.approx((first_up == first_down).mean(), abs=0.05)


def test_the_target_has_to_come_first_more_often_the_more_a_trade_costs():
    plan = _plan(1.0, 0.5, fees=0.05)
    win, loss = 100 * (plan.take_profit / 100 - 1), 100 * (1 - plan.stop_loss / 100)

    assert _plan(1.0, 0.5).odds()["breakeven_win_rate"] == pytest.approx(1 / 3, abs=0.001)
    assert plan.odds()["breakeven_win_rate"] == pytest.approx((loss + 0.05) / (win + loss), abs=0.001)


def test_costs_are_compared_with_the_loss_at_the_stop():
    plan = _plan(0.5, 1.0, spread=0.2, fees=0.02)

    assert plan.cost_share == pytest.approx((plan.costs.spread + 0.02) / (100 * plan.outlook.typical_move))
    assert plan.cost_share == pytest.approx(0.2 + 0.02 / 0.35, abs=0.02)


def test_an_exit_inside_the_spread_has_no_odds():
    assert _plan(1.0, 0.2, spread=0.3).odds() == {}


@pytest.mark.parametrize("target, stop, target_text, stop_text", [
    (2.0, 1.0, "(2.0 typical moves) in about 5%", "(1.0) in about 27%"),
    (1.0, 3.0, "(1.0 typical moves) in about 27%", "(3.0) in about 1%"),
    (0.1, 9.0, "(0.1 typical moves) in about 90%", "(9.2) in less than 1%"),
])
def test_far_exits_get_a_sentence_instead_of_numbers(target, stop, target_text, stop_text):
    odds = _plan(target, stop).odds()

    assert not any(name.startswith("prob_") for name in odds)
    assert target_text in odds["odds"] and stop_text in odds["odds"]
    assert odds["breakeven_win_rate"] == pytest.approx(stop / (stop + target), abs=0.02)


def test_near_exits_are_not_out_of_reach_of_a_price_that_moves_in_jumps():
    """The exact odds count on many small moves instead, and said 0.00000002."""
    moves = np.where(np.arange(2_500) % 50, 0.0, 0.01) * np.random.default_rng(3).choice([-1, 1], 2_500)
    bars = _bars().assign(close=100.0 * np.exp(np.cumsum(moves)))

    odds = _plan(1.0, 1.0, bars=bars).odds()

    assert "prob_tp_first" not in odds
    assert "(1.0 typical moves) in about 27%" in odds["odds"]


@pytest.mark.parametrize("bars, reason", [
    (_bars(12), "There are 12 complete H1 bars"),
    (_bars().assign(close=100.0), "has not moved"),
])
def test_an_outlook_needs_bars_that_move(bars, reason):
    with pytest.raises(ValueError, match=reason):
        Outlook.from_bars(bars, "BTCUSD", "H1", 12)
