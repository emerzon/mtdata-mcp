"""Trades on simulated prices must describe trades that could really happen."""

import itertools
import math
from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast import barrier_paths
from mtdata.forecast.barrier_calibration import BarHistory
from mtdata.forecast.barrier_model import learn
from mtdata.forecast.barrier_paths import PathSample

from ._helpers import SIMULATORS, by_the_clock, walk

METHODS = ("mc_gbm", "hmm_mc", "garch", "bootstrap", "heston", "jump_diffusion")


def _trade(closes, tp, sl, *, entry=100.0, cost=0.0, **sample):
    paths = PathSample(np.asarray(closes, dtype=float) / 100, **sample)
    return paths.score(anchor=100.0, entry=entry, tp=np.atleast_1d(tp), sl=np.atleast_1d(sl), cost=cost)


def _coin_flips(steps=8):
    """All equally likely paths of a fair walk: every exit rule earns exactly nothing."""
    return 100.0 + np.cumsum(list(itertools.product((-1.0, 1.0), repeat=steps)), axis=1)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(("tp", "sl"), [(0.5, 2.5), (2.5, 0.5), (1.5, 1.5), (3.5, 1.5)])
def test_exits_seen_at_closes_keep_a_fair_game_fair(side, tp, sl):
    outcome = _trade(_coin_flips(), 100 + side * tp, 100 - side * sl)
    assert outcome.ev[0] == pytest.approx(0, abs=1e-12)
    # Filling at the level instead would invent a profit for a stop that is closer than the target.
    if sl < tp:
        assert outcome.prob_tp[0] * tp - outcome.prob_sl[0] * sl + 100 * outcome.ev_open[0] > 0.05


def test_paths_with_touches_between_closes_fill_at_the_level():
    draws = np.zeros((1, 2))  # every possible touch happens
    outcome = _trade([[100.5, 101.7]], 101, 98, sigma=np.full(2, 0.001), draws=draws)
    assert (outcome.prob_tp[0], outcome.ev[0]) == (1, pytest.approx(0.01))


def test_a_bar_that_reaches_both_levels_counts_as_a_loss():
    outcome = _trade([[100.0]], 103.5, 96.5, sigma=np.array([0.01]), draws=np.zeros((1, 1)))
    assert (outcome.prob_tp[0], outcome.prob_sl[0]) == (0, 1)


def test_more_seeds_add_paths():
    history = BarHistory.from_frame(walk(), "BTCUSD", "H1")
    paths = learn("bootstrap", {}, history, 4, n_sims=50, seed=1, n_seeds=3).sample.closes
    assert len(paths) == 150 and not np.array_equal(paths[:50], paths[50:100])


def test_gap_aware_stops_fill_beyond_the_stop_but_targets_at_their_level():
    fixed, careful = (
        _trade([[95.0]], 101, 99, sigma=np.array([0.01]), draws=np.zeros((1, 1)), gap_aware_stops=gaps)
        for gaps in (False, True)
    )
    assert (fixed.ev[0], careful.ev[0]) == (pytest.approx(-0.01), pytest.approx(-0.05))
    target = _trade([[105.0]], 101, 99, gap_aware_stops=True)
    assert target.ev[0] == pytest.approx(0.01)


def test_a_trade_that_reaches_no_level_is_closed_at_the_horizon():
    outcome = _trade([[100.2, 100.4], [99.7, 99.9]], 101, 99, entry=100.1, cost=0.0002)
    assert outcome.prob_open[0] == 1
    assert outcome.ev[0] == outcome.ev_open[0] == pytest.approx((100.4 + 99.9) / 2 / 100.1 - 1 - 0.0002)


def test_costs_and_mirrored_paths_treat_both_directions_alike():
    closes = np.array([[100.6, 100.8], [100.6, 100.8], [100.6, 100.8], [99.4, 99.2], [99.4, 99.2]])
    long = _trade(closes, 100.5, 99.5, cost=0.0005)
    short = _trade(200 - closes, 99.5, 100.5, cost=0.0005)
    assert long.ev[0] == pytest.approx(short.ev[0])
    free = _trade(closes, 100.5, 99.5)
    assert long.ev[0] == pytest.approx(free.ev[0] - 0.0005)
    assert long.prob_tp[0] == free.prob_tp[0]


@pytest.mark.parametrize("params", [{"drift_mode": "zero"}, {"mu": 5.0}])
def test_paths_of_the_exact_method_know_the_hours_as_well(params):
    """Waiting orders and stops that fill at closes simulate it. Their closes moved alike in calm and busy hours,
    which misstated the odds by up to six points, and by 16 with a trend of the user."""
    history = BarHistory.from_frame(by_the_clock(5), "BTCUSD", "H1")
    trade = {"tp": [100.4, 100.8], "sl": [99.6, 99.4], "anchor": 100.0, "entry": 100.0}
    exact, model = (learn("mc_gbm_bb", params, history, 8, n_sims=20_000, gap_aware_stops=gaps) for gaps in (False, True))
    for paths in (model, model.with_trend(model.price_drift)):
        for name in ("tp_by_bar", "sl_by_bar"):
            np.testing.assert_allclose(getattr(paths.score(**trade), name), getattr(exact.score(**trade), name), atol=0.015)


def test_each_level_is_looked_up_once():
    history = BarHistory.from_frame(walk(), "BTCUSD", "H1")
    model = learn("mc_gbm_bb", {}, history, 6, n_sims=200, gap_aware_stops=True)
    target, stop = map(np.ravel, np.meshgrid(np.linspace(100.4, 101, 5), np.linspace(99, 99.6, 6)))
    look = barrier_paths.level_hits
    with patch(f"{SIMULATORS}.uses_joint", return_value=False), \
         patch(f"{SIMULATORS}.level_hits", side_effect=look) as looked:
        model.score(target, stop, anchor=100.0, entry=100.0)
    assert looked.call_count == 11


@pytest.mark.parametrize("method", METHODS)
def test_no_simulator_turns_volatility_into_profit(method):
    """A price that is not expected to change offers none, however volatile it is."""
    if method == "garch":
        pytest.importorskip("arch")
    returns = walk(1500, seed=3, sigma=0.024)
    returns.loc[1440:, "close"] = returns.close[1440:].iloc[0] * (returns.close[1440:] / returns.close[1440:].iloc[0])**2.5
    history = BarHistory.from_frame(returns, "BTCUSD", "D1")
    model = learn(method, {"drift_mode": "zero"}, history, 12, n_sims=4000, seed=1)
    last = float(history.closes[-1])
    distances = np.array([0.04, 0.1, 0.2])
    target, stop = map(np.ravel, np.meshgrid(distances, distances))
    for side in (1, -1):
        outcome = model.score(last * (1 + side * target), last * (1 - side * stop), anchor=last, entry=last)
        assert np.abs(outcome.ev / outcome.ev_error).mean() < 2.5
        assert abs(outcome.ev.mean()) < 0.0015


def test_the_stated_error_is_the_scatter_between_seeds():
    history = BarHistory.from_frame(walk(1000), "BTCUSD", "H1")
    runs = [
        learn("bootstrap", {}, history, 12, n_sims=1000, seed=seed).score(101.0, 99.5, anchor=100.0, entry=100.0)
        for seed in range(40)
    ]
    scatter = np.std([run.ev[0] for run in runs], ddof=1)
    stated = np.mean([run.ev_error[0] for run in runs])
    assert 0.6 < stated / scatter < 1.7


def test_other_volatility_keeps_the_average_price():
    history = BarHistory.from_frame(walk(1000), "BTCUSD", "H1")
    for method in ("mc_gbm_bb", "bootstrap"):
        model = learn(method, {}, history, 12, n_sims=4000)
        wild = model.with_volatility(1.5)
        assert wild.price_drift == pytest.approx(model.price_drift)
        far = {"tp": 100 * math.exp(1), "sl": 100 * math.exp(-1), "anchor": 100.0, "entry": 100.0}
        calm_square, wild_square = (float(m.score(**far).square[0]) for m in (model, wild))
        assert wild_square / calm_square == pytest.approx(1.5**2, rel=0.02)


def test_the_same_seed_gives_the_same_paths_whatever_its_size():
    history = BarHistory.from_frame(walk(), "BTCUSD", "H1")
    first, second = (learn("bootstrap", {}, history, 4, n_sims=20, seed=seed).sample.closes for seed in (9, 2**32 + 9))
    np.testing.assert_array_equal(first, second)
