"""The exact odds and results of the default model."""

import math

import numpy as np
import pytest

from mtdata.forecast.barrier_analytic import double_barrier_gbm, score_exactly
from mtdata.forecast.barrier_calibration import BarHistory
from mtdata.forecast.barrier_model import learn
from mtdata.forecast.barrier_paths import PathSample

from ._helpers import walk

TP = np.array([100.3, 100.6, 101.5, 99.7, 98.9])
SL = np.array([99.6, 99.8, 99.0, 100.2, 101.4])


def test_symmetric_survival_matches_spectral_solution():
    # Absorbing heat equation on (-1, 1), evaluated at the origin.
    for sigma in (0.15, 0.7, 2.5, 12):
        p = double_barrier_gbm(1, math.e, 1 / math.e, mu=0, sigma=sigma, horizon=1)
        survival = 4 / math.pi * sum(
            (-1)**j / (2*j+1) * math.exp(-((2*j+1) * sigma * math.pi)**2 / 8) for j in range(100)
        )
        assert p["prob_no_hit"] == pytest.approx(survival, abs=1e-12)
        assert p["prob_tp_first"] == pytest.approx(p["prob_sl_first"])


def test_drift_sign_and_extreme_parameters():
    p = double_barrier_gbm(1, math.e, 1 / math.e, mu=0.7, sigma=1, horizon=1)
    assert p["prob_tp_first"] / p["prob_sl_first"] == pytest.approx(math.exp(1.4))
    for sigma in (0, 1e-12, 0.1, 20):
        short = double_barrier_gbm(100, 99, 102, mu=-1e6, sigma=sigma, horizon=12)
        assert short["prob_tp_first"] == pytest.approx(1)
        assert sum(short.values()) == pytest.approx(1)


def test_a_table_of_pairs_gets_the_odds_of_each_pair():
    horizons = np.arange(1, 13)
    table = double_barrier_gbm(100, TP[:, None], SL[:, None], mu=1e-4, sigma=0.002, horizon=horizons)
    for i, (tp, sl) in enumerate(zip(TP, SL)):
        for j, horizon in enumerate(horizons):
            one = double_barrier_gbm(100, tp, sl, mu=1e-4, sigma=0.002, horizon=horizon)
            assert {name: table[name][i, j] for name in one} == pytest.approx(one, abs=1e-15)


def _simulated(mu, sigma, shares, *, count=60_000, steps=4):
    """Bridged paths with several steps per bar, for comparison."""
    rng = np.random.default_rng(8)
    scale = sigma * np.sqrt(np.repeat(shares, steps) / steps)
    # Antithetic pairs keep the noise small.
    noise = rng.standard_normal((count // 2, len(scale)))
    logs = np.cumsum(mu * np.repeat(shares, steps) / steps + scale * np.vstack((noise, -noise)), axis=1)
    return PathSample(np.exp(logs), scale, rng.random(logs.shape))


def test_exact_results_match_a_large_simulation_with_uneven_bars():
    shares = np.array([0.2, 0.3, 2.0, 1.5, 0.8, 1.2])
    mu, sigma, trade = 2e-4, 0.0025, {"anchor": 100.0, "entry": 100.02, "cost": 0.0001}
    exact = score_exactly(tp=TP, sl=SL, mu=mu, sigma=sigma, shares=shares, **trade)
    paths = _simulated(mu, sigma, shares).score(tp=TP, sl=SL, **trade)
    for name in ("prob_tp", "prob_sl"):
        np.testing.assert_allclose(getattr(exact, name), getattr(paths, name), atol=0.008)
    np.testing.assert_allclose(exact.ev, paths.ev, atol=4e-5)
    np.testing.assert_allclose(exact.square, paths.square, rtol=0.02)
    np.testing.assert_allclose(exact.growth, paths.growth, atol=4e-5)
    np.testing.assert_allclose(exact.tp_by_bar, paths.tp_by_bar[:, 3::4], atol=0.008)


def test_costs_move_every_result_by_the_same_amount():
    trade = {"anchor": 100.0, "entry": 100.0, "tp": TP, "sl": SL, "mu": 2e-4, "sigma": 0.0025, "shares": np.ones(6)}
    free, paid = (score_exactly(cost=cost, **trade) for cost in (0.0, 0.003))
    np.testing.assert_allclose(paid.ev, free.ev - 0.003, atol=1e-12)
    np.testing.assert_allclose(paid.square, free.square - 2 * 0.003 * free.ev + 0.003**2, atol=1e-12)


def test_growth_of_an_account_counts_the_risk_of_trades_that_stay_open():
    # Hardly any trade reaches a level this far away, so the account follows the price.
    outcome = score_exactly(
        anchor=100.0, entry=100.0, tp=np.array([300.0]), sl=np.array([30.0]), mu=0.001, sigma=0.03, shares=np.ones(10),
    )
    assert outcome.growth[0] == pytest.approx(0.01, abs=2e-4) and outcome.ev[0] == pytest.approx(0.0146, abs=2e-4)


@pytest.mark.parametrize(("timeframe", "sigma"), [("M5", 0.0003), ("H1", 0.0011), ("D1", 0.0055)])
@pytest.mark.parametrize("horizon", [1, 12, 60])
def test_without_a_trend_every_pair_loses_exactly_its_costs(timeframe, sigma, horizon):
    """No choice of levels turns a price without a trend into a profit."""
    history = BarHistory.from_frame(walk(400, sigma=sigma), "EURUSD", timeframe)
    model = learn("mc_gbm_bb", {"drift_mode": "zero"}, history, horizon)
    move = 100 * model.inputs.sigma * math.sqrt(horizon)
    distances = move * np.array([0.3, 0.5, 1.0, 2.0, 4.0])
    target, stop = map(np.ravel, np.meshgrid(distances, distances))
    spread, fees = move / 20, 0.0001
    for side in (1, -1):
        entry = 100 + side * spread
        outcome = model.score(entry + side * target, entry - side * stop, anchor=100.0, entry=entry, cost=fees)
        np.testing.assert_allclose(outcome.ev, -spread / entry - fees, atol=1e-11)


def test_the_result_grows_with_the_trend_and_the_time_in_trade():
    shares = np.ones(24)
    trade = {"anchor": 100.0, "entry": 100.0, "tp": TP[:3], "sl": SL[:3], "sigma": 0.002, "shares": shares}
    trend = 1e-5
    outcome = score_exactly(mu=trend - 0.002**2 / 2, **trade)
    # That is why a trend and the costs decide, and no pair of levels adds anything of its own.
    np.testing.assert_allclose(outcome.ev, trend * outcome.exposure, rtol=0.02)
