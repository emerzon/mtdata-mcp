"""Trend and volatility must fit the symbol, timeframe and hours without manual settings."""

import math
from dataclasses import replace

import numpy as np
import pytest

from mtdata.forecast.barrier_calibration import (
    MODEL_BARS,
    BarHistory,
    bars_to_load,
    path_inputs,
    with_drift,
)
from mtdata.forecast.barrier_model import learn
from mtdata.forecast.barrier_paths import _at_coming_hours

from ._helpers import START

SIMULATORS = ("mc_gbm", "hmm_mc", "garch", "heston", "jump_diffusion", "bootstrap")


def _history(returns, times=None, timeframe="H1", symbol="BTCUSD"):
    closes = 100 * np.exp(np.cumsum(np.r_[0.0, returns]))
    return BarHistory(closes, times, symbol, timeframe)


def _calibrate(returns, times=None, horizon=12, timeframe="H1", **params):
    return path_inputs("mc_gbm_bb", params, _history(returns, times, timeframe), horizon=horizon)


def _average_sigma(scale, times=None, **params):
    """Average over independent histories, so no single draw decides the test."""
    draws = (np.random.default_rng(seed).normal(0, scale) for seed in range(20))
    return np.mean([_calibrate(returns, times, **params).sigma for returns in draws])


def test_default_volatility_follows_recent_bars():
    scale = np.r_[np.full(1500, 0.001), np.full(400, 0.003)]
    assert _average_sigma(scale) == pytest.approx(0.003, rel=0.1)
    assert _average_sigma(scale, volatility_mode="historical") < 0.002


def test_old_bars_still_count_a_little():
    """Their weight fades slowly, so a few calm days do not hide how far prices usually move."""
    scale = np.r_[np.full(1800, 0.003), np.full(200, 0.001)]
    assert 1.05 * 0.001 < _average_sigma(scale) < 0.0025
    # Giving 0.97 as the weight per bar looks at the last bars only.
    assert _average_sigma(scale, ewma_lambda=0.97) == pytest.approx(0.001, rel=0.1)


@pytest.mark.parametrize("last_hour, expected", [(11, 0.004), (23, 0.001)])
def test_default_volatility_anticipates_the_time_of_day(last_hour, expected):
    times = START + 3600 * np.arange(24 * 60 + last_hour + 1)
    scale = np.where((times[1:] % 86_400) // 3600 >= 12, 0.004, 0.001)
    assert _average_sigma(scale, times) == pytest.approx(expected, rel=0.25)
    # Without times it can only average over the whole day.
    assert abs(_average_sigma(scale) / expected - 1) > 0.35


def test_every_coming_bar_gets_the_variance_of_its_hour():
    times = START + 3600.0 * np.arange(24 * 60 + 9)  # the last bar opens at 08:00
    scale = np.where((times[1:] % 86_400) // 3600 >= 12, 0.004, 0.001)
    model = learn("mc_gbm_bb", {}, _history(np.random.default_rng(2).normal(0, scale), times), 6)
    shares = model.inputs.shares
    assert shares.mean() == pytest.approx(1)
    assert shares[3:].min() > 5 * shares[:3].max()
    # So a level is mostly reached in the busy hours, not evenly over the horizon.
    outcome = model.score(100.6, 99.4, anchor=100.0, entry=100.0)
    by_bar = outcome.tp_by_bar[0] + outcome.sl_by_bar[0]
    assert by_bar[2] < 0.05 * by_bar[-1]


def test_volatility_sees_more_bars_than_the_trend():
    assert bars_to_load("H1") == MODEL_BARS and bars_to_load("M1") == 40_320
    returns = np.r_[np.full(3000, 0.001), np.random.default_rng(1).normal(-0.001, 0.002, 1999)]
    history = _history(returns)
    assert history.trend.bars == MODEL_BARS and history.trend.per_bar < 0
    assert len(history.model_closes) == MODEL_BARS
    # A window that the user asks for applies to everything.
    assert history.last(5000).trend.bars == 5000 and history.last(5000).trend.per_bar > 0


@pytest.mark.parametrize("method", SIMULATORS)
def test_every_simulator_keeps_a_quarter_of_the_trend(method):
    if method == "garch":
        pytest.importorskip("arch")
    returns = np.random.default_rng(1).normal(0.001, 0.002, 500)
    history = _history(returns)
    trend = math.log(np.exp(returns).mean())
    for params, growth in (({}, trend / 4), ({"drift_mode": "zero"}, 0.0)):
        model = learn(method, params, history, 12, n_sims=2000, seed=3)
        assert model.inputs.price_drift == pytest.approx(growth)
        np.testing.assert_allclose(model.sample.closes.mean(axis=0), np.exp(growth * np.arange(1, 13)))
    model = learn(method, {"drift_mode": "historical"}, history, 12, n_sims=2000, seed=3)
    assert model.inputs.mu == pytest.approx(returns.mean())
    assert np.log(model.sample.closes[:, -1]).mean() / 12 == pytest.approx(returns.mean(), rel=0.1)


def test_a_volatile_price_gains_on_average_even_if_its_log_return_is_zero():
    """drift_mode=historical keeps the average log return. The average price then grows by half the variance."""
    returns = np.random.default_rng(1).normal(0, 0.03, 500)
    history = _history(returns - returns.mean())
    model = learn("bootstrap", {"drift_mode": "historical"}, history, 12, n_sims=4000, seed=3)
    changes = np.log(model.sample.closes[:, -1])
    assert changes.mean() / 12 == pytest.approx(0, abs=5e-5)
    assert model.price_drift == pytest.approx(changes.var() / 24, rel=0.05) and model.price_drift > 2e-4


@pytest.mark.parametrize("method", SIMULATORS[1:])
def test_other_simulators_expect_the_volatility_of_the_coming_hours(method):
    if method == "garch":
        pytest.importorskip("arch")
    ratios = []
    for last_hour in (11, 23):
        times = START + 3600.0 * np.arange(24 * 50 + last_hour + 1)
        scale = np.where((times[1:] % 86_400) // 3600 >= 12, 0.004, 0.001)
        history = _history(np.random.default_rng(4).normal(0, scale), times)
        closes = learn(method, {}, history, 12, n_sims=2000, seed=3).sample.closes
        ratios.append(np.log(closes[:, -1]).std() / math.sqrt(12))
    assert ratios[0] > 2.5 * ratios[1]


def test_adjusting_for_hours_keeps_the_last_price():
    times = START + 3600.0 * np.arange(24 * 50)
    scale = np.where((times[1:] % 86_400) // 3600 >= 12, 0.004, 0.001)
    history = _history(np.random.default_rng(4).normal(1e-4, scale), times)
    inputs = path_inputs("bootstrap", {}, history, horizon=12)
    adjusted = _at_coming_hours(history.model_closes, inputs)
    assert adjusted[-1] == history.closes[-1]
    # Weekly bars have no hours, so nothing changes.
    weekly = path_inputs("bootstrap", {}, replace(history, timeframe="W1"), horizon=12)
    np.testing.assert_allclose(_at_coming_hours(history.closes, weekly), history.closes)


def test_estimators_distinguish_recent_shock_from_normal_noise():
    returns = np.array([-0.001, 0, 0.001] * 60 + [0.09])
    robust = _calibrate(returns, timeframe="M5", volatility_mode="robust")
    recent = _calibrate(returns, timeframe="M5", volatility_mode="ewma")
    assert robust.sigma < returns.std() < recent.sigma
    trend = math.log(np.exp(returns).mean())
    assert robust.price_drift == pytest.approx(trend / 4)
    fair = _calibrate(returns, drift_mode="zero")
    assert (fair.price_drift, fair.trend_basis) == (0, "none")
    assert fair.mu == pytest.approx(-fair.sigma**2 / 2)
    with pytest.raises(ValueError, match="manual"):
        _calibrate(returns, drift_mode="zero", mu=0.5)


@pytest.mark.parametrize("last_hour, expected", [(11, 0.004), (23, 0.001)])
def test_a_yearly_volatility_is_scaled_to_the_coming_hours(last_hour, expected):
    """volatility_annualized of forecast_volatility_estimate, passed on as sigma, was used as it was for busy and for calm
    hours. Before New York opens, neither of two levels one usual move away was reached in 79% of the cases, not in 37%."""
    times = START + 3600 * np.arange(24 * 400 + last_hour + 1)
    returns = np.random.default_rng(3).normal(0, np.where((times[1:] % 86_400) // 3600 >= 12, 0.004, 0.001))
    average = math.sqrt((0.004**2 + 0.001**2) / 2)
    yearly = average * math.sqrt(8_760)
    assert _calibrate(returns, times, sigma=yearly).sigma == pytest.approx(expected, rel=0.1)
    assert _calibrate(returns, sigma=yearly).sigma == pytest.approx(average)


def test_an_adaptive_trend_keeps_more_of_a_clear_one():
    noise = np.random.default_rng(5).normal(0, 0.001, 1000)
    noise -= noise.mean()
    for t_value, share in ((1, 1 / 2), (3, 9 / 10)):
        returns = noise + t_value * noise.std(ddof=1) / math.sqrt(1000)
        kept = _calibrate(returns, drift_mode="adaptive").price_drift / math.log(np.exp(returns).mean())
        assert kept == pytest.approx(share, abs=0.02)


def test_a_trend_of_the_last_bars_only_is_no_longer_offered():
    """drift_mode=ewma turned the last 30 bars into a trend, far more noise than any other mode."""
    with pytest.raises(ValueError, match="shrunk, adaptive, zero, historical or manual"):
        _calibrate(np.random.default_rng(1).normal(0, 0.001, 200), drift_mode="ewma")


def test_the_past_trend_comes_with_its_t_value():
    returns = np.random.default_rng(5).normal(0, 0.001, 1000)
    flat, rising = _history(returns - returns.mean()), _history(returns - returns.mean() + 1e-4)
    assert abs(flat.trend.t_value) < 0.1
    assert rising.trend.t_value == pytest.approx(1e-4 / (returns.std(ddof=1) / math.sqrt(1000)), rel=0.05)
    assert _history(np.full(50, 0.001)).trend.t_value > 1e6
    assert _history(np.zeros(50)).trend.t_value == 0


def test_only_gbm_takes_its_volatility_from_outside():
    with pytest.raises(ValueError, match="mc_gbm"):
        path_inputs("heston", {"volatility_mode": "ewma"}, _history(np.full(50, 0.001)), horizon=12)


def test_tilting_a_history_changes_only_its_drift():
    prices = _history(np.random.default_rng(5).normal(0.001, 0.002, 300)).closes
    before, after = np.diff(np.log(prices)), np.diff(np.log(with_drift(prices, -0.0004)))
    assert with_drift(prices, -0.0004)[-1] == prices[-1]
    assert after.mean() == pytest.approx(-0.0004)
    np.testing.assert_allclose(after - after.mean(), before - before.mean(), atol=1e-12)


def test_one_extreme_bar_moves_the_default_less_than_ewma():
    calm = np.random.default_rng(4).normal(0, 0.001, 1000)
    shocked = calm.copy()
    shocked[-5] = 0.05
    change = {
        mode: _calibrate(shocked, volatility_mode=mode).sigma / _calibrate(calm, volatility_mode=mode).sigma
        for mode in ("adaptive", "ewma")
    }
    assert 1 < change["adaptive"] < 0.5 * change["ewma"]


def test_flat_history_stays_flat():
    assert _calibrate(np.zeros(100)).sigma == pytest.approx(1e-12)
