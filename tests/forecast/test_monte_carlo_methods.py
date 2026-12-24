"""The forecasts of mc_gbm (a random walk) and hmm_mc (simulated market phases)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from mtdata.forecast.methods.monte_carlo import RandomWalkMethod, RegimeSimulationMethod
from mtdata.forecast.monte_carlo import simulate_gbm_mc


def _calm_then_wild(calm: int = 700, wild: int = 60) -> np.ndarray:
    rng = np.random.default_rng(4)
    return np.concatenate([rng.normal(0, 0.0005, calm), rng.normal(0, 0.003, wild)])


def _prices(moves: np.ndarray) -> pd.Series:
    return pd.Series(100 * np.exp(np.cumsum(moves)))


@pytest.fixture(scope="module")
def moves() -> np.ndarray:
    return _calm_then_wild()


def _walk(series, horizon=4, *, params=None, **settings):
    return RandomWalkMethod().forecast(series, horizon, 1, params or {}, **settings)


def _phases(series, horizon=4, *, params=None, **settings):
    return RegimeSimulationMethod().forecast(series, horizon, 1, params or {}, **settings)


def test_a_random_walk_does_not_continue_the_past_trend():
    rising = _prices(np.full(200, 0.001))
    result = _walk(rising)
    np.testing.assert_allclose(result.forecast, rising.iloc[-1])
    assert result.ci_values is None


def test_without_an_assumption_the_volatility_is_that_of_the_history():
    walk = _prices(np.random.default_rng(1).normal(0, 0.002, 5_000))
    result = _walk(walk, ci_alpha=0.1)
    assert result.params_used == {"mu": 0.0, "sigma": pytest.approx(0.002, rel=0.05)}
    np.testing.assert_allclose(np.log(result.ci_values[1] / walk.iloc[-1]), 1.645 * 0.002 * np.sqrt(range(1, 5)), rtol=0.05)


def test_an_assumed_trend_and_volatility_have_their_exact_range(moves):
    series, bars = _prices(moves), np.arange(1, 5)
    result = _walk(series, params={"mu": 0.001, "sigma": 0.01}, ci_alpha=0.1)
    middle = series.iloc[-1] * np.exp(0.001 * bars)
    np.testing.assert_allclose(result.forecast, middle)
    half = norm.ppf(0.95) * 0.01 * np.sqrt(bars)
    np.testing.assert_allclose(result.ci_values, [middle * np.exp(-half), middle * np.exp(half)])
    # A simulation of the same walk agrees, apart from its sampling noise.
    paths = simulate_gbm_mc(series.to_numpy(), 4, n_sims=40_000, mu=0.001, sigma=0.01)["price_paths"]
    np.testing.assert_allclose(np.quantile(paths, [0.05, 0.95], axis=0), result.ci_values, rtol=2e-3)


def test_the_returns_of_a_random_walk_have_the_same_range_at_every_bar(moves):
    result = _walk(pd.Series(moves), params={"mu": 0.001, "sigma": 0.01}, quantity="return", ci_alpha=0.1)
    np.testing.assert_allclose(result.forecast, 0.001)
    np.testing.assert_allclose(result.ci_values[1], 0.001 + norm.ppf(0.95) * 0.01)


@pytest.mark.parametrize("params, message", [
    ({"mu": "up"}, "mu must be a number"), ({"mu": None}, "mu must be a number"), ({"mu": np.inf}, "mu must be a number"),
    ({"sigma": 0}, "sigma must be a number above 0"), ({"sigma": True}, "sigma must be a number above 0"),
])
def test_assumptions_have_to_be_numbers(moves, params, message):
    with pytest.raises(ValueError, match=message):
        _walk(_prices(moves), params=params)


def test_a_random_walk_needs_positive_values():
    with pytest.raises(ValueError, match="above 0"):
        _walk(pd.Series([1.0, -1.0]))


def test_the_paths_start_from_the_phase_that_the_market_is_in(moves):
    wild, calm = (_phases(_prices(part), ci_alpha=0.1) for part in (moves, moves[:700]))
    for result, series in ((wild, _prices(moves)), (calm, _prices(moves[:700]))):
        np.testing.assert_array_equal(result.forecast, series.iloc[-1])
        low, high = result.ci_values
        assert (low < result.forecast).all() and (result.forecast < high).all()
        assert (np.diff(high - low) > 0).all()
    width = [(result.ci_values[1] - result.ci_values[0])[0] / result.forecast[0] for result in (calm, wild)]
    assert width[1] > 3 * width[0]
    quiet, busy = wild.metadata["market_phases"]
    assert quiet["volatility_pct_per_bar"] == pytest.approx(0.05, rel=0.1)
    assert busy["volatility_pct_per_bar"] == pytest.approx(0.3, rel=0.2)
    assert busy["probability_now"] > 0.85
    assert quiet["probability_now"] + busy["probability_now"] == pytest.approx(1, abs=2e-3)
    assert quiet["average_bars"] > 100
    # The wild phase has lasted for 60 bars so far, which does not mean that it never ends.
    assert 30 < busy["average_bars"] < 120


def test_the_returns_of_the_phases_have_no_trend(moves):
    result = _phases(pd.Series(moves), quantity="return", ci_alpha=0.1)
    np.testing.assert_array_equal(result.forecast, 0)
    low, high = result.ci_values
    np.testing.assert_allclose(high, norm.ppf(0.95) * 0.003, rtol=0.25)
    np.testing.assert_allclose(low, -high, rtol=0.1)


def test_the_same_seed_gives_the_same_range(moves):
    first, again, other = (
        _phases(_prices(moves), params={"n_sims": 500, "seed": seed}, ci_alpha=0.1).ci_values for seed in (1, 1, 2)
    )
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_a_range_needs_enough_paths(moves):
    few = _phases(_prices(moves), params={"n_sims": 19}, ci_alpha=0.1)
    assert few.ci_values is None
    assert few.metadata["ci_unavailable_reason"] == "A 90% range needs at least 20 paths; there are 19."


def test_a_range_from_a_handful_of_paths_still_contains_the_forecast(moves):
    for seed in range(10):
        result = _phases(_prices(moves), params={"n_sims": 5, "seed": seed}, ci_alpha=0.5)
        assert (result.ci_values[0] <= result.forecast).all() and (result.forecast <= result.ci_values[1]).all()


@pytest.mark.parametrize("params, message", [
    ({"n_states": 0}, "n_states"), ({"n_states": 7}, "n_states"), ({"n_sims": 0}, "n_sims"),
    ({"n_sims": 2.5}, "n_sims"), ({"seed": -1}, "seed"),
])
def test_unusable_simulation_settings_are_refused(moves, params, message):
    with pytest.raises(ValueError, match=message):
        _phases(_prices(moves), params=params)
