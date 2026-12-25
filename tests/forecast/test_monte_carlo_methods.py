"""The forecasts of mc_gbm (a random walk), and the market phases of hmm_mc."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from mtdata.forecast.methods.monte_carlo import MarketPhaseMethod, RandomWalkMethod
from mtdata.forecast.monte_carlo import simulate_gbm_mc
from tests.forecast.methods._bars import MONDAY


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


def _phases(series, *, params=None, **settings):
    return MarketPhaseMethod().forecast(series, 4, 1, params or {}, **settings).metadata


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


@pytest.mark.parametrize("quantity", ["price", "return"])
def test_the_market_phases_say_what_the_market_does_now(moves, quantity):
    wild, calm = (
        _phases(pd.Series(part) if quantity == "return" else _prices(np.r_[0, part]), quantity=quantity)["market_phases"]
        for part in (moves, moves[:745])
    )
    for quiet, busy in (wild, calm):
        assert quiet["volatility_pct_per_bar"] == pytest.approx(0.05, rel=0.1)
        assert quiet["probability_now"] + busy["probability_now"] == pytest.approx(1)
    quiet, busy = wild
    assert busy["volatility_pct_per_bar"] == pytest.approx(0.3, rel=0.2)
    assert busy["probability_now"] > 0.85


def test_the_forecast_is_the_last_price(moves):
    prices = _prices(moves)
    result = MarketPhaseMethod().forecast(prices, 4, 1, {}, ci_alpha=0.1)
    np.testing.assert_array_equal(result.forecast, prices.iloc[-1])
    np.testing.assert_array_equal(MarketPhaseMethod().forecast(pd.Series(moves), 4, 1, {}, quantity="return").forecast, 0)
    # The simulated range was worse than the one from recent volatility.
    assert result.ci_values is None


def test_a_history_with_one_phase_says_so():
    # The answer was a phase that lasts 1000000 bars, with a probability of 1.
    answer = _phases(_prices(np.random.default_rng(3).normal(0, 0.002, 800)))
    assert answer == {
        "market_phases": [{"volatility_pct_per_bar": pytest.approx(0.2, rel=0.1)}],
        "warnings": ["This history shows no separate calm and wild phases."],
    }
    assert _phases(pd.Series(np.full(100, 3.75))) == {}


def test_how_long_a_phase_lasts_is_told_only_if_it_has_ended_before(moves):
    # Durations of up to 937 bars were claimed from 1,000 bars.
    assert all("average_bars" not in phase for phase in _phases(_prices(moves))["market_phases"])
    rng = np.random.default_rng(5)
    changing = np.concatenate([rng.normal(0, size, bars) for size, bars in [(0.0005, 60), (0.003, 20)] * 10])
    calm, wild = _phases(_prices(changing))["market_phases"]
    assert 40 < calm["average_bars"] < 90
    assert 12 < wild["average_bars"] < 30


def test_a_phase_is_no_time_of_the_day():
    # Afternoons move four times as much as the rest of the day, and nothing else happens.
    opened = MONDAY + 3_600.0 * np.arange(1_001)
    busy = np.where(np.isin(opened[1:] % 86_400 // 3_600, (13, 14, 15, 16)), 4.0, 1.0)
    prices = _prices(np.r_[0, np.random.default_rng(6).normal(0, 0.0005, 1_000) * busy])
    assert len(_phases(prices)["market_phases"]) == 2
    assert len(_phases(prices, opened=opened, seconds=3_600)["market_phases"]) == 1


def test_changes_in_another_unit_are_not_called_percent():
    changes = pd.Series(np.random.default_rng(7).normal(0, 250.0, 500))
    (phase,) = _phases(changes, quantity="return", relative=False)["market_phases"]
    assert phase == {"volatility_per_bar": pytest.approx(250, rel=0.1)}


@pytest.mark.parametrize("states", [0, 7, 2.5])
def test_an_impossible_number_of_phases_is_refused(moves, states):
    with pytest.raises(ValueError, match="n_states"):
        _phases(_prices(moves), params={"n_states": states})


def test_phases_need_values_above_zero():
    with pytest.raises(ValueError, match="need values above 0"):
        _phases(pd.Series([1.0, -1.0, 2.0]))
