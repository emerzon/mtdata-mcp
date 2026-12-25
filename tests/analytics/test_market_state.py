"""The present volatility and trend on made-up markets."""

import numpy as np
import pytest

from mtdata.analytics.market_state import (
    FEWEST_RETURNS,
    compare,
    garch_state,
    trend,
    volatility_now,
)


@pytest.mark.parametrize(("percentile", "name"), [(0, "calm"), (33, "calm"), (34, "normal"), (66, "normal"), (67, "volatile"), (100, "volatile")])
def test_thirds_have_names(percentile, name):
    others = np.arange(100.0)
    assert compare(percentile - 0.5, others).name == name


def test_a_volatility_that_never_changes_is_normal():
    assert compare(1.0, np.ones(50)) == (1.0, 50.0)


@pytest.mark.parametrize(("size", "name"), [(0.3, "calm"), (3.0, "volatile")])
def test_the_newest_20_bars_are_compared_with_the_500_before(size, name):
    rng = np.random.default_rng(3)
    returns = np.concatenate([rng.normal(0, 50, 100), rng.normal(0, 1, 500), rng.normal(0, size, 20)])
    now = volatility_now(returns)
    assert now.name == name
    assert now.per_bar == pytest.approx(np.sqrt(np.mean(returns[-20:] ** 2)))
    assert now.percentile == pytest.approx(0 if size < 1 else 100, abs=1)


def test_a_short_history_is_compared_with_what_there_is():
    returns = np.random.default_rng(1).normal(0, 1, FEWEST_RETURNS)
    assert 0 <= volatility_now(returns).percentile <= 100


def test_random_steps_rarely_look_like_a_trend():
    """With a limit of 0.35 for the efficiency, next to no window was a trend, whatever the market did."""
    rng = np.random.default_rng(7)
    walks = [trend(rng.standard_t(4, 160)) for _ in range(1500)]
    assert np.mean([walk.direction != "none" for walk in walks]) == pytest.approx(0.045, abs=0.02)
    # What the answer calls chance is chance: every tenth walk goes that far in one of ten walks.
    assert np.mean([walk.by_chance < 0.1 for walk in walks]) == pytest.approx(0.1, abs=0.025)


@pytest.mark.parametrize("bars", [40, 160, 2000])
def test_the_trend_score_is_comparable_for_all_lengths(bars):
    """The old limits crossed at 2,000 bars, so that every long window was "ranging"."""
    rng = np.random.default_rng(bars)
    step = 3 / np.sqrt(bars)
    scores = [trend(rng.normal(step, 1, bars)).score for _ in range(300)]
    assert np.mean(scores) == pytest.approx(3, abs=0.35)
    assert np.std(scores) == pytest.approx(1, abs=0.25)


def test_a_trend_has_a_direction():
    rising = np.random.default_rng(2).normal(0.4, 1, 160)
    assert (trend(rising).direction, trend(-rising).direction) == ("up", "down")
    assert trend(np.zeros(50)) == (0.0, 1.0)


def _garch_market(bars=1500):
    """The returns, and the volatility that follows each of them."""
    rng = np.random.default_rng(5)
    returns, variances, variance = np.empty(bars), np.empty(bars), 1.0
    for bar in range(bars):
        returns[bar] = rng.normal() * np.sqrt(variance)
        variance = variances[bar] = 0.02 + 0.1 * returns[bar] ** 2 + 0.88 * variance
    return 1e-4 * returns, 1e-4 * np.sqrt(variances)


@pytest.mark.parametrize("unit", [1, 1e-3])
def test_garch_finds_the_volatility_after_the_newest_bar(unit):
    """With a fixed factor of 100, the fit stopped too early in 12% of the windows of one-minute returns."""
    returns, volatility = _garch_market()
    state = garch_state(unit * returns)
    assert state.converged
    assert state.level.per_bar == pytest.approx(unit * volatility[-1], rel=0.1)
    assert len(state.path) == len(returns)


def test_garch_reacts_to_the_newest_bar():
    """The volatility that the model gives for a bar does not know the move of that bar."""
    returns, volatility = _garch_market()
    returns = returns[:1000 + int(np.argmin(volatility[1000:]))]
    calm = garch_state(returns).level
    shocked = garch_state(np.append(returns, 8 * calm.per_bar)).level
    assert (calm.name, shocked.name) == ("calm", "volatile")
