"""Phases of simulated markets, where the volatility of every bar is known."""

import numpy as np
import pytest

from mtdata.analytics import volatility_phases as phases


def market(bars=1_000, *, stays=0.97, sizes=(1e-3, 3e-3), seed=1):
    """Returns that switch between volatilities, and the state of each."""
    rng, state = np.random.default_rng(seed), np.zeros(bars, dtype=int)
    for bar in range(1, bars):
        state[bar] = state[bar - 1] if rng.random() < stays else rng.integers(len(sizes))
    return rng.normal(0, np.asarray(sizes)[state]), state


def hidden(returns, most=2):
    return phases.hidden_markov(returns, most, "filtered", 80)


METHODS = {
    "hmm": hidden,
    "gmm": lambda returns: phases.mixture(returns, 2),
    "ms_ar": lambda returns: phases.switching_autoregression(returns, 2, 1, "filtered", 100),
    "clustering": lambda returns: phases.clusters(returns, 2, 20),
    "spectral": lambda returns: phases.clusters(returns, 2, 20, algorithm="spectral"),
}


@pytest.mark.parametrize(("method", "share"), [("hmm", 0.85), ("gmm", 0.75), ("ms_ar", 0.85), ("clustering", 0.7), ("spectral", 0.7)])
@pytest.mark.parametrize("unit", [1, 1e-3])
def test_states_are_numbered_from_the_calmest(method, share, unit):
    """The second unit has returns as small as those of M1. For 49 to 100% of such bars, clustering had no state."""
    returns, state = market()
    found = METHODS[method](unit * returns)
    np.testing.assert_allclose(found.sizes, unit * np.array([1e-3, 3e-3]), rtol=0.3)
    known = found.state >= 0
    assert np.mean(known) > 0.97
    assert np.mean(found.state[known] == state[known]) > share
    if found.likely is not None:
        np.testing.assert_allclose(found.likely[known].sum(axis=1), 1, atol=1e-6)


def test_lasting_phases_are_told_from_mixed_returns():
    """What was called reliability was as high for shuffled returns as for real ones."""
    returns, _ = market()
    real, shuffled = hidden(returns), hidden(np.random.default_rng(1).permutation(returns))
    assert real.lasts is True and shuffled.lasts is not True
    # A state stays with 97%, or comes back at once in half of the other cases.
    assert real.typical_bars == pytest.approx([67, 67], rel=0.6)
    assert phases.mixture(returns, 2).lasts is None


def test_a_market_without_phases_has_one_state():
    returns = np.random.default_rng(3).normal(0, 1e-3, 800)
    assert len(hidden(returns, 3).sizes) == len(phases.mixture(returns, 3).sizes) == 1
    assert hidden(returns, 3).lasts is None


def test_the_number_of_states_is_a_maximum():
    """Two states that were three times as different in volatility were thrown away because three had been asked for."""
    returns, state = market()
    found = hidden(returns, 4)
    assert len(found.sizes) == 2
    assert np.mean(found.state == state) > 0.85


def test_three_levels_are_found():
    returns, _ = market(3_000, stays=0.98, sizes=(1e-3, 3e-3, 9e-3))
    np.testing.assert_allclose(hidden(returns, 3).sizes, [1e-3, 3e-3, 9e-3], rtol=0.2)


def test_returns_of_zero_are_no_kind_of_their_own():
    """On M1, prices often stay the same. Their state would have next to no volatility."""
    returns = np.random.default_rng(3).normal(0, 1e-4, 800)
    returns[::4] = 0
    assert phases.mixture(returns, 2).sizes.min() > 0.02 * returns.std()


def test_clustering_says_if_there_are_too_few_windows():
    with pytest.raises(ValueError, match="Only 1 windows of 20 bars have features, too few for 2 clusters"):
        phases.clusters(np.random.default_rng(1).normal(size=20), 2, 20)


def test_a_new_phase_needs_some_bars():
    path, waiting_for, waited = phases.confirmed(np.array([0, 0, 1, 0, 1, 1, 1, 0, 0]), 3)
    assert (path.tolist(), waiting_for, waited) == ([0, 0, 0, 0, 0, 0, 1, 1, 1], 0, 2)
    assert phases.confirmed(np.array([0, 1, 1]), 1) == (pytest.approx([0, 1, 1]), None, 0)


def test_volatility_that_climbs_through_the_states_ends_the_calm():
    """The count began anew with every further state, so the label stayed calm while the volatility was at its highest."""
    path = phases.confirmed(np.array([0, 0, 1, 1, 2, 3, 3]), 4).state
    assert path.tolist() == [0, 0, 0, 0, 0, 3, 3]


def test_bars_without_a_state_are_no_phase():
    path, waiting_for, _ = phases.confirmed(np.array([-1, -1, 0, 1, -1, 1, 1, -1]), 2)
    assert path.tolist() == [-1, -1, 0, 0, -1, 0, 1, -1]
    assert waiting_for is None
    assert phases.spells(path) == [(0, 2, 3), (0, 5, 5), (1, 6, 6)]


@pytest.mark.parametrize(("count", "names"), [(2, ["calm", "volatile"]), (3, ["calm", "normal", "volatile"]), (4, ["level_1_of_4", "level_2_of_4", "level_3_of_4", "level_4_of_4"])])
def test_names_go_from_calm_to_volatile(count, names):
    assert phases.names(count) == names
