"""Changes of volatility on simulated markets, where they are known."""

import time

import numpy as np
import pytest
import ruptures

from mtdata.analytics import volatility_changes as changes

DAY = 86_400


def in_time(returns):
    return changes.changes_as_they_came(returns, 250)


def in_hindsight(returns):
    return changes.changes_in_hindsight(returns, 4)


SEARCHES = pytest.mark.parametrize("search", [in_time, in_hindsight])


def shocks(seed, count, tails):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(count) if tails is None else rng.standard_t(tails, count)


@SEARCHES
@pytest.mark.parametrize("tails", [None, 4])
@pytest.mark.parametrize("factor", [2, 0.5])
def test_a_new_level_of_volatility_is_found(search, tails, factor):
    """The old search found a doubling in 10 to 33% of the cases, and no halving at all."""
    found = 0
    for seed in range(8):
        returns = shocks(seed, 500, tails)
        returns[280:] *= factor
        found += any(abs(place - 280) <= 30 for place in search(returns))
    assert found >= 7


@SEARCHES
@pytest.mark.parametrize("tails", [None, 4])
def test_steady_returns_have_no_change(search, tails):
    """With fat tails, the old search reported a change in 43% of such markets."""
    assert sum(bool(search(shocks(100 + seed, 500, tails))) for seed in range(10)) <= 1


@SEARCHES
def test_one_extreme_move_is_no_change(search):
    returns = shocks(3, 400, None)
    returns[200] = 40
    assert search(returns) == []


@SEARCHES
def test_every_change_is_found_in_its_order(search):
    returns = shocks(5, 900, None)
    returns[300:600] *= 4
    first, second = search(returns)
    assert first == pytest.approx(300, abs=15) and second == pytest.approx(600, abs=15)


@SEARCHES
def test_a_long_calm_is_not_cut_into_pieces(search):
    """Beyond 1,000 bars, the old table forgot the beginning of a run, which looked like a change."""
    assert search(shocks(8, 3_000, None)) == []


@SEARCHES
@pytest.mark.parametrize("returns", [np.zeros(200), np.full(200, 1e-3)])
def test_prices_that_do_not_move_or_move_evenly_do_not_change(search, returns):
    assert search(returns) == []


def test_every_possible_start_counts_until_it_is_unlikely(monkeypatch):
    returns = shocks(11, 1_500, 4)
    returns[700:] *= 1.8
    usual = in_time(returns)
    monkeypatch.setattr(changes, "_STARTS", 10_000)
    assert in_time(returns) == usual != []


def test_the_places_are_those_of_the_built_in_cost():
    for seed, factor in enumerate([0.4, 1, 3]):
        returns = shocks(seed, 260, 4)
        returns[130:] *= factor
        scores = changes._normal_scores(returns)
        built_in = ruptures.Pelt(model="l2", min_size=4, jump=1).fit(scores[:, None])
        assert in_hindsight(returns) == built_in.predict(pen=3 * np.log(260) * scores.var())[:-1]


def test_long_histories_take_no_more_time():
    """The default request on M5 took 47 seconds."""
    returns = shocks(2, 100_000, 4)
    returns[60_000:] *= 2
    begun = time.perf_counter()
    assert in_hindsight(returns) == [pytest.approx(60_000, abs=300)]
    assert time.perf_counter() - begun < 10


def test_a_higher_penalty_finds_fewer_changes():
    returns = shocks(5, 900, None)
    returns[300:600] *= 4
    assert len(changes.changes_in_hindsight(returns, 4, penalty=1e6)) == 0
    assert len(changes.changes_in_hindsight(returns, 4, penalty=1.0)) > 2


def test_two_stretches_need_enough_bars():
    returns = shocks(1, 50, None)
    returns[25:] *= 10
    assert changes.changes_in_hindsight(returns, 26) == []
    assert len(changes.changes_in_hindsight(returns, 20)) == 1


def _sessions(days, seconds=900):
    """Returns that are four times as large between 8 and 16 o'clock, on every day alike."""
    times = 1_704_067_200 + np.arange(days * DAY // seconds + 1) * seconds
    busy = (times[1:] % DAY >= 8 * 3_600) & (times[1:] % DAY < 16 * 3_600)
    return shocks(4, len(times) - 1, None) * np.where(busy, 4, 1), times


def test_sessions_are_no_change_once_their_hours_are_known():
    returns, times = _sessions(28)
    evened, shows_sessions = changes.without_hours(returns, times, 900)
    assert len(in_time(returns[-1_000:])) > 10
    assert in_time(evened[-1_000:]) == [] and not shows_sessions


def test_a_change_is_still_seen_behind_the_sessions():
    returns, times = _sessions(28)
    returns[-400:] *= 2
    evened, _ = changes.without_hours(returns, times, 900)
    assert in_time(evened[-1_000:]) == [pytest.approx(600, abs=20)]


def test_hours_need_a_week_of_bars_and_do_not_matter_from_h1_on():
    returns, times = _sessions(5)
    evened, shows_sessions = changes.without_hours(returns, times, 900)
    assert shows_sessions and np.allclose(evened, returns, rtol=0.2)
    assert changes.without_hours(returns, times, 3_600) == (pytest.approx(returns), False)
    assert (changes.bars_for_hours(900), changes.bars_for_hours(3_600)) == (28 * 96, 0)
