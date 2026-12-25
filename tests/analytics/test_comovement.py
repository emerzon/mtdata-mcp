"""Which moves of two markets are compared, and tests that waves of volatility do not fool."""

import numpy as np
import pytest

from mtdata.analytics.comovement import (
    beside_own_past,
    compare,
    correlate,
    correlations_by_lag,
    detectable_correlation,
    on_grid,
    predictive_link,
    ranked,
)

HOUR, DAY = 3_600, 86_400


def _prices(*columns):
    return np.column_stack(columns).astype(float)


def test_both_moves_of_a_row_cover_the_same_time():
    """One market has no bar at two o'clock, so the other is measured from one to three as well."""
    pair = compare(np.array([0.0, 1, 3, 4]) * HOUR, _prices([100, 110, 121, 121], [50, 55, 60.5, 121]), "pct", HOUR)
    assert pair.values == pytest.approx(_prices([0.1, 0.1, 0.0], [0.1, 0.1, 1.0]))
    assert pair.spans.tolist() == [1, 2, 1] and pair.times.tolist() == [HOUR, 3 * HOUR, 4 * HOUR]


@pytest.mark.parametrize("transform, values", [
    ("log_return", [np.nan, np.nan, np.log(1.5)]), ("pct", [-1.0, np.nan, 0.5]), ("diff", [-10.0, 20.0, 10.0]),
    ("log_level", [np.log(10), np.nan, np.log(20), np.log(30)]), ("level", [10, 0, 20, 30]),
])
def test_a_price_of_zero_gives_no_infinite_move(transform, values):
    pair = compare(np.arange(4.0) * HOUR, _prices([10, 0, 20, 30], [1, 2, 3, 4]), transform, HOUR)
    assert pair.values[:, 0] == pytest.approx(values, nan_ok=True) and np.isfinite(pair.values[:, 1]).all()


@pytest.mark.parametrize("hours, seconds, spans", [
    ([0, 1, 2, 24, 25], HOUR, [1, 1, 22, 1]),  # a night
    ([0, 4, 9, 13], 4 * HOUR, [1, 1, 1]),  # Clocks have changed.
    ([0, 24, 96, 120], DAY, [1, 1, 1]),  # From a day on, Monday follows Friday.
    ([0, 24, 48, 72], 8 * HOUR, [1, 1, 1]),  # A stock has one H8 bar a day.
    ([0, 4, 24, 28, 48, 52, 72, 76], 4 * HOUR, [1] * 7),  # And two H4 bars, whether the first day is whole or not.
    ([4, 24, 28, 48, 52, 72, 76], 4 * HOUR, [1] * 6),
    ([0, 4, 24, 28], 4 * HOUR, [1, 5, 1]),
    ([0, 1, 24, 25, 48], HOUR, [1, 23, 1, 23]),  # Two stocks that share two hours a day: tomorrow is no hour away.
])
def test_moves_over_gaps_span_several_bars_unless_all_bars_are_so_long(hours, seconds, spans):
    prices = _prices(range(1, len(hours) + 1), range(1, len(hours) + 1))
    pair = compare(np.array(hours) * float(HOUR), prices, "diff", seconds)
    assert pair.spans.tolist() == spans


def test_places_on_the_grid_are_bars_apart_in_time():
    times = np.array([0.0, 1, 2, 5, 6]) * HOUR
    moves = on_grid(compare(times, _prices([1, 2, 4, 8, 16], [1, 1, 1, 1, 1]), "diff", HOUR))
    assert moves[:, 0] == pytest.approx([np.nan, 1, 2, np.nan, np.nan, np.nan, 8], nan_ok=True)
    prices = on_grid(compare(times, _prices([1, 2, 4, 8, 16], [1, 1, 1, 1, 1]), "level", HOUR))
    assert prices[:, 0] == pytest.approx([1, 2, 4, np.nan, np.nan, 8, 16], nan_ok=True)


def test_lags_with_too_few_samples_are_left_out():
    grid = np.random.default_rng(1).normal(size=(200, 2))
    grid[np.arange(200) % 20 >= 10] = np.nan  # Ten bars a day, of 20.
    found = correlations_by_lag(grid, 15, least=20)
    assert [row.lag for row in found] == [lag for lag in range(-15, 16) if 100 - 10 * abs(lag) >= 20 or abs(lag) > 12]
    assert [row.samples for row in found if row.lag in (0, 3, 15)] == [100, 70, 45]
    assert [row.lag for row in correlations_by_lag(grid[:10], 15, least=8)] == [-2, -1, 0, 1, 2]


def test_a_wild_night_is_shown_apart_only_if_it_decides():
    rng = np.random.default_rng(2)
    first, second = rng.normal(size=(2, 200))
    times = np.cumsum(np.where(np.arange(201) % 20 == 10, 15, 1)) * float(HOUR)
    nights = np.flatnonzero(np.diff(times) > HOUR)
    calm = compare(times, _prices(np.r_[0, np.cumsum(first)], np.r_[0, np.cumsum(second)]), "diff", HOUR)
    assert correlate(calm, ranks=False, confidence=0.95).keys() == {"correlation", "low", "high", "samples"}
    first[nights] *= 8
    second[nights] = first[nights]
    wild = compare(times, _prices(np.r_[0, np.cumsum(first)], np.r_[0, np.cumsum(second)]), "diff", HOUR)
    row = correlate(wild, ranks=False, confidence=0.95)
    assert row["gap_moves"] == len(nights) == 10 and row["gap_variance_share"] > 0.6
    assert row["correlation"] > 0.6 and abs(row["correlation_without_gaps"]) < 0.2
    assert "gap_moves" not in correlate(wild, ranks=True, confidence=0.95)  # Ten ranks of 200 decide nothing.


def test_the_detectable_correlation_is_found_in_half_of_all_cases():
    lead, found = detectable_correlation(500, 10), 0
    rng = np.random.default_rng(3)
    for _ in range(120):
        first, own = rng.normal(size=(2, 501))
        later = lead * np.r_[0, first[:-1]] + np.sqrt(1 - lead**2) * own
        found += 2 * predictive_link(np.column_stack([first, later])[1:], 0, 5).p_value < 0.05
    assert 0.35 < found / 120 < 0.65


def test_a_link_needs_moves_in_a_row():
    grid = np.random.default_rng(4).normal(size=(300, 2))
    grid[::3] = np.nan  # Never more than two moves in a row, so nothing can be compared with two earlier ones.
    assert predictive_link(grid, 0, 4).lags_tested == 1
    grid[::2] = np.nan
    assert predictive_link(grid, 0, 4) is None
    assert predictive_link(np.random.default_rng(4).normal(size=(4, 2)), 0, 8) is None  # The library refused so few.


def test_the_cause_counts_only_for_what_the_past_of_the_effect_does_not_say():
    """The cause is an echo of the effect itself, and tells nothing that its own last move does not say."""
    rng = np.random.default_rng(5)
    effect = np.zeros(3_000)
    for at in range(1, 3_000):
        effect[at] = 0.3 * effect[at - 1] + rng.normal()
    grid = np.column_stack([effect + 0.5 * rng.normal(size=3_000), effect])
    assert np.corrcoef(grid[:-1, 0], grid[1:, 1])[0, 1] > 0.2
    assert beside_own_past(grid, 0, 1, only_this=True)[0] > 0.05


@pytest.mark.parametrize("bar", [5, 100, 298])
def test_a_price_that_moved_only_once_predicts_nothing(bar):
    """The regression explains what followed perfectly, whatever it was. It claimed links with p=1e-67, or failed."""
    grid = np.random.default_rng(6).normal(size=(300, 2))
    grid[:, 0] = 0.0
    grid[bar, 0] = 3.0
    assert [beside_own_past(grid, cause, lag)[0] for cause in (0, 1) for lag in (1, 2)] == [1.0] * 4


def test_a_wild_price_that_is_gone_after_a_bar_predicts_nothing():
    """HC3 errors take two extreme moves for proof. They found links in 32 of these 60 cases."""
    found = 0
    for seed in range(60):
        grid = np.random.default_rng(seed).standard_t(4, (300, 2))
        grid[100:102, 0] += [1_000, -1_000]
        found += predictive_link(grid, 0, 5).p_value < 0.05
    assert found <= 3


@pytest.mark.parametrize("transform", ["log_return", "diff"])
@pytest.mark.parametrize("factor", [1.0, 0.1, 3.0])
def test_a_price_and_a_multiple_of_it_do_not_predict_each_other(factor, transform):
    """Their moves differ by rounding only, and the regression took that for a link with p=0."""
    price = 100 * np.exp(1e-3 * np.cumsum(np.random.default_rng(7).normal(size=501)))
    grid = on_grid(compare(np.arange(501.0) * HOUR, _prices(price, factor * price), transform, HOUR))
    assert [predictive_link(grid, cause, 5).p_value for cause in (0, 1)] == [1.0, 1.0]


def test_ranks_keep_unknown_moves_unknown():
    assert ranked(np.array([[3.0], [np.nan], [1.0], [500.0]]))[:, 0] == pytest.approx([2, np.nan, 1, 3], nan_ok=True)
