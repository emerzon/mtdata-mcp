"""Volatility estimators on numbers whose true variance is known."""

import numpy as np
import pytest

from mtdata.forecast import volatility_models as models
from mtdata.forecast.volatility_catalog import KERNELS

HOUR, DAY = 3_600, 86_400


def _bars(gap=0.0, drift=0.0, count=1_500, steps=1_000):
    """Bars with a variance of 1e-4 inside, and ``gap`` times as much between them."""
    rng = np.random.default_rng(3)
    inside = np.cumsum(rng.normal(drift / steps, 1 / np.sqrt(steps), (count, steps)), axis=1) / 100
    gaps = rng.normal(0, 0.01, count) * np.sqrt(gap)
    opened = np.cumsum(gaps) + np.concatenate(([0.0], np.cumsum(inside[:-1, -1])))
    path = np.column_stack((opened, opened[:, None] + inside))
    return [np.exp(prices) for prices in (opened, path.max(axis=1), path.min(axis=1), path[:, -1])]


def _range_variance(method, prices):
    if method == "yang_zhang":
        return models.yang_zhang_variance(*models.yang_zhang_inputs(*prices))
    return models.range_variances(method, *prices).mean()


@pytest.mark.parametrize("gap", [0.0, 0.5])
@pytest.mark.parametrize("method", ["parkinson", "gk", "rs", "yang_zhang"])
def test_range_estimators_count_moves_inside_and_between_bars(method, gap):
    assert _range_variance(method, _bars(gap=gap)) == pytest.approx((1 + gap) * 1e-4, rel=0.1)


def test_only_some_range_estimators_see_through_a_trend():
    trending = _bars(drift=1.5)
    assert _range_variance("rs", trending) == pytest.approx(1e-4, rel=0.1)
    assert _range_variance("yang_zhang", trending) == pytest.approx(1e-4, rel=0.1)
    assert _range_variance("parkinson", trending) > 1.5e-4


def test_unknown_range_estimator_is_refused():
    with pytest.raises(ValueError, match="Unknown range estimator"):
        models.range_variances("ewma", *_bars(count=3, steps=5))


def test_recent_returns_count_most_and_old_ones_never_vanish():
    weights = models.recency_weights(2_000, 1)
    assert weights.sum() == pytest.approx(1)
    assert (np.diff(weights) > 0).all()
    assert 0.5 < weights[-24:].sum() < 0.7
    assert models.recency_weights(2_000, 48)[-24:].sum() < 0.4


@pytest.mark.parametrize("count", [5, 50, 5_000])
def test_exponential_weights_add_up_to_one_for_any_history(count):
    # Weights that only add up for endless histories understate the variance of short ones.
    weights = models.decay_weights(count, 0.98)
    assert weights.sum() == pytest.approx(1)
    assert weights[-2] / weights[-1] == pytest.approx(0.98)


@pytest.mark.parametrize("kernel", KERNELS)
def test_realized_kernel_removes_moves_that_reverse(kernel):
    rng = np.random.default_rng(5)
    moves = rng.normal(0, 1e-3, 50_000)
    bouncing = moves + np.diff(rng.normal(0, 1e-3, 50_001))
    assert np.mean(bouncing**2) == pytest.approx(3e-6, rel=0.05)
    assert models.realized_kernel_variance(bouncing, kernel=kernel, bandwidth=20) == pytest.approx(1e-6, rel=0.2)
    assert models.realized_kernel_variance(moves, kernel=kernel, bandwidth=20) == pytest.approx(1e-6, rel=0.2)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_weights_fall_from_one_to_zero(kernel):
    weights = [models.kernel_weight(kernel, lag, 9) for lag in range(11)]
    assert weights[0] == 1
    assert weights[-1] == pytest.approx(0)
    assert (np.diff(weights) < 0).all()


def test_realized_kernel_of_a_perfect_bounce_is_not_negative():
    bounce = np.tile([1e-3, -1e-3], 50)
    assert models.realized_kernel_variance(bounce, kernel="bartlett", bandwidth=1) == pytest.approx(0, abs=2e-8)


MONDAY = 1_788_134_400  # 2026-08-31, midnight UTC


def _short_bars(days):
    """Five-minute bars of a market that never closes."""
    return MONDAY + np.arange(days * DAY // 300) * 300.0


def _all_day(first, last):
    return np.arange(first, last, 300.0)


@pytest.mark.parametrize("days", [9, 10])  # The short bars can end at the start, or reach into the bars to forecast.
def test_long_bars_consist_of_the_short_ones_from_their_start_on(days):
    start = MONDAY + 9 * DAY + 5 * HOUR
    times = _short_bars(days) if days > 9 else _all_day(MONDAY, start)
    np.testing.assert_array_equal(models.short_openings(times, start, 3, HOUR, 300), _all_day(start, start + 3 * HOUR))
    np.testing.assert_array_equal(models.short_openings(times, start, 40, DAY, 300)[-1:], [start + 40 * DAY - 300])


@pytest.mark.parametrize("holiday", [None, 18])
def test_short_bars_ahead_skip_a_closed_weekend(holiday):
    times = _short_bars(28)
    day = (times - MONDAY) // DAY
    # The last two hours of the fourth Friday, in a market that closes at 20:00. The third one can have been a holiday.
    start, monday = MONDAY + 25 * DAY + 18 * HOUR, MONDAY + 28 * DAY
    times = times[(day % 7 < 5) & (day != holiday) & (times % DAY < 20 * HOUR) & (times < start)]
    opens = models.short_openings(times, start, 4, HOUR, 300)
    np.testing.assert_array_equal(opens, np.append(_all_day(start, start + 2 * HOUR), _all_day(monday, monday + 2 * HOUR)))


def test_weeks_and_short_histories_do_not_tell_when_bars_open():
    times = _short_bars(20)
    assert models.short_openings(times, times[-1] + 300, 2, 7 * DAY, 300) is None
    assert models.short_openings(times[-288:], times[-1] + 300, 2, HOUR, 300) is None


@pytest.mark.parametrize(("count", "expected"), [(1, 5), (2, 4), (4, 2.25), (99, 2.25)])
def test_highest_average_of_neighbours(count, expected):
    assert models.highest_average(np.array([1.0, 5.0, 3.0, 0.0]), count) == pytest.approx(expected)


def test_har_forecasts_a_steady_variance_exactly():
    forecast = models.har_forecast(np.full(9_000, 2e-6), 12, 12, 288, 5, 22)
    assert forecast.variance == pytest.approx(2e-6)
    assert forecast.spans == (12, 288, 1_440, 6_336)


def test_har_follows_lasting_changes_and_stays_between_its_averages():
    rng = np.random.default_rng(11)
    level = np.repeat(np.exp(rng.normal(0, 1, 60)), 3 * 288)
    level[-288:] = 9 * level.mean()
    forecast = models.har_forecast(rng.normal(0, np.sqrt(level)) ** 2, 144, 12, 288, 5, 22)
    assert forecast.variance > 2 * forecast.averages[-1]
    assert forecast.averages.min() <= forecast.variance <= forecast.averages.max()
    assert forecast.weights.min() >= 0
    assert forecast.weights.sum() == pytest.approx(1)


def test_har_bars_needed_are_enough_for_the_regression():
    needed = models.har_bars_needed(500, 288, 22)
    assert len(models.har_forecast(np.ones(needed), 500, 12, 288, 5, 22).design) == 40


def test_bid_ask_bounce_is_not_mistaken_for_volatility():
    rng = np.random.default_rng(2)
    moves = rng.normal(0, 1, 60_000)
    assert models.variance_left(moves, 12) == pytest.approx(1, rel=0.05)
    assert models.variance_left(moves + np.diff(rng.normal(0, 1, 60_001)), 12) == pytest.approx(14 / 36, rel=0.05)


@pytest.mark.parametrize("proxy", ["squared_return", "abs_return", "log_r2"])
@pytest.mark.parametrize("size", [1e-5, 1e-2])
def test_a_usual_proxy_forecast_means_the_usual_variance(proxy, size):
    returns = np.random.default_rng(4).normal(0, size, 500)
    series, to_variances = models.proxy_series(returns, proxy)
    assert to_variances(np.array([series.mean()])) == pytest.approx(np.mean(returns**2))
    assert to_variances(np.array([-50.0]))[0] == pytest.approx(0, abs=1e-20)
    if proxy != "log_r2":
        assert series.mean() == pytest.approx(1)


@pytest.mark.parametrize("size", [1e-6, 1e-2])
def test_garch_sees_returns_of_one_size_for_every_symbol(size):
    returns = np.random.default_rng(4).normal(0, size, 500)
    assert np.sqrt(np.mean((returns * models.garch_scale(returns)) ** 2)) == pytest.approx(10)


@pytest.mark.parametrize(("seconds", "bars"), [(60, 40_320), (300, 8_064), (HOUR, 2_000), (DAY, 2_000)])
def test_history_covers_four_weeks_and_enough_bars(seconds, bars):
    assert models.history_bars(seconds) == bars
