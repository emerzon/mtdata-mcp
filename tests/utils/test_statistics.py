"""Averages that survive extreme numbers, and tests of whether a result could be chance."""

import math

import numpy as np
import pytest
from scipy import stats

from mtdata.utils.statistics import (
    correlation_test,
    holm_adjusted,
    lopsided_mean_test,
    mean_confidence_interval,
    positive_mean_p_value,
    sample_mean,
    sample_median,
)


@pytest.mark.parametrize("values, expected", [
    ([1.0, 2.0, 6.0], 3.0),
    ([1.7e308, 1.7e308], 1.7e308),
    ([1e16, 1.0, -1e16], 1.0 / 3.0),
])
def test_the_mean_neither_overflows_nor_loses_small_values(values, expected):
    assert sample_mean(np.array(values)) == pytest.approx(expected, rel=1e-15)


def test_the_median_of_two_huge_values_is_finite():
    assert sample_median(np.array([1.7e308, 1.6e308])) == pytest.approx(1.65e308)
    assert sample_median(np.array([5.0, 1.0, 3.0])) == 3.0


def test_the_interval_and_the_p_value_match_the_t_test():
    values = np.random.default_rng(1).normal(0.2, 1.0, 40)
    reference = stats.ttest_1samp(values, 0.0, alternative="greater")
    assert positive_mean_p_value(values) == pytest.approx(reference.pvalue)
    interval = stats.ttest_1samp(values, 0.0).confidence_interval(0.9)
    assert mean_confidence_interval(values, 0.9) == pytest.approx((interval.low, interval.high))


def test_the_interval_covers_the_true_mean_as_often_as_it_says():
    rng = np.random.default_rng(2)
    hits = [low <= 0.0 <= high for low, high in (mean_confidence_interval(rng.normal(0, 1, 12)) for _ in range(1_000))]
    assert np.mean(hits) == pytest.approx(0.95, abs=0.02)


def test_one_value_proves_nothing_and_equal_values_leave_no_doubt():
    assert mean_confidence_interval(np.array([1.0])) is None
    assert positive_mean_p_value(np.array([1.0])) is None
    assert positive_mean_p_value(np.full(3, 0.5)) == 0.0
    assert positive_mean_p_value(np.zeros(3)) == positive_mean_p_value(np.full(3, -0.5)) == 1.0


@pytest.mark.parametrize("draw", [
    lambda rng: rng.normal(0.0, 1.0, 60),
    lambda rng: 1.0 - rng.exponential(1.0, 60),  # many small gains and few large losses, zero on average
    lambda rng: rng.exponential(1.0, 60) - 1.0,
])
def test_a_lopsided_mean_is_rarely_called_positive_or_negative_by_chance(draw):
    """Student's t-test calls the second kind positive in 5.7% of cases, and the third negative."""
    rng = np.random.default_rng(3)
    tests = [lopsided_mean_test(draw(rng)) for _ in range(1_500)]
    # 2.5% are intended on each side.
    assert np.mean([test.chance_above_zero > 0.975 for test in tests]) == pytest.approx(0.025, abs=0.012)
    assert np.mean([test.chance_above_zero < 0.025 for test in tests]) == pytest.approx(0.025, abs=0.012)
    assert all((test.low > 0.0) is (test.chance_above_zero > 0.975) and test.low < test.value < test.high for test in tests)


def test_values_that_are_alike_or_very_few_cannot_be_tested():
    assert lopsided_mean_test(np.array([1.0, 2.0, 3.0])) is None
    assert lopsided_mean_test(np.full(40, 0.001)) is None


def test_p_values_rise_with_the_number_of_tests():
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjusted([0.6, 0.7]) == [1.0, 1.0]
    assert holm_adjusted([0.04]) == [0.04]
    assert holm_adjusted([]) == []
    assert math.isclose(max(holm_adjusted([0.9] * 5)), 1.0)


def _moves(rng, count, correlation):
    """Moves of two markets with fat tails, whose volatility comes in waves that they share."""
    shared, own = rng.standard_t(5, (count + 50, 1)), rng.standard_t(5, (count + 50, 2))
    shocks = (np.sqrt(correlation) * shared + np.sqrt(1 - correlation) * own) * np.sqrt(3 / 5)
    moves, variance = np.zeros_like(shocks), 1.0
    for at, shock in enumerate(shocks):
        moves[at] = np.sqrt(variance) * shock
        variance = 0.02 + 0.9 * variance + 0.08 * np.mean(moves[at] ** 2)
    return moves[50:].T


@pytest.mark.parametrize("count", [31, 500])
@pytest.mark.parametrize("true", [0.0, 0.8])
def test_the_interval_of_a_correlation_covers_the_true_one_if_volatility_changes(count, true):
    """Resampling blocks of bars missed it in up to 21% of cases with 31 samples, and Fisher's formula in 24% with 500."""
    rng = np.random.default_rng(3)
    found = [correlation_test(*_moves(rng, count, true)) for _ in range(400)]
    assert np.mean([low <= true <= high for _value, low, high, _p in found]) == pytest.approx(0.95, abs=0.03)
    assert all(low < value < high for value, low, high, _p in found)


def test_the_strictest_of_many_intervals_is_wide_enough():
    """The 28 pairs of eight unrelated markets had a wrong interval in a third of all calls instead of 5%."""
    rng, wrong = np.random.default_rng(4), 0
    for _ in range(150):
        markets = np.concatenate([_moves(rng, 300, 0.0) for _ in range(4)])
        wrong += any(
            correlation_test(markets[i], markets[j], 1 - 0.05 / 28).p_value < 0.05 / 28 for i in range(8) for j in range(i)
        )
    assert wrong / 150 < 0.1


def test_interval_and_p_value_agree_and_the_value_is_that_of_pearson_or_spearman():
    x, y = np.random.default_rng(5).normal(size=(2, 200))
    y += 0.2 * x
    for confidence in (0.9, 0.99, 0.9999):
        _value, low, high, p_value = correlation_test(x, y, confidence)
        assert (low > 0 or high < 0) == (p_value < 1 - confidence)
    assert correlation_test(x, y).value == pytest.approx(stats.pearsonr(x, y).statistic)
    assert correlation_test(stats.rankdata(x), stats.rankdata(y)).value == pytest.approx(stats.spearmanr(x, y).statistic)


def test_a_copy_has_a_correlation_of_one_without_doubt():
    x = np.random.default_rng(6).normal(size=100)
    assert correlation_test(x, 3e-7 * x + 5) == (1.0, 1.0, 1.0, 0.0)
    assert correlation_test(x, -x) == (-1.0, -1.0, -1.0, 0.0)


def test_one_shared_jump_proves_nothing():
    """Its correlation is 1 or nearly 1, whatever the markets do otherwise."""
    x, y = np.zeros((2, 100))
    x[50] = y[50] = 1.0
    assert correlation_test(x, y)[1:] == (-1.0, 1.0, 1.0)
    calm = np.random.default_rng(7).normal(0, 1e-3, (2, 100))
    value, low, high, p_value = correlation_test(x + calm[0], y + calm[1])
    assert value > 0.999 and low < -0.999 and high > 0.999 and p_value > 0.9


@pytest.mark.parametrize("x, y", [([1.1] * 7, range(7)), (range(7), [0.0] * 7), ([1.0, 2.0], [2.0, 1.0])])
def test_a_price_that_never_moves_has_no_correlation(x, y):
    assert correlation_test(np.array(x, float), np.array(y, float)) is None


@pytest.mark.parametrize("count", [3, 4, 5, 8])
def test_a_few_samples_never_give_a_narrow_interval_by_luck(count):
    rng = np.random.default_rng(8)
    found = [correlation_test(*rng.normal(size=(2, count))) for _ in range(500)]
    assert np.mean([low <= 0 <= high for _value, low, high, _p in found]) >= 0.94
    assert correlation_test(np.array([1, -1, 0.5, -0.5]), np.array([0.5, -0.5, 1, -1]))[1:] == (-1.0, 1.0, 1.0)
