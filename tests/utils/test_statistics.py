"""Averages that survive extreme numbers, and tests of whether a result could be chance."""

import math

import numpy as np
import pytest
from scipy import stats

from mtdata.utils.statistics import (
    holm_adjusted,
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


def test_p_values_rise_with_the_number_of_tests():
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjusted([0.6, 0.7]) == [1.0, 1.0]
    assert holm_adjusted([0.04]) == [0.04]
    assert holm_adjusted([]) == []
    assert math.isclose(max(holm_adjusted([0.9] * 5)), 1.0)
