"""One rule writes all numbers of all tools: seven significant digits, but at least two decimals."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.utils.formatting import format_number


@pytest.mark.parametrize("value, text", [
    (1.06998, "1.06998"),
    (161.868, "161.868"),
    (64_123.45, "64123.45"),
    (1_234_567.891, "1234567.89"),
    (0.00057123456, "0.0005712346"),
    (-0.0000014, "-0.0000014"),
    (2.9e-34, "2.9e-34"),
    (-6.02214076e23, "-6.022141e+23"),
    (12_345_678_901_234.5, "12345678901234.5"),
    (9.99999999, "10"),
    (2.0, "2"),
    (-0.0, "0"),
    (1152921504606846977, "1152921504606846977"),
    (np.float64(0.1 + 0.2), "0.3"),
    (True, "true"),
    (None, "null"),
    (float("nan"), "null"),
    ("0700", "0700"),
])
def test_numbers(value, text):
    assert format_number(value) == text


@pytest.mark.parametrize("low, high, digits", [
    (0.5, 1.95, 5), (7.0, 12.0, 5), (90.0, 220.0, 3), (1_000.0, 9_999.0, 3), (10_000.0, 125_000.0, 2),
])
def test_no_price_changes(low, high, digits):
    prices = np.random.default_rng(1).uniform(low, high, 2_000).round(digits).tolist()

    assert [float(format_number(price)) for price in prices] == prices


@pytest.mark.parametrize("value", [1.234567891234, 9.491528415117369e-11, 2.0, 1e22])
def test_full_writes_every_digit(value):
    assert float(format_number(value, full=True)) == value
