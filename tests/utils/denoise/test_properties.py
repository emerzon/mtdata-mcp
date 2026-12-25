"""What every filter has to do, whatever its formula is.

Tests of single formulas had missed filters that answered 0.0, bent the newest price towards the oldest one, or depended
on the unit of the price.
"""

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise import denoise_series, get_denoise_methods_data

NEEDED = {"stl": {"period": 24}}
FILTERS = [
    (row["method"], mode) for row in get_denoise_methods_data()["methods"]
    for mode in row["supports"]["causality"] if row["method"] != "none"
]
CAUSAL = [name for name, mode in FILTERS if mode == "causal"]


def every_filter(*broken: str):
    """``broken`` filters do not have the property yet."""
    return pytest.mark.parametrize(("name", "mode"), [
        pytest.param(name, mode, marks=pytest.mark.xfail(strict=True) if {name, f"{name}-{mode}"} & set(broken) else ())
        for name, mode in FILTERS
    ])


def smooth(prices, name, mode):
    return denoise_series(pd.Series(prices), name, NEEDED.get(name), mode).to_numpy()


def walk(seed: int, bars: int = 600) -> np.ndarray:
    """Prices that wander, with large moves as frequent as in real markets."""
    return 1.1 + 1e-3 * np.random.default_rng(seed).standard_t(4, bars).cumsum()


def usual_move(prices) -> float:
    return np.abs(np.diff(prices)).mean()


@every_filter()
def test_a_price_that_stands_still_stays_where_it_is(name, mode):
    np.testing.assert_allclose(smooth(np.full(300, 1.1), name, mode), 1.1, rtol=1e-9)


@every_filter("kalman", "kalman_robust", "sma-zero_phase")
def test_a_straight_line_stays_one(name, mode):
    """Causal filters may trail behind it, always by the same number of bars. Others may be wrong near the ends only."""
    bars = np.arange(600)
    behind = bars - (smooth(1.1 + 1e-4 * bars, name, mode) - 1.1) / 1e-4
    middle = behind[150:-100]
    assert np.ptp(middle) < 0.01
    assert -0.01 < middle[0] < (10 if mode == "causal" else 0.01)
    assert abs(behind[-1] - middle[-1]) < 3


@every_filter("beta", "bilateral", "kalman", "kalman_robust")
def test_the_unit_of_the_price_does_not_matter(name, mode):
    prices = walk(1)
    expected = smooth(prices, name, mode)
    # The level of the price is the strongest component of ssa, so it moves the others a little.
    near = 0.02 if name == "ssa" else 1e-4
    for factor, shift in ((1e5, 0), (1e-6, 0), (1, 1000)):  # some coins cost a millionth
        moved = (smooth(factor * prices + shift, name, mode) - shift) / factor
        np.testing.assert_allclose(moved, expected, atol=near * usual_move(prices), rtol=0)


@every_filter("hampel-causal")
def test_the_result_is_smoother_than_the_price(name, mode):
    roughness = [np.std(np.diff(smooth(prices, name, mode))) / np.std(np.diff(prices)) for prices in map(walk, range(5))]
    assert max(roughness) < (1.05 if name == "hampel" else 0.95)


@every_filter()
def test_the_newest_value_is_close_to_the_price(name, mode):
    away = [abs(smooth(prices, name, mode)[-1] - prices[-1]) / usual_move(prices) for prices in map(walk, range(15))]
    assert np.median(away) < 4


@pytest.mark.parametrize("name", CAUSAL)
def test_later_bars_do_not_change_earlier_values(name):
    prices = walk(2)
    changed = np.concatenate([prices[:400], 5 * prices[400:]])
    np.testing.assert_array_equal(smooth(prices, name, "causal")[:400], smooth(changed, name, "causal")[:400])
