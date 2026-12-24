"""The one search for turning points behind the Elliott and harmonic patterns."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.patterns.common import (
    MIN_LEG_BARS,
    Swing,
    find_swings,
    median_atr_share,
    ohlc_arrays,
    swing_runs,
)
from tests.patterns._bars import bars, bars_through, random_bars


def swings_of(frame, min_move):
    return find_swings(*ohlc_arrays(frame), min_move)


def test_swings_are_the_turning_points_and_name_the_bar_that_confirmed_them():
    frame = bars_through([(0, 100.0), (10, 90.0), (20, 110.0), (30, 95.0), (36, 101.0)])

    assert swings_of(frame, 0.04) == [
        Swing(10, "low", 90.0, 12),
        Swing(20, "high", 110.0, 23),
        Swing(30, "low", 95.0, 34),
        Swing(36, "high", 101.0, None),
    ]


def test_moves_below_the_swing_size_are_ignored():
    frame = bars_through([(0, 100.0), (10, 90.0), (15, 95.0), (18, 92.0), (30, 110.0), (40, 90.0)])

    assert [(swing.index, swing.kind) for swing in swings_of(frame, 0.06)] == [(10, "low"), (30, "high"), (40, "low")]


def test_a_wide_bar_can_be_both_a_low_and_a_high():
    """Its low came first, because it closed above its open."""
    frame = bars(np.array([10.0, 9.0, 9.0, 11.0, 10.0]), np.array([9.0, 9.0, 11.0, 10.0, 9.0]))
    frame.loc[2, ["high", "low"]] = [14.0, 5.0]

    assert swings_of(frame, 0.2) == [
        Swing(2, "low", 5.0, 2),
        Swing(2, "high", 14.0, 3),
        Swing(4, "low", 9.0, None),
    ]


def test_the_same_high_reached_twice_is_one_swing():
    frame = bars_through([(0, 90.0), (10, 100.0), (12, 99.0), (14, 100.0), (30, 84.0), (40, 94.0)])

    assert [(swing.index, swing.kind) for swing in swings_of(frame, 0.05)] == [(10, "high"), (30, "low"), (40, "high")]


@pytest.mark.parametrize("prices", [[1.0], [5.0] * 60, list(np.linspace(1.0, 2.0, 60))])
def test_without_a_turn_there_are_no_swings(prices):
    close = np.array(prices)
    frame = bars(close, close)

    assert swings_of(frame, 0.001) == []
    assert swings_of(frame, median_atr_share(*ohlc_arrays(frame)[1:])) == []


@pytest.mark.parametrize("seed", range(8))
def test_swings_alternate_and_are_the_extremes_of_their_legs(seed):
    frame = random_bars(600, seed)
    _, high, low, close = ohlc_arrays(frame)
    size = 3.0 * median_atr_share(high, low, close)
    swings = swings_of(frame, size)

    assert len(swings) > 10
    for left, right in zip(swings, swings[1:]):
        top, bottom = (left, right) if left.kind == "high" else (right, left)
        between = slice(left.index + 1, right.index)
        assert {left.kind, right.kind} == {"high", "low"}
        assert np.log(top.price / bottom.price) >= size
        assert left.index <= left.confirmed_at <= right.index
        assert high[between].max(initial=-np.inf) <= top.price
        assert low[between].min(initial=np.inf) >= bottom.price
    assert swings[-1].confirmed_at is None


@pytest.mark.parametrize("seed", range(4))
def test_later_bars_never_change_a_confirmed_swing(seed):
    frame = random_bars(400, seed)
    final = swings_of(frame, 0.02)

    for bars_known in range(50, 400, 25):
        *confirmed, _open = swings_of(frame.iloc[:bars_known], 0.02) or [None]
        assert confirmed == final[: len(confirmed)]


def test_runs_with_a_leg_shorter_than_five_bars_are_left_out():
    ends = [0, 5, 10, 14, 20, 25]
    swings = [Swing(end, "high" if n % 2 else "low", float(n % 2)) for n, end in enumerate(ends)]

    assert MIN_LEG_BARS == 5
    assert [[swing.index for swing in run] for run in swing_runs(swings, 3)] == [[0, 5, 10], [14, 20, 25]]


def test_the_usual_range_of_a_bar_is_a_share_of_its_price():
    close = np.full(60, 50.0)
    frame = bars(close, close, wick=0.5)
    frame.loc[59, "high"] = 90.0

    assert median_atr_share(*ohlc_arrays(frame)[1:]) == pytest.approx(0.02, abs=1e-5)


def test_the_swings_of_a_market_that_has_grown_tenfold_have_the_same_size_all_the_way():
    """With one size in price, the second half of this history had four times as many swings as the first."""
    steps = np.random.default_rng(0).normal(0.0, 0.02, 2000)
    close = np.exp(np.cumsum(steps - steps.mean() + np.log(10.0) / 2000))
    frame = bars(np.r_[1.0, close[:-1]], close)
    swings = [swing.index for swing in swings_of(frame, 3.0 * median_atr_share(*ohlc_arrays(frame)[1:]))]
    first, last = sum(index < 1000 for index in swings), sum(index >= 1000 for index in swings)

    assert first > 40 and last > 40 and abs(first - last) < 20


@pytest.mark.parametrize("price", [np.nan, 0.0, -1.0])
def test_bars_without_a_price_are_an_error(price):
    frame = random_bars(20, 0)
    frame.loc[3, "low"] = price

    with pytest.raises(ValueError, match="needs an open, high, low and close above zero"):
        ohlc_arrays(frame)
