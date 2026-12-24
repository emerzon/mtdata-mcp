"""Fractal highs and lows on made-up bars."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.patterns.fractal import (
    FractalDetectorConfig,
    detect_fractal_patterns,
    validate_fractal_detector_config,
)
from tests.patterns._bars import bars, random_bars


def frame_of(highs, *, closes=None):
    """Bars with these highs, one point high, that close in the middle."""
    highs = np.asarray(highs, dtype=float)
    frame = bars(highs - 0.5, highs - 0.5)
    frame["high"], frame["low"] = highs, highs - 1.0
    if closes is not None:
        frame["close"] = np.asarray(closes, dtype=float)
    return frame


def levels(frame, kind="high", **settings):
    return [
        (level.index, level.price, level.confirmed_at, level.broken_at)
        for level in detect_fractal_patterns(frame, FractalDetectorConfig(**settings))
        if level.kind == kind
    ]


def test_a_high_above_two_bars_on_each_side_is_a_level():
    frame = frame_of([10, 11, 14, 12, 11, 10, 9])

    assert levels(frame) == [(2, 14.0, 4, None)]
    assert levels(frame, left_bars=1, right_bars=1) == [(2, 14.0, 3, None)]
    assert levels(frame, left_bars=3) == []


def test_a_low_below_two_bars_on_each_side_is_a_level():
    assert levels(frame_of([14, 13, 10, 12, 13, 14, 15]), "low") == [(2, 9.0, 4, None)]


@pytest.mark.parametrize(
    "highs, tops",
    [
        ([10, 11, 14, 14, 12, 11, 10], [3]),
        ([10, 14, 11, 14, 12, 11, 10], [3]),
        ([10, 11, 14, 14, 14, 12, 11], [4]),
        ([10, 11, 14, 12, 14, 12, 11], [4]),
    ],
)
def test_equal_highs_make_one_level_at_the_last_of_them(highs, tops):
    """MetaTrader's indicator draws a fractal at a double top; the tool once left it out."""
    assert [index for index, *_ in levels(frame_of(highs))] == tops
    mirrored = frame_of([30 - high for high in highs])
    assert [index for index, *_ in levels(mirrored, "low")] == tops


@pytest.mark.parametrize("seed", range(4))
def test_levels_follow_the_rule_of_the_terminals_indicator(seed):
    """MQL5/Indicators/Examples/Fractals.mq5: >= on the left, > on the right."""
    frame = random_bars(500, seed).round(1)
    high = frame["high"].to_numpy()
    drawn = [
        i for i in range(2, 498)
        if high[i] > high[i + 1] and high[i] > high[i + 2] and high[i] >= high[i - 1] and high[i] >= high[i - 2]
    ]

    assert sorted(index for index, *_ in levels(frame)) == drawn


def test_a_level_breaks_at_the_first_close_beyond_it():
    highs = [10, 11, 14, 12, 11, 13, 15, 16, 12]
    closes = [9.5, 10.5, 13.5, 11.5, 10.5, 12.5, 14.0, 15.5, 11.5]

    assert levels(frame_of(highs, closes=closes))[-1] == (2, 14.0, 4, 7)
    assert levels(frame_of(highs, closes=closes), breakout_basis="high_low")[-1] == (2, 14.0, 4, 6)


def test_levels_of_any_age_are_found():
    """Unbroken levels older than 300 bars were once dropped without a word."""
    frame = frame_of([10, 11, 14, 12, *[11] * 600])

    assert levels(frame) == [(2, 14.0, 4, None)]


def test_fewer_bars_than_a_level_needs_give_no_levels():
    assert detect_fractal_patterns(frame_of([10, 14, 10])) == []


@pytest.mark.parametrize(
    "settings, message",
    [({"left_bars": 0}, "left_bars"), ({"right_bars": -1}, "right_bars"), ({"breakout_basis": "body"}, "breakout_basis")],
)
def test_senseless_settings_are_named(settings, message):
    problems = validate_fractal_detector_config(FractalDetectorConfig(**settings))

    assert len(problems) == 1 and message in problems[0]
    with pytest.raises(ValueError, match=message):
        levels(frame_of([10, 11, 14, 12, 11]), **settings)
