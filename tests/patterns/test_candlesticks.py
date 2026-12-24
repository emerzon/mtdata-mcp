"""The candlestick detector on made-up candles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mtdata.patterns.candlestick import (
    CURATED,
    PATTERN_BARS,
    WARMUP_BARS,
    _listed,
    detect_candlestick_patterns,
    select_patterns,
)
from tests.patterns._bars import START, random_bars


def candles(*rows, before=WARMUP_BARS):
    """Bars from ``(open, high, low, close)`` after calm ones of one point around 100 that alternate in colour."""
    calm = [(100.0, 101.0, 99.5, 100.5), (100.5, 101.0, 99.5, 100.0)] * (before // 2)
    frame = pd.DataFrame([*calm, *rows], columns=["open", "high", "low", "close"], dtype=float)
    return frame.assign(time=START + 3600.0 * np.arange(len(frame)))


def found(frame, *names, first=WARMUP_BARS):
    return [
        (pattern.name, pattern.direction, pattern.start_index, pattern.end_index)
        for pattern in detect_candlestick_patterns(frame, list(names) or None, first)
    ]


def test_every_pattern_of_the_library_has_its_number_of_bars():
    from pandas_ta_classic.candles.cdl_pattern import ALL_PATTERNS

    assert set(PATTERN_BARS) == set(ALL_PATTERNS)


def test_only_existing_patterns_are_curated():
    """An "outside" pattern that the library lacks once made every curated search warn."""
    assert CURATED < set(PATTERN_BARS)


@pytest.mark.parametrize(
    "rows, direction",
    [
        ([(100.0, 100.4, 98.8, 99.0), (98.9, 101.2, 98.7, 101.0)], "bullish"),
        ([(100.0, 101.2, 99.8, 101.0), (101.1, 101.3, 98.8, 99.0)], "bearish"),
    ],
)
def test_an_engulfing_candle_covers_the_one_before(rows, direction):
    assert ("ENGULFING", direction, WARMUP_BARS, WARMUP_BARS + 1) in found(candles(*rows))


@pytest.mark.parametrize("name", ["DRAGONFLYDOJI", "TAKURI"])
def test_a_dragonfly_has_no_direction(name):
    """The library marks it with 100 whatever the trend, which was once read as bullish, beside a hanging man."""
    frame = candles((100.0, 100.0, 97.0, 100.0))
    patterns = {pattern[0]: pattern[1] for pattern in found(frame)}

    assert patterns[name] == "neutral"


def test_a_harami_is_no_inside_bar_as_well():
    """The library signs the inside bar by its colour, here against the direction of the harami."""
    frame = candles((99.0, 103.2, 98.8, 103.0), (101.0, 101.9, 100.7, 101.5))

    assert ("INSIDE", "neutral", WARMUP_BARS, WARMUP_BARS + 1) in found(frame, "inside")
    names = [name for name, _, _, end in found(frame) if end == WARMUP_BARS + 1]
    assert "HARAMI" in names and "INSIDE" not in names


def test_a_pattern_stays_if_its_more_exact_form_points_the_other_way():
    assert _listed({"hikkake": 100, "hikkakemod": 100}) == ["hikkakemod"]
    assert _listed({"hikkake": 100, "hikkakemod": -100}) == ["hikkake", "hikkakemod"]


def test_a_candle_without_a_direction_is_listed_once_and_only_if_nothing_else_is_there():
    """A long-legged doji also counts as a doji, a rickshaw man, a high wave and a spinning top."""
    long_legged = (100.0, 102.0, 98.0, 100.02)
    names = "doji longleggeddoji rickshawman highwave spinningtop".split()

    assert [row[:2] for row in found(candles(long_legged), *names)] == [("RICKSHAWMAN", "neutral")]
    # The same candle after a larger one is a harami cross
    after_a_large_one = candles((98.0, 103.2, 97.8, 103.0), long_legged)
    assert [row[0] for row in found(after_a_large_one, *names, "haramicross") if row[3] == WARMUP_BARS + 1] == ["HARAMICROSS"]


def test_a_modified_hikkake_begins_four_bars_back():
    inside_twice_then_a_false_break = candles(
        (100.0, 104.0, 96.0, 101.0), (100.0, 103.0, 97.0, 97.1), (98.0, 102.0, 98.0, 99.0), (98.0, 101.0, 97.5, 98.0),
    )

    assert found(inside_twice_then_a_false_break, "hikkakemod") == [
        ("HIKKAKEMOD", "bullish", WARMUP_BARS, WARMUP_BARS + 3)
    ]


def test_a_confirmation_belongs_to_the_pattern_that_it_confirms():
    """The library marks the bar that confirms a hikkake up to three bars later."""
    hikkake = [(100.0, 104.0, 96.0, 101.0), (100.0, 103.0, 97.0, 100.0), (99.0, 102.0, 96.5, 97.0)]
    quiet, confirmation = (97.0, 102.5, 96.8, 97.5), (98.0, 104.5, 97.5, 104.0)
    rows = found(candles(*hikkake, quiet, confirmation), "hikkake")

    assert rows == [
        ("HIKKAKE", "bullish", WARMUP_BARS, WARMUP_BARS + 4), ("HIKKAKE", "bullish", WARMUP_BARS, WARMUP_BARS + 2),
    ]


@pytest.mark.parametrize("seed", range(3))
def test_later_bars_do_not_take_a_pattern_away(seed):
    """A rule against close neighbours once hid 19% of the patterns three bars after they were shown."""
    frame = random_bars(200, seed)
    earlier = found(frame.iloc[:197])

    assert earlier == [row for row in found(frame) if row[3] < 197]
    ends = [row[3] for row in earlier]
    assert ends == sorted(ends, reverse=True) and len(set(ends)) > 80


@pytest.mark.parametrize("seed", range(3))
def test_the_first_searched_bars_show_the_same_as_with_a_long_history(seed):
    """Without earlier bars more than half of the patterns on the first eleven bars were missing."""
    frame = random_bars(300, seed)
    window = frame.iloc[200 - WARMUP_BARS : 224].reset_index(drop=True)
    shift = 200 - WARMUP_BARS

    alone = {(name, direction, start + shift, end + shift) for name, direction, start, end in found(window)}
    assert alone == {row for row in found(frame) if 200 <= row[3] < 224} != set()


def test_bars_that_never_move_are_no_error():
    flat = candles(*[(100.0, 100.0, 100.0, 100.0)] * 40)

    assert {row[1] for row in found(flat, first=60)} <= {"neutral"}


def test_a_few_bars_are_too_few():
    with pytest.raises(ValueError, match="at least 11 bars, got 10"):
        detect_candlestick_patterns(random_bars(10, 1))
    assert isinstance(detect_candlestick_patterns(random_bars(11, 1)), list)


@pytest.mark.parametrize(
    "text", ["ENGULFING,closingmarubozu", "Bullish ENGULFING, cdl_closing_marubozu", "engulfing, Closing Marubozu,"]
)
def test_patterns_can_be_named_in_any_spelling(text):
    assert select_patterns(text, False) == (["closingmarubozu", "engulfing"], [])


def test_unknown_names_come_back():
    assert select_patterns("hammer,foo", False) == (["hammer"], ["foo"])
    assert select_patterns("hammer,engulfing", True) == (["engulfing"], [])
    assert set(select_patterns(None, True)[0]) == CURATED
    assert select_patterns(" ", False) == (list(PATTERN_BARS), [])
