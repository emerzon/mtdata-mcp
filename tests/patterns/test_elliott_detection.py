"""Wave counts on made-up bars whose turning points are known."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.patterns.common import ohlc_arrays
from mtdata.patterns.elliott import ElliottWaveConfig, detect_elliott_waves
from tests.patterns._bars import WAVES, bars_through, random_bars


def found(points, **settings):
    return [
        (wave.name, wave.direction, [swing.index for swing in wave.swings])
        for wave in detect_elliott_waves(bars_through(points), ElliottWaveConfig(**settings))
    ]


def mirrored(points):
    return [(bar, 200.0 - price) for bar, price in points]


def test_an_impulse_and_the_correction_after_it_are_counted_newest_first():
    assert found(WAVES) == [
        ("Correction", "down", [74, 90, 102, 120]),
        ("Impulse", "up", [12, 24, 32, 50, 60, 74]),
    ]


def test_falling_prices_are_counted_in_the_same_way():
    assert found(mirrored(WAVES)) == [
        ("Correction", "up", [74, 90, 102, 120]),
        ("Impulse", "down", [12, 24, 32, 50, 60, 74]),
    ]


@pytest.mark.parametrize(
    "broken_rule, points",
    [
        ("wave 2 falls below the start", [(12, 90), (24, 102), (32, 88), (50, 118), (60, 108), (74, 125)]),
        ("wave 4 enters the range of wave 1", [(12, 90), (24, 102), (32, 95), (50, 118), (60, 101), (74, 125)]),
        ("wave 3 is the shortest", [(12, 90), (24, 108), (32, 101), (50, 116), (60, 109), (74, 128)]),
        ("wave 5 makes no new high", [(12, 90), (24, 102), (32, 95), (50, 118), (60, 108), (74, 117)]),
    ],
)
def test_a_count_that_breaks_a_wave_rule_is_no_impulse(broken_rule, points):
    around = [(0, 100.0), *points, (90, 85.0)]

    for case in (around, mirrored(around)):
        assert "Impulse" not in [name for name, *_ in found(case)], broken_rule


@pytest.mark.parametrize(
    "broken_rule, points",
    [
        ("B takes back all of A", [(12, 90), (30, 102), (44, 88), (60, 110)]),
        ("C ends inside A", [(12, 90), (30, 110), (44, 97), (60, 108)]),
    ],
)
def test_three_waves_that_break_a_rule_are_no_correction(broken_rule, points):
    assert found([(0, 105.0), *points, (75, 99.0)]) == [], broken_rule


def test_the_waves_of_an_impulse_are_not_listed_as_corrections_even_if_only_those_are_wanted():
    assert found(WAVES, pattern_types=["correction"]) == [("Correction", "down", [74, 90, 102, 120])]
    assert found(WAVES, pattern_types=["Impulse"]) == [("Impulse", "up", [12, 24, 32, 50, 60, 74])]


@pytest.mark.parametrize("bars_of_wave_two, counted", [(5, True), (4, False)])
def test_every_wave_of_a_count_lasts_at_least_five_bars(bars_of_wave_two, counted):
    points = [(24 + bars_of_wave_two, price) if bar == 32 else (bar, price) for bar, price in WAVES]

    assert ("Impulse" in [name for name, *_ in found(points)]) is counted


def test_patterns_longer_than_the_limit_are_left_out():
    assert [name for name, *_ in found(WAVES, max_pattern_span_bars=62)] == ["Correction"]
    assert [name for name, *_ in found(WAVES, max_pattern_span_bars=63)] == ["Correction", "Impulse"]


def test_larger_swings_ignore_the_smaller_waves():
    """Only the rise to 125 and the fall to 100 are left, and two legs are no wave count."""
    assert found(WAVES, swing_atr=14.0) == []


def test_the_last_wave_is_confirmed_once_the_price_has_turned():
    running = bars_through(WAVES).iloc[:76]
    turned = bars_through(WAVES).iloc[:90]

    impulse, = detect_elliott_waves(running)
    assert impulse.swings[-1].index == 74 and impulse.confirmed_at_index is None
    impulse, = detect_elliott_waves(turned)
    assert impulse.swings[-1].index == 74 and 76 <= impulse.confirmed_at_index <= 79


@pytest.mark.parametrize("seed", range(6))
def test_the_rules_hold_on_every_bar_of_the_waves(seed):
    """Points that are not the extremes of their legs once let a third of the impulses break the rules in between."""
    frame = random_bars(3000, seed)
    _, high, low, _ = ohlc_arrays(frame)
    waves = detect_elliott_waves(frame)
    names = [wave.name for wave in waves]

    assert names.count("Impulse") >= 1 and names.count("Correction") >= 10
    for wave in waves:
        sign = 1.0 if wave.direction == "up" else -1.0
        top, bottom = (high, low) if sign > 0 else (-low, -high)
        bar = [swing.index for swing in wave.swings]
        price = [sign * swing.price for swing in wave.swings]
        assert bottom[bar[1] + 1 : bar[3]].min() > price[0]
        assert price[3] > price[1]
        if wave.name == "Impulse":
            assert bottom[bar[3] + 1 : bar[5]].min() > top[bar[0] + 1 : bar[2]].max()
            assert price[3] - price[2] >= min(price[1] - price[0], price[5] - price[4])
            assert price[5] > price[3]


def test_a_confirmed_count_is_still_there_one_bar_later():
    kept = total = 0
    for seed in range(12):
        frame = random_bars(301, seed)
        before, after = (
            {tuple(swing.index for swing in wave.swings) for wave in detect_elliott_waves(part) if wave.confirmed_at_index}
            for part in (frame.iloc[:300], frame)
        )
        kept += len(before & after)
        total += len(before)

    assert total > 20
    assert kept / total > 0.95


def test_a_straight_line_has_no_waves():
    assert found([(0, 100.0), (120, 150.0)]) == []


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"pattern_types": ["impuulse"]}, "impuulse"),
        ({"pattern_types": []}, "pattern_types"),
        ({"swing_atr": 0.0}, "swing_atr"),
        ({"swing_atr": np.nan}, "swing_atr"),
        ({"max_pattern_span_bars": 0}, "max_pattern_span_bars"),
    ],
)
def test_senseless_settings_are_errors(settings, message):
    with pytest.raises(ValueError, match=message):
        found(WAVES, **settings)
