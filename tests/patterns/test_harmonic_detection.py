"""Harmonic patterns on made-up bars that turn at textbook prices."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.patterns.common import median_atr_share, ohlc_arrays
from mtdata.patterns.harmonic import (
    HarmonicDetectorConfig,
    detect_harmonic_patterns,
    validate_harmonic_detector_config,
)
from tests.patterns._bars import bars_through, random_bars

# Turning points of a bullish pattern of each kind, the last one is where it completes
TEXTBOOK = {
    "Gartley": (100, 200, 138.2, 170, 121.4),
    "Bat": (100, 200, 155, 185, 111.4),
    "Alternate Bat": (100, 200, 161.8, 195, 87),
    "Butterfly": (100, 200, 121.4, 185, 60),
    "Crab": (100, 200, 150, 194, 38.2),
    "Deep Crab": (100, 200, 111.4, 170, 38.2),
    "Cypher": (100, 200, 150, 235, 128.9),
    "5-0": (100, 200, 63, 337, 200),
    "Shark": (100, 200, 150, 210, 102),
    "ABCD": (200, 150, 180, 130),
}
LABELS = {"Shark": "OXABC", "ABCD": "ABCD"}


def around(prices, *after, first_bar=20, leg=20):
    """Bars that reach the first price from the other side, turn at each price and then go on to ``after``."""
    lead_in = prices[0] + (prices[1] - prices[0]) / 2
    path = [lead_in, *prices, *after]
    return bars_through([(0, lead_in)] + [(first_bar + leg * n, price) for n, price in enumerate(path[1:])])


def detect(frame, **settings):
    return detect_harmonic_patterns(frame, HarmonicDetectorConfig(**settings))


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("name", TEXTBOOK)
def test_a_textbook_pattern_is_named_with_its_points(name, mirror):
    prices = [400.0 - price if mirror else float(price) for price in TEXTBOOK[name]]
    up = 1 if not mirror else -1
    frame = around(prices, prices[-1] + up * 10)
    pattern = next(found for found in detect(frame, pattern_types=[name]) if found.swings[-1].price == prices[-1])

    assert pattern.name == name
    assert pattern.direction == ("bearish" if mirror else "bullish")
    assert pattern.labels == LABELS.get(name, "XABCD")
    assert [swing.price for swing in pattern.swings] == prices
    assert [swing.index for swing in pattern.swings] == [20 + 20 * n for n in range(len(prices))]


def test_ratios_are_named_after_the_legs_they_compare():
    gartley = next(iter(detect(around(TEXTBOOK["Gartley"], 131.0), pattern_types=["gartley"])))

    assert gartley.ratios == pytest.approx({"AB/XA": 0.618, "BC/AB": 0.515, "CD/BC": 1.528, "AD/XA": 0.786}, abs=1e-3)
    assert set(gartley.expected_ratios) == set(gartley.ratios)


def test_a_five_zero_needs_a_last_leg_about_as_long_as_the_second():
    """Its published points are X, A, B, C and D; CD halves BC and repeats AB."""
    usual = around(TEXTBOOK["5-0"], 210.0)
    shorter = around((100, 200, 70, 271.5, 170.75), 180.0)  # CD is 0.5 BC as well, but only 0.78 AB

    assert [found.labels for found in detect(usual, pattern_types=["5-0"])] == ["XABCD"]
    assert detect(shorter, pattern_types=["5-0"]) == []


def test_ratios_beyond_the_tolerance_are_no_pattern():
    prices = (100, 200, 138.2, 170, 112.0)  # AD is 0.88 XA instead of 0.786

    assert detect(around(prices, 122.0), pattern_types=["gartley"]) == []
    assert detect(around(prices, 122.0), pattern_types=["gartley"], ratio_tolerance=0.15)[0].name == "Gartley"


def test_points_that_fit_several_patterns_get_the_name_that_fits_best():
    """AD is 0.84 XA, between the Gartley (0.786) and the Bat (0.886), but AB is 0.5 XA as in a Bat."""
    frame = around((100, 200, 150, 187.8, 116.0), 126.0)
    names = lambda *wanted: [found.name for found in detect(frame, ratio_tolerance=0.3, pattern_types=wanted)]  # noqa: E731

    assert names("gartley") == ["Gartley"] and names("bat") == ["Bat"]
    assert names("gartley", "bat") == names("bat", "gartley") == ["Bat"]


@pytest.mark.parametrize("name", TEXTBOOK)
def test_the_zone_holds_every_price_at_which_the_ratios_fit(name):
    prices = [float(price) for price in TEXTBOOK[name]]
    low, high = next(iter(detect(around(prices, prices[-1] + 10), pattern_types=[name]))).zone

    assert low <= prices[-1] <= high
    assert high - low < 0.6 * abs(prices[-2] - prices[-1])
    for edge, inside in ((low, True), (high, True), (low - 1.0, False), (high + 1.0, False)):
        frame = around([*prices[:-1], edge + (0.001 if edge == low else -0.001 if edge == high else 0)], edge + 10)
        fits = [found for found in detect(frame, pattern_types=[name]) if found.swings[0].price == prices[0]]
        assert bool(fits) is inside


def test_the_stop_leaves_half_an_average_bar_beyond_the_pattern():
    """0.2% of the price was a fifth of a daily bar and 3.5 bars of five minutes."""
    for name, furthest in (("Gartley", 100.0), ("Crab", 38.2), ("ABCD", 130.0)):
        frame = around(TEXTBOOK[name], TEXTBOOK[name][-1] + 10)
        pattern = detect(frame, pattern_types=[name])[0]
        atr = median_atr_share(*ohlc_arrays(frame)[1:]) * pattern.swings[-1].price
        assert pattern.invalidation_price == pytest.approx(furthest - 0.5 * atr)
        assert detect(frame, pattern_types=[name], stop_buffer_atr=2)[0].invalidation_price == pytest.approx(
            furthest - 2 * atr
        )


# The ABCD completes at 130 in bar 80, after a last leg of 50: targets at 149.1 and 160.9
def abcd(*after):
    return detect(around(TEXTBOOK["ABCD"], *after), pattern_types=["abcd"])[-1]


def test_targets_take_back_part_of_the_last_leg():
    assert abcd(140.0).target_prices == pytest.approx((149.1, 160.9))


@pytest.mark.parametrize(
    "after, status",
    [
        ((132.0,), "unconfirmed"),
        ((141.0,), "completed"),
        ((155.0,), "target_reached"),
        ((141.0, 100.0), "invalidated"),
        ((155.0, 100.0), "target_reached"),
        ((141.0, 100.0, 170.0), "invalidated"),
    ],
)
def test_what_the_price_touched_first_decides_the_state(after, status):
    """A pattern that reached its target and later fell below the stop was once called expired."""
    assert abcd(*after).status == status


def test_a_bar_that_touches_both_counts_as_invalidated():
    frame = around(TEXTBOOK["ABCD"], 141.0)
    frame.loc[95, ["high", "low"]] = [150.0, 120.0]

    assert detect(frame, pattern_types=["abcd"])[0].status == "invalidated"


def test_the_high_of_the_last_points_bar_came_before_its_low():
    """Of that bar only the close is known to follow the low, so its high cannot reach the target."""
    frame = around(TEXTBOOK["ABCD"], 134.0, leg=20).iloc[:84]
    frame["high"] += 4.0
    frame["low"] -= 4.0
    frame.loc[80, "high"] = 150.0
    pattern, = detect(frame, pattern_types=["abcd"])

    assert pattern.swings[-1].index == 80 and pattern.target_prices[0] < 150.0
    assert pattern.status == "unconfirmed"


def test_the_close_of_the_last_points_bar_can_already_be_beyond_the_target():
    frame = around(TEXTBOOK["ABCD"]).iloc[:81].copy()
    frame.loc[80, ["high", "close"]] = [152.0, 151.0]

    assert detect(frame, pattern_types=["abcd"])[0].status == "target_reached"


def test_old_patterns_are_found_in_a_long_history():
    """The search once stopped after the latest 24 swings and 300 bars."""
    zigzag = [120.0 if n % 2 else 140.0 for n in range(60)]
    frame = around(TEXTBOOK["Gartley"], 150.0, *zigzag, leg=20)
    oldest = detect(frame, pattern_types=["gartley"])[-1]

    assert len(frame) > 1000
    assert [swing.price for swing in oldest.swings] == list(TEXTBOOK["Gartley"])


@pytest.mark.parametrize("seed", range(6))
def test_legs_go_up_and_down_in_turn_and_last_at_least_five_bars(seed):
    """Highs and lows once came from separate searches, so a 'bullish ABCD' could start with a rise."""
    patterns = detect(random_bars(3000, seed))

    assert len(patterns) >= 5
    for pattern in patterns:
        steps = np.diff([swing.price for swing in pattern.swings])
        assert (steps[-1] < 0) == (pattern.direction == "bullish")
        assert np.all(steps[1:] * steps[:-1] < 0)
        assert min(np.diff([swing.index for swing in pattern.swings])) >= 5


def test_patterns_come_newest_first():
    patterns = detect(random_bars(3000, 1))
    ends = [pattern.swings[-1].index for pattern in patterns]

    assert ends == sorted(ends, reverse=True)


@pytest.mark.parametrize("spelling", ["deep_crab", "Deep Crab", "deep-crab", "DEEPCRAB"])
def test_patterns_can_be_chosen_in_any_spelling(spelling):
    frame = around(TEXTBOOK["Deep Crab"], 60.0)

    assert [found.name for found in detect(frame, pattern_types=[spelling])] == ["Deep Crab"]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"pattern_types": ["gartley", "not_real"]}, "not_real"),
        ({"pattern_types": []}, "pattern_types"),
        ({"swing_atr": 0.0}, "swing_atr"),
        ({"ratio_tolerance": 1.0}, "ratio_tolerance"),
        ({"stop_buffer_atr": -0.1}, "stop_buffer_atr"),
    ],
)
def test_senseless_settings_are_named(settings, message):
    problems = validate_harmonic_detector_config(HarmonicDetectorConfig(**settings))

    assert len(problems) == 1 and message in problems[0]
    with pytest.raises(ValueError, match=message):
        detect(random_bars(100, 0), **settings)
