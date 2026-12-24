"""Drawn chart patterns: each gets its one textbook name, and its state follows the price."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.patterns.classic import detect_classic_patterns
from tests.patterns._bars import bars_through


def turns(first: int, *prices: float, step: int = 10) -> list[tuple[int, float]]:
    """One turning point every ``step`` bars."""
    return [(first + step * place, price) for place, price in enumerate(prices)]


def patterns_in(points):
    return detect_classic_patterns(bars_through(points))


def only(points):
    pattern, = patterns_in(points)
    return pattern


def mirrored(points):
    return [(bar, 200.0 - price) for bar, price in points]


# ── Shapes of two lines ──────────────────────────────────────────────────

CHANNEL = turns(0, 100.0, 104.0, 102.0, 106.0, 104.0, 108.0, 106.0, 110.0, 108.0, 112.0, 110.0, 114.0, 112.0)
RECTANGLE = turns(0, 95.0, 105.0, 100.0, 105.0, 100.0, 105.0, 100.0, 105.0, 100.0, 105.0, 102.0)
TRIANGLE = turns(0, 100.0, 90.0, 105.0, 92.0, 105.0, 94.0, 105.0, 96.0, 105.0, 98.0, 102.0)
SYMMETRICAL = turns(0, 100.0, 90.0, 110.0, 92.0, 108.0, 94.0, 106.0, 96.0, 104.0, 98.0, 101.0)
WEDGE = turns(0, 100.0, 90.0, 98.0, 93.0, 100.0, 96.0, 102.0, 99.0, 104.0, 102.0, 105.0)
BROADENING = turns(0, 100.0, 101.0, 99.0, 103.0, 97.0, 105.0, 95.0, 107.0, 93.0, 109.0, 101.0)


@pytest.mark.parametrize(
    "points, name, direction, opposite, against",
    [
        (CHANNEL, "Ascending Channel", "bullish", "Descending Channel", "bearish"),
        (TRIANGLE, "Ascending Triangle", "bullish", "Descending Triangle", "bearish"),
        (WEDGE, "Rising Wedge", "bearish", "Falling Wedge", "bullish"),
        (SYMMETRICAL, "Symmetrical Triangle", "neutral", "Symmetrical Triangle", "neutral"),
        (RECTANGLE, "Rectangle", "neutral", "Rectangle", "neutral"),
        (BROADENING, "Broadening Formation", "neutral", "Broadening Formation", "neutral"),
    ],
)
def test_two_lines_have_one_name(points, name, direction, opposite, against):
    """A triangle was once also a wedge with the other direction, and a channel with exactly parallel lines a wedge."""
    pattern, upside_down = only(points), only(mirrored(points))

    assert (pattern.name, pattern.direction, pattern.status) == (name, direction, "forming")
    assert (upside_down.name, upside_down.direction, upside_down.status) == (opposite, against, "forming")


def test_every_line_touches_three_turning_points_or_more():
    pattern = only(CHANNEL)
    sides = [label for label, _ in pattern.points]

    assert sides.count("upper line") >= 3 and sides.count("lower line") >= 3
    assert pattern.support == pytest.approx(112.0) and pattern.resistance == pytest.approx(115.0)


def test_lines_that_approach_each_other_a_little_stay_a_channel():
    """Rounding once decided between a bullish channel and a bearish wedge."""
    closer = [(bar, price - (0.004 * bar if place % 2 else 0.0)) for place, (bar, price) in enumerate(CHANNEL)]

    assert only(closer).name == "Ascending Channel"


@pytest.mark.parametrize("beyond_the_tip", [[(118, 100.5)], [(125, 100.0), (150, 100.4)]])
def test_two_lines_that_have_met_are_no_triangle(beyond_the_tip):
    """Such a triangle was once listed with its support above its resistance."""
    names = [pattern.name for pattern in patterns_in([*SYMMETRICAL[:-1], *beyond_the_tip])]

    assert not [name for name in names if "Triangle" in name]


def test_two_lines_of_different_times_are_no_shape():
    highs_then_lows = [(0, 100.0), (10, 105.0), (20, 98.0), (30, 105.0), (40, 99.0), (50, 105.0),
                       (70, 95.0), (80, 98.5), (90, 95.0), (100, 100.5), (110, 95.0), (118, 97.5)]

    assert "Rectangle" not in [pattern.name for pattern in patterns_in(highs_then_lows)]


def test_a_line_that_appears_after_the_break_makes_no_shape_of_it():
    """The support has its third low only after the price has broken the resistance."""
    lows_too_late = [(0, 97.0), (20, 100.0), (30, 105.0), (40, 95.0), (50, 105.0), (60, 98.0), (70, 105.0),
                     (80, 95.0), (90, 105.0), (96, 101.0), (103, 107.0), (106, 95.0), (109, 99.5)]

    assert "Rectangle" not in [pattern.name for pattern in patterns_in(lows_too_late)]


@pytest.mark.parametrize(
    "price, side, trigger, target, opposite", [(108.0, 1, 105.0, 120.0, 99.4), (95.0, -1, 99.3, 84.3, 105.0)]
)
def test_the_direction_follows_the_break(price, side, trigger, target, opposite):
    """More than half of the broken shapes once kept the direction that textbooks expect. The target is as far away as
    the shape is wide, and the stop is half an average bar beyond the line on the other side."""
    pattern = only([*TRIANGLE, (106, price)])

    assert (pattern.name, pattern.status) == ("Ascending Triangle", "completed")
    assert pattern.direction == ("bullish" if side > 0 else "bearish")
    assert (pattern.trigger_price, pattern.target_price) == (pytest.approx(trigger), pytest.approx(target))
    assert 0.4 < side * (opposite - pattern.invalidation_price) < 0.7


def test_a_close_back_between_the_lines_ends_a_break():
    """Every fifth pattern was once completed although the price had come back."""
    pattern = only([*RECTANGLE, (102, 107.0), (106, 103.0)])

    assert (pattern.name, pattern.direction, pattern.status) == ("Rectangle", "bullish", "invalidated")
    assert (pattern.trigger_price, pattern.target_price) == (pytest.approx(105.0), pytest.approx(110.0))


# ── Single lines ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "step, name, direction, opposite, against",
    [
        (0.2, "Horizontal Support Line", "neutral", "Horizontal Resistance Line", "neutral"),
        (0.6, "Ascending Support Line", "bullish", "Descending Resistance Line", "bearish"),
    ],
)
def test_a_line_that_rises_by_an_average_bar_or_less_is_horizontal(step, name, direction, opposite, against):
    lows = turns(0, 96.0, 90.0, 97.0, 90 + step, 101.0, 90 + 2 * step, 98.0, 90 + 3 * step, 104.0, 90 + 4 * step, 99.0)

    assert (name, direction) in [(pattern.name, pattern.direction) for pattern in patterns_in(lows)]
    assert (opposite, against) in [(pattern.name, pattern.direction) for pattern in patterns_in(mirrored(lows))]


@pytest.mark.parametrize("seed", range(10))
def test_a_level_with_six_touches_is_found(seed):
    """R squared cannot tell a flat line from noise, so two of three such levels were once left out."""
    rng = np.random.default_rng(seed)
    lows = [(9 + 18 * place, 100.0 + rng.uniform(-0.1, 0.1)) for place in range(6)]
    highs = [(18 * place, 100.0 + rng.uniform(3.0, 9.0)) for place in range(7)]
    touched = [
        sum(any(swing.index == bar and swing.kind == "low" for _, swing in pattern.points) for bar, _ in lows)
        for pattern in patterns_in(sorted([*lows, *highs]))
    ]

    assert max(touched, default=0) >= 5


def test_a_low_after_the_break_is_no_touch():
    """Two lows make a line, but the third one came after the price had already closed below it."""
    points = [(0, 100.0), (40, 90.0), (50, 97.0), (60, 92.0), (90, 101.0), (96, 93.5), (98, 99.0), (100, 96.0), (102, 100.0)]

    assert "Ascending Support Line" not in [pattern.name for pattern in patterns_in(points)]


def test_the_break_of_a_line_is_the_first_close_beyond_it():
    """It was once the newest bar beyond the line, so that every break looked fresh."""
    lows = turns(0, 104.0, 90.0, 97.0, 92.0, 101.0, 94.0, 98.0, 96.0, 105.0, 98.0, 103.0)
    points = [*lows, (106, 94.0), (110, 93.0)]
    pattern, = [pattern for pattern in patterns_in(points) if pattern.name.endswith("Support Line")]
    close = bars_through(points)["close"]
    below = close < 98.0 + 0.1 * (close.index - 90)

    assert (pattern.name, pattern.direction, pattern.status) == ("Ascending Support Line", "bearish", "completed")
    assert pattern.breakout_index == below[below].index[0] == 103
    assert pattern.support == pytest.approx(98.0 + 0.1 * (pattern.breakout_index - 90))


# ── Tops, bottoms, heads and shoulders ───────────────────────────────────

DOUBLE_TOP = [(0, 90.0), (40, 105.0), (60, 100.0), (80, 105.0), (100, 101.0)]
HEAD = [(0, 90.0), (40, 104.0), (52, 100.0), (66, 107.0), (80, 100.0), (92, 104.0), (100, 101.0)]


@pytest.mark.parametrize(
    "points, name, opposite, trigger, target, stop",
    [
        (DOUBLE_TOP, "Double Top", "Double Bottom", 100.0, 95.0, 105.0),
        ([*DOUBLE_TOP[:-1], (100, 102.0), (120, 105.0), (130, 102.0)], "Triple Top", "Triple Bottom", 100.0, 95.0, 105.0),
        (HEAD, "Head and Shoulders", "Inverse Head and Shoulders", 100.0, 93.0, 104.0),
    ],
)
def test_the_target_of_a_reversal_starts_at_the_neckline(points, name, opposite, trigger, target, stop):
    """Double tops once had no target, and that of a head and shoulders started from the last close."""
    pattern, upside_down = only(points), only(mirrored(points))

    assert (pattern.name, pattern.direction, pattern.status) == (name, "bearish", "forming")
    assert (pattern.trigger_price, pattern.target_price) == (pytest.approx(trigger), pytest.approx(target))
    assert stop < pattern.invalidation_price < stop + 0.3  # half an average bar beyond the tops or the right shoulder
    assert (upside_down.name, upside_down.direction) == (opposite, "bullish")
    assert upside_down.target_price == pytest.approx(200.0 - target)


@pytest.mark.parametrize("points", [DOUBLE_TOP[:-1], HEAD[:-1]])
def test_a_close_below_the_neckline_completes_a_reversal(points):
    pattern = only([*points, (110, 98.0), (115, 98.0)])
    close = bars_through([*points, (110, 98.0), (115, 98.0)])["close"]

    assert pattern.status == "completed" and pattern.breakout_index is not None
    assert close[pattern.breakout_index] < 100.0 <= close[pattern.breakout_index - 1] + 0.2


@pytest.mark.parametrize("points, name", [(DOUBLE_TOP[:-1], "Double Top"), (HEAD[:-1], "Head and Shoulders")])
def test_a_price_above_the_tops_ends_a_reversal_before_and_after_the_break(points, name):
    """Nearly half of the listed heads and shoulders had long been passed by the price."""
    passed = patterns_in([*points, (100, 102.0), (130, 114.0), (160, 98.0)])
    failed, = [pattern for pattern in patterns_in([*points, (105, 98.5), (130, 109.0)]) if pattern.name == name]

    assert name not in [pattern.name for pattern in passed]
    assert (failed.direction, failed.status) == ("bearish", "invalidated")


def test_a_price_above_the_right_shoulder_ends_a_head_and_shoulders():
    """Half of the forming ones had a later high above the right shoulder, some nearly as high as the head."""
    above_the_shoulder = patterns_in([*HEAD[:-1], (102, 101.5), (118, 105.5), (125, 102.0)])

    assert "Head and Shoulders" not in [pattern.name for pattern in above_the_shoulder]


@pytest.mark.parametrize(
    "points",
    [
        [(0, 90.0), (20, 105.0), (30, 100.0), (50, 115.0), (110, 100.0), (125, 105.0), (140, 101.5)],
        [(0, 90.0), (40, 105.0), (44, 101.0), (48, 105.0), (100, 102.5)],
    ],
    ids=["a higher price in between", "next to each other"],
)
def test_two_highs_at_the_same_price_can_still_be_no_double_top(points):
    assert "Double Top" not in [pattern.name for pattern in patterns_in(points)]


def test_a_high_of_long_ago_takes_no_partner_from_a_double_top():
    """Grouped by their price alone, every seventh open double top was missing in a history of 1,500 bars."""
    long_ago = [(0, 95.0), (30, 105.18), (60, 93.0), *turns(100, 101.0, 91.0, 101.0, 91.0, 101.0, 90.0, step=40)]
    tops = [(340, 105.0), (360, 100.0), (380, 105.1), (400, 101.0)]

    assert (340, 380) in [(pattern.start_index, pattern.end_index) for pattern in patterns_in([*long_ago, *tops])]


def test_tops_of_which_each_is_a_little_higher_are_not_one_level():
    """Neighbours were once compared in pairs, so that a rising row of highs became a triple top."""
    rising = [(0, 90.0), (20, 105.0), (40, 100.0), (60, 105.1), (80, 100.5), (100, 105.2), (120, 101.0)]

    assert [pattern.name for pattern in patterns_in(rising) if "Top" in pattern.name] == ["Double Top"]


@pytest.mark.parametrize(
    "points",
    [
        [(0, 90.0), (40, 101.5), (52, 100.0), (66, 107.0), (80, 100.0), (92, 105.0), (100, 102.0)],
        [(0, 90.0), (40, 105.8), (52, 100.0), (66, 107.0), (80, 100.0), (92, 105.6), (100, 102.0)],
        [(0, 90.0), (40, 104.0), (52, 98.5), (66, 107.0), (80, 102.0), (92, 105.0), (104, 103.0)],
        [(0, 90.0), (30, 104.0), (40, 100.0), (50, 107.0), (80, 100.0), (110, 104.0), (118, 102.0)],
    ],
    ids=["unequal shoulders", "a head hardly above them", "steep neckline", "one side three times as long"],
)
def test_a_head_and_shoulders_out_of_proportion_is_none(points):
    """Every third one once had shoulders or a neckline that nobody would draw."""
    assert "Head and Shoulders" not in [pattern.name for pattern in patterns_in(points)]


# ── Flags and cups ───────────────────────────────────────────────────────

FLAG = [(0, 100.0), (30, 98.0), (60, 101.0), (70, 99.0), (82, 111.0),
        (88, 108.5), (94, 110.5), (100, 108.0), (106, 110.0), (112, 107.5), (117, 109.0)]
PENNANT = [*FLAG[:5], (88, 107.0), (94, 110.4), (100, 107.6), (106, 109.8), (112, 108.2), (115, 109.0)]
CUP = [(0, 104.0), *[(20 + bar, 100.0 + 12.0 * x * x) for bar, x in enumerate(np.linspace(-1.0, 1.0, 100))]]


@pytest.mark.parametrize(
    "points, name, opposite",
    [(FLAG, "Bull Flag", "Bear Flag"), (PENNANT, "Bull Pennant", "Bear Pennant")],
)
def test_a_pause_after_a_steep_move_expects_the_same_move_again(points, name, opposite):
    pattern, upside_down = only(points), only(mirrored(points))

    assert (pattern.name, pattern.direction, pattern.status) == (name, "bullish", "forming")
    assert pattern.target_price - pattern.trigger_price == pytest.approx(12.0)  # the pole from 99 to 111
    assert (upside_down.name, upside_down.direction) == (opposite, "bearish")


def test_the_pause_begins_after_the_tip_of_the_pole():
    """A last jump of more than half the pole was once taken for a pause that gave it back."""
    jump = [*FLAG[:4], (81, 104.0), *FLAG[4:]]

    assert only(jump).name == "Bull Flag"


def test_a_flag_that_breaks_against_its_pole_is_none():
    """Such a flag was once listed as bullish after the price had fallen out of it."""
    assert not [pattern.name for pattern in patterns_in([*FLAG, (122, 104.0)]) if "Flag" in pattern.name]


@pytest.mark.parametrize(
    "points",
    [
        [*FLAG[:5], (88, 103.0), (94, 107.0), (100, 102.0), (106, 106.0), (112, 101.0), (117, 104.0)],
        [(0, 100.0), (30, 99.0), *[(bar, price) for bar, price in FLAG if bar > 70]],
        [*FLAG[:5], (88, 109.5), (94, 111.0), (100, 108.3), (106, 111.0), (112, 107.1), (117, 109.0)],
        [*FLAG[:5], (88, 105.5), (94, 108.0), (100, 106.6), (106, 109.1), (112, 107.7), (118, 110.2), (122, 109.0)],
        [*FLAG[:5], (88, 108.0), (104, 110.0), (110, 107.0), (117, 109.0)],
        [*FLAG[:4], (77, 119.0), (80, 108.0), *FLAG[4:]],
        [*FLAG[:5], (85, 109.0), (90, 115.0), (96, 105.5), (102, 112.0), (108, 105.7), (114, 109.0), (117, 107.0)],
    ],
    ids=["gives back most of the pole", "a slow rise in place of a pole", "widens", "rises again",
         "two points on each side", "a rebound from far beyond the tip", "a move that went on after the tip"],
)
def test_other_pauses_are_no_flags(points):
    """The last two were three of four flags: the tip was any high, so that the pause gave back far more than half."""
    names = [pattern.name for pattern in patterns_in(points)]

    assert not [name for name in names if "Flag" in name or "Pennant" in name]


@pytest.mark.parametrize(
    "points, name, opposite, stop",
    [
        ([*CUP, (126, 109.0), (132, 110.5)], "Cup and Handle", "Inverted Cup and Handle", 106.0),
        ([*CUP, (122, 111.5)], "Rounding Bottom", "Rounding Top", 100.0),
    ],
)
def test_a_bowl_has_a_target_one_depth_above_its_rim(points, name, opposite, stop):
    pattern, upside_down = only(points), only(mirrored(points))

    assert (pattern.name, pattern.direction, pattern.status) == (name, "bullish", "forming")
    assert (pattern.trigger_price, pattern.target_price) == (pytest.approx(112.0), pytest.approx(124.0, abs=0.1))
    assert pattern.invalidation_price == pytest.approx(stop, abs=0.2)
    assert (upside_down.name, upside_down.direction) == (opposite, "bearish")


def test_a_cup_begins_at_the_first_of_two_left_rims():
    two_rims = [(0, 104.0), (10, 112.0), (14, 110.5), (18, 112.0), (40, 101.0), (70, 100.0), (100, 101.0), (122, 112.0),
                (128, 109.0), (134, 110.5)]
    cup, = [pattern for pattern in patterns_in(two_rims) if pattern.name == "Cup and Handle"]

    assert (cup.start_index, cup.end_index) == (10, 122)


def test_a_right_rim_far_above_the_left_one_makes_no_cup():
    """Only a wick can reach that far: a close half an average bar beyond the left rim completes the cup."""
    frame = bars_through([*CUP, (126, 109.0), (132, 110.5)])
    frame.loc[119, "high"] += 3.0

    assert detect_classic_patterns(frame) == []


@pytest.mark.parametrize(
    "points",
    [
        [(0, 97.0), (20, 100.0), (80, 97.0), (90, 97.2), (100, 96.9), (120, 97.2), (150, 97.0)],
        [(0, 104.0), (20, 112.0), (70, 100.0), (120, 112.0), (126, 109.0), (132, 110.5)],
        [(0, 100.0), (60, 100.0), (70, 88.0), (80, 100.0), (120, 100.0)],
    ],
    ids=["a fall that turns sideways", "a sharp V", "a spike"],
)
def test_other_turns_are_no_bowls(points):
    """A fall from 100 to 97 that went sideways was once a bullish cup and handle."""
    names = {pattern.name for pattern in patterns_in(points)}

    assert not names & {"Cup and Handle", "Rounding Bottom", "Inverted Cup and Handle", "Rounding Top"}
