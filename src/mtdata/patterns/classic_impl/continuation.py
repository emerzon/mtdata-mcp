"""Flags and pennants, and the bowls: cups with a handle and roundings."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common import MIN_LEG_BARS, Swing
from .config import ClassicPatternResult
from .shapes import FLAT_SHARE, pair_lines
from .utils import Chart, Line, best_line, follow_from_last_point, side_of

MAX_GIVE_BACK = 0.5  # of the pole, or of the depth of a cup, in the pause that follows
MAX_POLE_BARS = 20
MIN_PAUSE_BARS = 10
MIN_BOWL_BARS = 40
RIM_HEIGHT = (0.8, 1.2)  # height of the right rim, in depths of the cup
# How high the price may stand in the middle half of a bowl, in depths. A sharp V reaches 0.5 there and a parabola
# 0.25. With wiggles of an ATR this keeps two thirds of drawn parabolas and 7% of drawn Vs.
MAX_MIDDLE_HEIGHT = 0.45


def _flag(chart: Chart, swings: Sequence[Swing], side: int) -> Optional[ClassicPatternResult]:
    """The latest flag or pennant whose pole points up for side 1 and down for side -1."""
    inner = chart.extremes(-side)
    tips = [swing for swing in swings if side_of(swing) == side and chart.count - swing.index > MIN_PAUSE_BARS]
    for tip in reversed(tips):
        if chart.count - tip.index > chart.cfg.max_consolidation_bars + chart.cfg.breakout_lookback_bars:
            break
        first = max(0, tip.index - MAX_POLE_BARS)
        start = first + int(np.argmin(side * inner[first : tip.index + 1]))
        if side * chart.atr(tip.price, inner[start]) < chart.cfg.min_height_atr:
            continue
        pause = [swing for swing in swings if swing.index >= tip.index]
        upper, lower = (best_line(chart, [s for s in pause if s.kind == kind], 2) for kind in ("high", "low"))
        if upper is None or lower is None or max(len(upper.touches), len(lower.touches)) < 3:
            continue
        pair = pair_lines(chart, upper, lower)
        if pair is None or not MIN_PAUSE_BARS <= pair.at - tip.index <= chart.cfg.max_consolidation_bars:
            continue
        pole = side * (tip.price - float(inner[start]))
        given_back = side * (tip.price - inner[tip.index + 1 : pair.at])
        # The tip is the end of the move, so nothing until the break goes far beyond it
        beyond = side * chart.atr(chart.extremes(side)[start : pair.at], tip.price)
        runs_on = side * (pair.upper_rise if side > 0 else pair.lower_rise) > FLAT_SHARE
        widens = pair.upper_rise - pair.lower_rise > FLAT_SHARE
        breaks_back = pair.broken is not None and side_of(pair.broken.touches[0]) != side
        if (
            beyond.max() > chart.cfg.tolerance_atr
            or given_back.max() > MAX_GIVE_BACK * pole
            or runs_on
            or widens
            or breaks_back
        ):
            continue
        narrows = pair.lower_rise - pair.upper_rise > FLAT_SHARE
        name = f"{'Bull' if side > 0 else 'Bear'} {'Pennant' if narrows else 'Flag'}"
        base = Swing(start, "low" if side > 0 else "high", float(inner[start]))
        pattern = pair.result(chart, name, side, "bullish" if side > 0 else "bearish", pole)
        points = [("pole start", base), ("pole tip", tip), *(point for point in pair.points if point[1] != tip)]
        return replace(pattern, points=tuple(points))
    return None


def detect_flags(chart: Chart) -> List[ClassicPatternResult]:
    """A steep move, the pole, and a pause between two lines that keeps at least half of it. Two parallel lines make
    a flag, two that approach each other a pennant."""
    # The swings of a pause are smaller than those of the trend
    swings = chart.find_swings(chart.cfg.swing_atr / 2)
    found = (_flag(chart, swings, side) for side in (1, -1))
    return [pattern for pattern in found if pattern is not None]


def _bowl(chart: Chart, rim: Swing) -> Optional[ClassicPatternResult]:
    """The bowl that begins at a swing high and opens upwards, or at a swing low and opens downwards."""
    side = side_of(rim)
    trigger = Line((rim,))
    end = min(chart.count, rim.index + chart.cfg.max_pattern_span_bars)
    broken_at = chart.first_break(trigger, side, rim.index + 1, end)
    end = end if broken_at is None else broken_at
    if end - rim.index < MIN_BOWL_BARS:
        return None

    # As if the bowl opened upwards: prices above its lowest point, in depths
    lows = side * chart.extremes(-side)[rim.index : end]
    lowest = int(np.argmin(lows))
    bottom = Swing(rim.index + lowest, "low" if side > 0 else "high", float(side * lows[lowest]))
    depth = side * (rim.price - bottom.price)
    if side * chart.atr(rim.price, bottom.price) < chart.cfg.min_height_atr or bottom.index + 1 >= end:
        return None
    heights = side * (chart.extremes(side)[bottom.index + 1 : end] - bottom.price) / depth
    highest = int(np.argmax(heights))
    right = Swing(bottom.index + 1 + highest, rim.kind, float(bottom.price + side * depth * heights[highest]))
    has_rim = RIM_HEIGHT[0] <= heights[highest] <= RIM_HEIGHT[1]
    has_handle = has_rim and end - 1 - right.index >= MIN_LEG_BARS
    if not has_handle and not has_rim and broken_at is None:
        return None

    last = right.index if has_handle or broken_at is None else broken_at
    quarter = (last - rim.index) // 4
    middle = side * (chart.close[rim.index + quarter : last - quarter] - bottom.price) / depth
    if last - rim.index < MIN_BOWL_BARS or middle.max() > MAX_MIDDLE_HEIGHT:
        return None
    if has_handle:
        return follow_from_last_point(
            chart,
            "Cup and Handle" if side > 0 else "Inverted Cup and Handle",
            (("left rim", rim), ("bottom" if side > 0 else "top", bottom),
             ("right rim", replace(right, confirmed_at=right.index + MIN_LEG_BARS))),
            side=side,
            trigger=trigger,
            height=depth,
            invalidation=right.price - side * MAX_GIVE_BACK * depth,
        )
    return follow_from_last_point(
        chart,
        "Rounding Bottom" if side > 0 else "Rounding Top",
        (("left rim", rim), ("bottom" if side > 0 else "top", replace(bottom, confirmed_at=last))),
        side=side,
        trigger=trigger,
        height=depth,
        invalidation=chart.shifted(bottom.price, -side * chart.cfg.tolerance_atr),
    )


def detect_bowls(chart: Chart) -> List[ClassicPatternResult]:
    """Broad turns back to the price where they began: a cup with a handle if the price pauses at the rim, else a
    rounding. A close beyond the left rim completes both."""
    found: Dict[Tuple[int, str], ClassicPatternResult] = {}
    for rim in chart.swings:
        pattern = _bowl(chart, rim)
        if pattern is not None:
            # Of several rims above the same bottom the first counts
            found.setdefault((pattern.points[1][1].index, rim.kind), pattern)
    return list(found.values())
