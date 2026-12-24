"""Trend lines and the shapes that two of them make: channels, rectangles, triangles, wedges and broadenings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..common import Swing, interval_overlap_ratio
from .config import ClassicPatternResult
from .utils import Chart, Line, side_of, status_after_line_break

# Two lines are parallel if their distance changes by less than this share, and a line is flat if it moves by less
# than this share of the distance. The touch tolerance leaves about as much open at the usual distance of 5 ATR.
FLAT_SHARE = 0.2


@dataclass(frozen=True)
class LinePair:
    """Two lines that run side by side and have not met."""

    upper: Line
    lower: Line
    points: Tuple[Tuple[str, Swing], ...]
    broken: Optional[Line]  # the line that broke first
    at: int  # bar of the break, or the newest bar
    upper_rise: float  # from the first to the last touch, as a share of the width
    lower_rise: float
    width: float  # greatest distance of the lines

    def result(self, chart: Chart, name: str, side: int, direction: str, height: float) -> ClassicPatternResult:
        """The pattern with the prices of a break on one side, 1 for up and -1 for down. Side 0 can break both ways
        and has the prices of the two lines instead."""
        support, resistance = float(self.lower.at(self.at)), float(self.upper.at(self.at))
        trigger = target = invalidation = None
        if side:
            trigger, opposite = (resistance, support) if side > 0 else (support, resistance)
            invalidation = chart.shifted(opposite, -side * chart.cfg.tolerance_atr)
            target = trigger + side * height
            target = target if target > 0 else None
            support = resistance = None
        return ClassicPatternResult(
            name=name,
            direction=direction,
            status="forming" if self.broken is None else status_after_line_break(chart, self.broken, target),
            points=self.points,
            support=support,
            resistance=resistance,
            trigger_price=trigger,
            target_price=target,
            invalidation_price=invalidation,
            breakout_index=None if self.broken is None else self.at,
            confirmed_at_index=max(point.confirmed_at for _, point in self.points),
        )


def pair_lines(chart: Chart, upper: Line, lower: Line) -> Optional[LinePair]:
    """Two lines as a pair, unless one broke before the other was known, or they met."""
    points = sorted(
        [("upper line", touch) for touch in upper.touches] + [("lower line", touch) for touch in lower.touches],
        key=lambda point: point[1].index,
    )
    broken = min(
        (line for line in (upper, lower) if line.broken_at is not None), key=lambda line: line.broken_at, default=None
    )
    at = chart.count - 1 if broken is None else broken.broken_at
    start, end = points[0][1].index, points[-1][1].index
    widths = [float(upper.at(index) - lower.at(index)) for index in (start, end, at)]
    together = interval_overlap_ratio(
        upper.touches[0].index, upper.touches[-1].index, lower.touches[0].index, lower.touches[-1].index
    )
    if min(widths) <= 0 or together < 0.5:
        return None
    if broken is not None and any(touch.confirmed_at >= at for _, touch in points):
        return None
    width = max(widths[:2])
    upper_rise, lower_rise = (float(line.at(end) - line.at(start)) / width for line in (upper, lower))
    return LinePair(upper, lower, tuple(points), broken, at, upper_rise, lower_rise, width)


def name_pair(upper_rise: float, lower_rise: float) -> Optional[Tuple[str, str]]:
    """Textbook name and direction of two lines side by side."""
    if abs(upper_rise - lower_rise) <= FLAT_SHARE:
        rise = (upper_rise + lower_rise) / 2
        if abs(rise) <= FLAT_SHARE:
            return "Rectangle", "neutral"
        return ("Ascending Channel", "bullish") if rise > 0 else ("Descending Channel", "bearish")
    if upper_rise > lower_rise:
        opens_both_ways = upper_rise > FLAT_SHARE and lower_rise < -FLAT_SHARE
        return ("Broadening Formation", "neutral") if opens_both_ways else None
    if abs(upper_rise) <= FLAT_SHARE < lower_rise:
        return "Ascending Triangle", "bullish"
    if upper_rise < -FLAT_SHARE and abs(lower_rise) <= FLAT_SHARE:
        return "Descending Triangle", "bearish"
    if upper_rise < 0 < lower_rise:
        return "Symmetrical Triangle", "neutral"
    return ("Rising Wedge", "bearish") if upper_rise > 0 else ("Falling Wedge", "bullish")


def detect_shapes(chart: Chart) -> List[ClassicPatternResult]:
    """The shape that the line above the price and the one below it make."""
    upper, lower = chart.lines
    pair = pair_lines(chart, upper, lower) if upper is not None and lower is not None else None
    named = None if pair is None else name_pair(pair.upper_rise, pair.lower_rise)
    if named is None:
        return []
    name, direction = named
    # Only triangles and wedges have a side on which textbooks expect the break
    side = {"bullish": 1, "bearish": -1, "neutral": 0}[direction] if "Channel" not in name else 0
    if pair.broken is not None:
        side = side_of(pair.broken.touches[0])
        direction = "bullish" if side > 0 else "bearish"
    return [pair.result(chart, name, side, direction, pair.width)]


def _trend_line(chart: Chart, line: Line) -> ClassicPatternResult:
    side = side_of(line.touches[0])
    rise = chart.atr(line.at(line.touches[-1].index), line.touches[0].price)
    # The tolerance at both ends hides a smaller slope
    slope = "Horizontal" if abs(rise) <= 2 * chart.cfg.tolerance_atr else "Ascending" if rise > 0 else "Descending"
    # Textbooks read rising lows as an uptrend and falling highs as a downtrend
    direction = {("Ascending", -1): "bullish", ("Descending", 1): "bearish"}.get((slope, side), "neutral")
    status = "forming"
    if line.broken_at is not None:
        direction = "bullish" if side > 0 else "bearish"
        status = status_after_line_break(chart, line, None)
    price = float(line.at(chart.count - 1 if line.broken_at is None else line.broken_at))
    return ClassicPatternResult(
        name=f"{slope} {'Resistance' if side > 0 else 'Support'} Line",
        direction=direction,
        status=status,
        points=tuple(("upper line" if side > 0 else "lower line", touch) for touch in line.touches),
        support=price if side < 0 else None,
        resistance=price if side > 0 else None,
        breakout_index=line.broken_at,
        confirmed_at_index=max(touch.confirmed_at for touch in line.touches),
    )


def detect_trend_lines(chart: Chart) -> List[ClassicPatternResult]:
    return [_trend_line(chart, line) for line in chart.lines if line is not None]
