"""Double and triple tops and bottoms, and head-and-shoulders."""

from __future__ import annotations

from itertools import combinations
from typing import List, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from ..common import MIN_LEG_BARS, Swing, swing_runs
from .config import ClassicPatternResult
from .utils import Chart, Line, follow_from_last_point, line_through, side_of

# Proportions of a head-and-shoulders, as shares of its height from the neckline to the head. They are drawing rules:
# nothing we measured shows that better proportions predict anything.
MAX_SHOULDER_DIFFERENCE = 0.35
MIN_HEAD_START = 0.25  # how far the head stands out from the higher shoulder
MAX_NECKLINE_DRIFT = 0.5
MAX_TIME_RATIO = 2.0  # one side may last this much longer than the other


def _equal_extremes(chart: Chart, points: Sequence[Swing]) -> List[Tuple[Swing, ...]]:
    """Groups of highs, or of lows, at the same price that no bar in between has passed."""
    if len(points) < 2:
        return []
    side = side_of(points[0])
    heights = side * np.log(chart.extremes(side)) / chart.unit
    tolerance, longest = chart.cfg.tolerance_atr, chart.cfg.max_pattern_span_bars

    def bars_apart(first: Swing, second: Swing) -> int:
        """Bars between two points, or the longest span if they make no pair."""
        bars = second.index - first.index
        if 2 * MIN_LEG_BARS <= bars < longest:
            lower, upper = sorted((heights[first.index], heights[second.index]))
            if upper - lower <= tolerance and heights[first.index : second.index].max() <= upper + tolerance:
                return bars
        return longest

    # Complete linkage joins the nearest points first, and only those of which every two make a pair. Joined by price,
    # highs of long ago would take away the partners of the latest ones.
    apart = [bars_apart(*pair) for pair in combinations(points, 2)]
    labels = fcluster(linkage(apart, "complete"), longest - 1, "distance")
    groups = (tuple(point for point, own in zip(points, labels) if own == label) for label in np.unique(labels))
    return [group for group in groups if len(group) > 1]


def detect_tops_bottoms(chart: Chart) -> List[ClassicPatternResult]:
    """Two or more highs, or lows, at the same level. A close beyond the furthest price in between completes them."""
    found = []
    for kind, word, inner_name in (("high", "Top", "low"), ("low", "Bottom", "high")):
        for group in _equal_extremes(chart, [swing for swing in chart.swings if swing.kind == kind]):
            side = side_of(group[0])
            first, last = group[0].index, group[-1].index
            inner = side * chart.extremes(-side)[first + 1 : last]
            at = int(np.argmin(inner))
            neckline = Swing(first + 1 + at, inner_name, float(side * inner[at]))
            extreme = side * max(side * point.price for point in group)
            pattern = follow_from_last_point(
                chart,
                f"{'Double' if len(group) == 2 else 'Triple'} {word}",
                tuple(sorted([(word.lower(), point) for point in group] + [("neckline", neckline)], key=_bar)),
                side=-side,
                trigger=Line((neckline,)),
                height=abs(extreme - neckline.price),
                invalidation=chart.shifted(extreme, side * chart.cfg.tolerance_atr),
            )
            found.append(pattern)
    return [pattern for pattern in found if pattern is not None]


def _bar(point: Tuple[str, Swing]) -> int:
    return point[1].index


def detect_head_shoulders(chart: Chart) -> List[ClassicPatternResult]:
    """Five swings in a row whose middle one, the head, stands out from two similar shoulders. A close beyond the
    line through the two points in between, the neckline, completes them. A price beyond the right shoulder ends them:
    half of all forming ones had since left it behind, and no one would still see that shape."""
    found = []
    for run in swing_runs(chart.swings, 5):
        left, neck_left, head, neck_right, right = run
        side = side_of(head)
        neckline = line_through(neck_left, neck_right)
        height = side * (head.price - neckline.at(head.index))
        shoulders = [side * (point.price - neckline.at(point.index)) for point in (left, right)]
        drift = abs(neckline.at(right.index) - neckline.at(left.index))
        times = sorted((head.index - left.index, right.index - head.index))
        if (
            min(height, *shoulders) <= 0
            or abs(left.price - right.price) > MAX_SHOULDER_DIFFERENCE * height
            or side * head.price - max(side * left.price, side * right.price) < MIN_HEAD_START * height
            or drift > MAX_NECKLINE_DRIFT * height
            or times[1] > MAX_TIME_RATIO * times[0]
        ):
            continue
        names = ("left shoulder", "neckline", "head", "neckline", "right shoulder")
        pattern = follow_from_last_point(
            chart,
            "Head and Shoulders" if side > 0 else "Inverse Head and Shoulders",
            tuple(zip(names, run)),
            side=-side,
            trigger=neckline,
            height=float(height),
            invalidation=chart.shifted(right.price, side * chart.cfg.tolerance_atr),
        )
        if pattern is not None:
            found.append(pattern)
    return found
