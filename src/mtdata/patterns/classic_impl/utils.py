"""Swings, distances in ATR and straight lines for the chart pattern detectors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..common import Prices, Swing, find_swings, first_event, median_atr_share
from .config import ClassicDetectorConfig, ClassicPatternResult


def side_of(swing: Swing) -> int:
    """1 for a high, -1 for a low."""
    return 1 if swing.kind == "high" else -1


@dataclass(frozen=True)
class Line:
    """A straight line that starts at its first touch. A level is a line without slope."""

    touches: Tuple[Swing, ...]
    slope: float = 0.0
    broken_at: Optional[int] = None  # first close beyond it

    def at(self, index: Any) -> Any:
        """Price at one or more bars. A falling line stays above zero."""
        start = self.touches[0]
        return np.maximum(start.price + self.slope * (index - start.index), 1e-9 * start.price)


def line_through(first: Swing, second: Swing) -> Line:
    return Line((first, second), (second.price - first.price) / (second.index - first.index))


class Chart:
    """The analysed bars with their swings. Distances count in median ATR(14), measured in percent.

    ``whole`` is the chart of which these bars are the beginning. What came later decides how a break ended.
    """

    def __init__(
        self,
        prices: Prices,
        cfg: ClassicDetectorConfig,
        price: Optional[float] = None,
        whole: Optional["Chart"] = None,
        smoothed: Optional[Prices] = None,
    ) -> None:
        self._prices, self._smoothed = prices, smoothed
        _, high, low, self.close = prices
        self.whole = whole or self
        # A price from after the last bar can touch a target or an end, but it breaks no line until its bar closes
        newest = [] if price is None else [price]
        self._extremes = {1: np.r_[high, newest], -1: np.r_[low, newest]}
        self.cfg = cfg
        self.count = self.close.size
        self.unit = median_atr_share(high, low, self.close)
        self.swings = self.find_swings(cfg.swing_atr)

    def find_swings(self, size_atr: float) -> List[Swing]:
        """Turning points that later bars have confirmed."""
        found = find_swings(*self._prices, size_atr * self.unit, self._smoothed)
        return [swing for swing in found if swing.confirmed_at is not None]

    @cached_property
    def lines(self) -> List[Optional[Line]]:
        """The best line above the price and the best one below it."""
        recent = [swing for swing in self.swings if self.count - swing.index <= self.cfg.max_pattern_span_bars]
        return [best_line(self, [swing for swing in recent if swing.kind == kind]) for kind in ("high", "low")]

    def until(self, end: int) -> "Chart":
        """The chart as it was after the first ``end`` bars."""
        if end == self.count:
            return self
        prices, smoothed = (
            own and tuple(values[:end] for values in own) for own in (self._prices, self._smoothed)
        )
        return Chart(prices, self.cfg, whole=self, smoothed=smoothed)

    def atr(self, price: Any, reference: Any) -> Any:
        """How far prices are above a reference, in ATR."""
        return np.log(price / reference) / self.unit

    def shifted(self, price: float, atr: float) -> float:
        """The price that is ``atr`` ATR above another one."""
        return price * math.exp(atr * self.unit)

    def extremes(self, side: int) -> np.ndarray:
        """Highs for side 1, lows for side -1, followed by the price from after the last bar if there is one."""
        return self._extremes[side]

    def extremes_after_close(self, side: int, index: int) -> np.ndarray:
        """What the price reached on one side from the close of a bar on: this close, then the extremes after it."""
        return np.r_[self.close[index], self._extremes[side][index + 1 :]]

    def first_break(self, line: Line, side: int, start: int, end: Optional[int] = None) -> Optional[int]:
        """First bar from ``start`` on that closes beyond a line, above it for side 1 and below it for side -1."""
        index = np.arange(start, self.count if end is None else end)
        beyond = np.flatnonzero(side * self.atr(self.close[index], line.at(index)) > self.cfg.tolerance_atr)
        return int(index[beyond[0]]) if beyond.size else None


def best_line(chart: Chart, points: Sequence[Swing], min_touches: int = 3) -> Optional[Line]:
    """The line through two highs, or two lows, that most of the others touch and that no close in between crosses.
    Of several the longest. A line that broke before the look-back is gone."""
    cfg = chart.cfg
    best, best_rank = None, (min_touches, 0)
    for first, second in combinations(points, 2):
        line = line_through(first, second)
        broken_at = chart.first_break(line, side_of(first), first.index)
        if broken_at is not None and broken_at < chart.count - cfg.breakout_lookback_bars:
            continue
        # Swings that only later bars confirmed were unknown when the line broke
        touches = tuple(
            point
            for point in points
            if point.index >= first.index
            and abs(chart.atr(point.price, line.at(point.index))) <= cfg.tolerance_atr
            and (broken_at is None or point.confirmed_at < broken_at)
        )
        rank = (len(touches), touches[-1].index - first.index if touches else 0)
        if second in touches and rank > best_rank:
            best, best_rank = Line(touches, line.slope, broken_at), rank
    return best


def status_after_line_break(chart: Chart, line: Line, target: Optional[float]) -> str:
    """State of a pattern whose line broke: it lasts until the price touches the target or closes back on the old
    side of the line."""
    side, whole = side_of(line.touches[0]), chart.whole
    after = np.arange(line.broken_at, whole.count)
    back = side * chart.atr(whole.close[after], line.at(after)) < -chart.cfg.tolerance_atr
    best = side * whole.extremes_after_close(side, line.broken_at)
    reached = best >= (np.inf if target is None else side * target)
    return first_event(reached, np.pad(back, (0, best.size - back.size))) or "completed"


def follow_from_last_point(
    chart: Chart,
    name: str,
    points: Tuple[Tuple[str, Swing], ...],
    *,
    side: int,
    trigger: Line,
    height: float,
    invalidation: float,
) -> Optional[ClassicPatternResult]:
    """A pattern that a close beyond its trigger completes, above it for side 1 and below it for side -1. It is void,
    and None, if the price touches the invalidation price first or if nothing happens within the longest span."""
    start = points[-1][1].index + 1
    end = min(chart.count, points[0][1].index + chart.cfg.max_pattern_span_bars)
    broken_at = chart.first_break(trigger, side, start, end)
    against = side * (chart.extremes(-side) - invalidation) <= 0
    if against[start : None if broken_at is None else broken_at + 1].any() or (broken_at is None and end < chart.count):
        return None

    at = chart.count - 1 if broken_at is None else broken_at
    trigger_price = float(trigger.at(at))
    target = trigger_price + side * height
    status = "forming"
    if broken_at is not None:
        reached = side * (chart.whole.extremes_after_close(side, broken_at) - target) >= 0
        void = side * (chart.whole.extremes_after_close(-side, broken_at) - invalidation) <= 0
        status = first_event(reached, void) or "completed"
    return ClassicPatternResult(
        name=name,
        direction="bullish" if side > 0 else "bearish",
        status=status,
        points=points,
        trigger_price=trigger_price,
        target_price=target if target > 0 else None,
        invalidation_price=invalidation,
        breakout_index=broken_at,
        confirmed_at_index=max(point.confirmed_at or point.index for _, point in points),
    )
