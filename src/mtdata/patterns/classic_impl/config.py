"""Settings and results of the chart pattern search."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..common import DEFAULT_SWING_ATR, Swing

# Fewer bars hold too few swings for these shapes.
MIN_BARS = 100


@dataclass
class ClassicDetectorConfig:
    """Settings of the chart pattern search. Sizes count in median ATR(14) of the analysed bars, so that they mean
    the same on every symbol and timeframe: 150 bars show 0.75 to 0.93 patterns on each one from M1 to D1. They are
    rules for drawing. With six other values, too, the target came first as often as by chance."""

    swing_atr: float = DEFAULT_SWING_ATR  # smallest swing
    tolerance_atr: float = 0.5  # a swing this close to a line or level touches it, a close this far beyond breaks it
    min_height_atr: float = 6.0  # shortest pole of a flag and flattest cup
    max_consolidation_bars: int = 60  # longest pause after a pole
    breakout_lookback_bars: int = 8  # a line that broke earlier is not listed
    max_pattern_span_bars: int = 250  # from the first point to the break or to the newest bar
    max_pattern_age_bars: int = 300  # since the break or the last point
    max_bars: int = 1500  # newest bars that are analysed
    scan_historical: bool = False  # look for older patterns, too, as every bar showed them at the time


@dataclass(frozen=True)
class ClassicPatternResult:
    """One chart pattern.

    ``direction`` is what textbooks expect and, after a break, where the price broke out. ``status`` is "forming"
    until a close breaks the pattern, then "completed" until the price meets the target ("target_reached") or comes
    back ("invalidated"). "expired" patterns of a historical scan never broke and are gone.
    """

    name: str
    direction: str
    status: str
    points: Tuple[Tuple[str, Swing], ...]  # turning points with their names, in the order of time
    # Lines that can break either way have a support, a resistance or both, the other patterns a trigger: a close
    # beyond it completes them. Sloping lines are measured at the newest bar, or at the bar that broke them.
    support: Optional[float] = None
    resistance: Optional[float] = None
    trigger_price: Optional[float] = None
    target_price: Optional[float] = None
    invalidation_price: Optional[float] = None
    breakout_index: Optional[int] = None
    confirmed_at_index: int = 0  # first bar at whose close the pattern could be known

    @property
    def start_index(self) -> int:
        return self.points[0][1].index

    @property
    def end_index(self) -> int:
        """Bar of the last event: the break, or the last turning point."""
        return self.points[-1][1].index if self.breakout_index is None else self.breakout_index


def validate_classic_detector_config(cfg: ClassicDetectorConfig) -> List[str]:
    """What is wrong with the settings, in words; empty if nothing is."""
    problems = []
    for name in ("swing_atr", "tolerance_atr", "min_height_atr"):
        value = getattr(cfg, name)
        if not (math.isfinite(value) and value > 0):
            problems.append(f"{name} must be a number above 0, got {value}")
    if not problems and 2 * cfg.tolerance_atr >= cfg.swing_atr:
        problems.append(
            f"tolerance_atr must be less than half of swing_atr ({cfg.swing_atr:g}), got {cfg.tolerance_atr:g}"
        )
    for name in ("max_consolidation_bars", "breakout_lookback_bars", "max_pattern_span_bars", "max_pattern_age_bars"):
        if getattr(cfg, name) < 1:
            problems.append(f"{name} must be at least 1, got {getattr(cfg, name)}")
    if cfg.max_bars < MIN_BARS:
        problems.append(f"max_bars must be at least {MIN_BARS}, got {cfg.max_bars}")
    return problems
