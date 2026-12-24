"""Chart patterns: trend lines, channels, triangles, wedges, tops, head-and-shoulders, cups, flags and the like."""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

import pandas as pd

from .classic_impl.config import (
    MIN_BARS,
    ClassicDetectorConfig,
    ClassicPatternResult,
    validate_classic_detector_config,
)
from .classic_impl.continuation import detect_bowls, detect_flags
from .classic_impl.reversal import detect_head_shoulders, detect_tops_bottoms
from .classic_impl.shapes import detect_shapes, detect_trend_lines
from .classic_impl.utils import Chart
from .common import first_event, interval_overlap_ratio, ohlc_arrays

__all__ = [
    "ClassicDetectorConfig", "ClassicPatternResult", "detect_classic_patterns", "validate_classic_detector_config",
]

# The most telling shape first: a flag says more about its swings than the channel that they also make
_DETECTORS = (detect_flags, detect_bowls, detect_head_shoulders, detect_shapes, detect_tops_bottoms, detect_trend_lines)


def _detect(chart: Chart) -> List[ClassicPatternResult]:
    """Patterns that are there at the newest bar, and those that broke within the age limit. A pattern whose swings
    all belong to an earlier one is left out: the tops of a rectangle are no triple top."""
    if chart.unit <= 0:
        return []
    oldest = chart.count - chart.cfg.max_pattern_age_bars
    kept: List[ClassicPatternResult] = []
    for pattern in (pattern for detect in _DETECTORS for pattern in detect(chart) if pattern.end_index >= oldest):
        own = {(swing.index, swing.kind) for name, swing in pattern.points if name != "neckline"}
        if not any(own <= {(swing.index, swing.kind) for _, swing in other.points} for other in kept):
            kept.append(pattern)
    return kept


def _since(chart: Chart, pattern: ClassicPatternResult) -> ClassicPatternResult:
    """What became of a pattern that the newest bar does not show any more."""
    if pattern.breakout_index is None:
        return replace(pattern, status="expired")
    if pattern.status != "completed" or pattern.target_price is None:
        return pattern
    side = 1 if pattern.direction == "bullish" else -1
    after = slice(pattern.breakout_index + 1, None)
    reached = side * (chart.extremes(side)[after] - pattern.target_price) >= 0
    void = side * (chart.extremes(-side)[after] - pattern.invalidation_price) <= 0
    return replace(pattern, status=first_event(reached, void) or "completed")


def _scan(chart: Chart) -> List[ClassicPatternResult]:
    """Patterns as they were visible at the time, within the age limit, each with the bar at which it was first seen.
    Only those that the newest bar still shows can be forming."""
    cfg = chart.cfg
    first = max(MIN_BARS, chart.count - cfg.max_pattern_age_bars)
    ends = [*range(first, chart.count, cfg.breakout_lookback_bars), chart.count]  # no break slips through
    found: List[ClassicPatternResult] = []
    for end in ends:
        if end == chart.count:
            found = [_since(chart, pattern) for pattern in found]
        for pattern in _detect(chart if end == chart.count else chart.until(end)):
            for place, known in enumerate(found):
                if _is_update(known, pattern):
                    found[place] = replace(pattern, confirmed_at_index=known.confirmed_at_index)
                    break
            else:
                found.append(replace(pattern, confirmed_at_index=end - 1))
    return found


def _is_update(known: ClassicPatternResult, pattern: ClassicPatternResult) -> bool:
    """Whether a pattern is a later version of a known one. One that has broken does not form again."""
    spans = known.start_index, known.end_index, pattern.start_index, pattern.end_index
    broke_before = known.breakout_index is not None and pattern.breakout_index is None
    return known.name == pattern.name and not broke_before and interval_overlap_ratio(*spans) >= 0.8


def detect_classic_patterns(
    df: pd.DataFrame, cfg: Optional[ClassicDetectorConfig] = None, price: Optional[float] = None
) -> List[ClassicPatternResult]:
    """Chart patterns of completed bars, latest event first. A ``price`` from after the last bar can touch a target or
    end a pattern, too. Raises ``ValueError`` for settings without sense and for fewer than ``MIN_BARS`` bars."""
    cfg = cfg or ClassicDetectorConfig()
    problems = validate_classic_detector_config(cfg)
    if problems:
        raise ValueError(problems[0])
    if len(df) < MIN_BARS:
        raise ValueError(f"Chart patterns need at least {MIN_BARS} bars, got {len(df)}.")
    chart = Chart(*ohlc_arrays(df), cfg, price)
    found = _scan(chart) if cfg.scan_historical else _detect(chart)
    return sorted(found, key=lambda pattern: pattern.end_index, reverse=True)
