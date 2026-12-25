"""Chart patterns: trend lines, channels, triangles, wedges, tops, head-and-shoulders, cups, flags and the like."""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Set, Tuple

import pandas as pd

from .classic_impl.config import (
    MAX_SCANNED_BARS,
    MIN_BARS,
    ClassicDetectorConfig,
    ClassicPatternResult,
    validate_classic_detector_config,
)
from .classic_impl.continuation import detect_bowls, detect_flags
from .classic_impl.reversal import detect_head_shoulders, detect_tops_bottoms
from .classic_impl.shapes import detect_shapes, detect_trend_lines
from .classic_impl.utils import Chart
from .common import ohlc_arrays, smoothed_arrays

__all__ = [
    "ClassicDetectorConfig", "ClassicPatternResult", "detect_classic_patterns", "validate_classic_detector_config",
]

# The most telling shape first: a flag says more about its swings than the channel that they also make
_DETECTORS = (detect_flags, detect_bowls, detect_head_shoulders, detect_shapes, detect_tops_bottoms, detect_trend_lines)


def _turns(pattern: ClassicPatternResult, *, without: str = "") -> Set[Tuple[int, str]]:
    """Its turning points as ``(bar, high or low)``, those of one name left out."""
    return {(swing.index, swing.kind) for name, swing in pattern.points if name != without}


def _detect(chart: Chart) -> List[ClassicPatternResult]:
    """Patterns at the newest bar. A pattern whose swings all belong to an earlier one is left out: the tops of a
    rectangle are no triple top."""
    if chart.unit <= 0:
        return []
    kept: List[ClassicPatternResult] = []
    for pattern in (pattern for detect in _DETECTORS for pattern in detect(chart)):
        if not any(_turns(pattern, without="neckline") <= _turns(other) for other in kept):
            kept.append(pattern)
    return kept


def _is_same(first: ClassicPatternResult, latest: ClassicPatternResult, pattern: ClassicPatternResult) -> bool:
    """Whether a pattern is one more version of a known one: it has most turning points of the first version."""
    turns, known = _turns(pattern), _turns(first)
    if first.name != pattern.name:
        return False
    if latest.breakout_index is not None and pattern.breakout_index is None:
        return turns <= _turns(latest)  # a line that is drawn through a new point after its break is a new one
    return 2 * len(turns & known) > min(len(turns), len(known))


def _scan(chart: Chart, first: int) -> List[ClassicPatternResult]:
    """Patterns as they were visible at each bar from ``first`` on, with the bars that first showed them and their
    break, and what became of them. Only those that the newest bar still shows can be forming."""
    start = max(first + 1, MIN_BARS)  # nobody could see a pattern in fewer bars
    if (searched := chart.count - start + 1) > MAX_SCANNED_BARS:
        raise ValueError(
            f"scan_historical looks at every bar anew, so it can search {MAX_SCANNED_BARS:,} bars at once, not "
            f"{searched:,}. Use a shorter lookback or period."
        )
    found: List[List[ClassicPatternResult]] = []  # first and latest version of every pattern
    shown: List[ClassicPatternResult] = []
    for end in range(start, chart.count + 1):
        shown = _detect(chart.until(end))
        for pattern in shown:
            versions = next((versions for versions in reversed(found) if _is_same(*versions, pattern)), None)
            if versions is None:
                known_at = pattern.confirmed_at_index if end == start else end - 1
                found.append([replace(pattern, confirmed_at_index=known_at), pattern])
            elif versions[1].breakout_index is None:
                # Another average bar can date a break back. What counts is the bar that showed it.
                versions[1] = pattern if pattern.breakout_index is None else replace(pattern, breakout_index=end - 1)
    return [
        replace(
            latest,
            confirmed_at_index=first.confirmed_at_index,
            status="expired" if latest.breakout_index is None and latest not in shown else latest.status,
        )
        for first, latest in found
        if latest in shown or latest.end_index >= start - 1  # what ended before the first scanned bar is unknown
    ]


def detect_classic_patterns(
    df: pd.DataFrame, cfg: Optional[ClassicDetectorConfig] = None, price: Optional[float] = None, first: int = 0
) -> List[ClassicPatternResult]:
    """Chart patterns of completed bars that broke or had their last turning point at bar ``first`` or later, latest
    first. A ``price`` from after the last bar can touch a target or end a pattern, too. Raises ``ValueError`` for
    settings without sense and for fewer than ``MIN_BARS`` bars."""
    cfg = cfg or ClassicDetectorConfig()
    problems = validate_classic_detector_config(cfg)
    if problems:
        raise ValueError(problems[0])
    if len(df) < MIN_BARS:
        raise ValueError(
            f"Chart patterns need at least {MIN_BARS} bars, got {len(df)}. A shorter timeframe has more."
        )
    chart = Chart(ohlc_arrays(df), cfg, price, smoothed=smoothed_arrays(df))
    found = _scan(chart, first) if cfg.scan_historical else _detect(chart)
    recent = [pattern for pattern in found if pattern.end_index >= first]
    return sorted(recent, key=lambda pattern: pattern.end_index, reverse=True)
