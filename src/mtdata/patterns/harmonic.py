"""Harmonic patterns: four or five swings in a row whose lengths have certain Fibonacci ratios."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .common import (
    DEFAULT_SWING_ATR,
    Swing,
    find_swings,
    median_atr_share,
    ohlc_arrays,
    swing_runs,
)


@dataclass(frozen=True)
class _Shape:
    name: str
    labels: str
    ratios: Dict[str, Tuple[float, float]]  # "AB/XA": length of AB divided by the length of XA


_SHAPES: Dict[str, _Shape] = {
    "gartley": _Shape(
        "Gartley", "XABCD",
        {"AB/XA": (0.618, 0.618), "BC/AB": (0.382, 0.886), "CD/BC": (1.13, 1.618), "AD/XA": (0.786, 0.786)},
    ),
    "bat": _Shape(
        "Bat", "XABCD",
        {"AB/XA": (0.382, 0.5), "BC/AB": (0.382, 0.886), "CD/BC": (1.618, 2.618), "AD/XA": (0.886, 0.886)},
    ),
    "alternate_bat": _Shape(
        "Alternate Bat", "XABCD",
        {"AB/XA": (0.382, 0.382), "BC/AB": (0.382, 0.886), "CD/BC": (2.0, 3.618), "AD/XA": (1.13, 1.13)},
    ),
    "butterfly": _Shape(
        "Butterfly", "XABCD",
        {"AB/XA": (0.786, 0.786), "BC/AB": (0.382, 0.886), "CD/BC": (1.618, 2.24), "AD/XA": (1.27, 1.618)},
    ),
    "crab": _Shape(
        "Crab", "XABCD",
        {"AB/XA": (0.382, 0.618), "BC/AB": (0.382, 0.886), "CD/BC": (2.24, 3.618), "AD/XA": (1.618, 1.618)},
    ),
    "deep_crab": _Shape(
        "Deep Crab", "XABCD",
        {"AB/XA": (0.886, 0.886), "BC/AB": (0.382, 0.886), "CD/BC": (2.0, 3.618), "AD/XA": (1.618, 1.618)},
    ),
    "cypher": _Shape(
        "Cypher", "XABCD",
        {"AB/XA": (0.382, 0.618), "XC/XA": (1.272, 1.414), "CD/XC": (0.786, 0.786)},
    ),
    "five_o": _Shape(
        "5-0", "XABCD",
        {"AB/XA": (1.13, 1.618), "BC/AB": (1.618, 2.24), "CD/BC": (0.5, 0.5), "CD/AB": (0.9, 1.1)},
    ),
    "shark": _Shape(
        "Shark", "OXABC",
        {"XA/OX": (0.382, 0.886), "AB/XA": (1.13, 1.618), "BC/AB": (1.618, 2.24), "XC/OX": (0.886, 1.13)},
    ),
    "abcd": _Shape(
        "ABCD", "ABCD",
        {"BC/AB": (0.382, 0.886), "CD/BC": (1.13, 2.618), "CD/AB": (0.9, 1.2)},
    ),
}


@dataclass
class HarmonicDetectorConfig:
    swing_atr: float = DEFAULT_SWING_ATR  # smallest leg, in median ATR(14) of the bars
    pattern_types: List[str] = field(default_factory=lambda: list(_SHAPES))
    ratio_tolerance: float = 0.06  # how far a ratio may miss its band, as a share of the band's upper end
    stop_buffer_atr: float = 0.5  # room beyond the pattern before it is void; a convention, no value tested better


@dataclass(frozen=True)
class HarmonicPatternResult:
    """One pattern. ``status`` is unconfirmed while the last point can still move, then completed until the price
    touches the first target (target_reached) or the invalidation price (invalidated)."""

    name: str
    direction: str  # "bullish" or "bearish": the turn that textbooks expect at the last point
    status: str
    labels: str
    swings: Tuple[Swing, ...]
    ratios: Dict[str, float]
    expected_ratios: Dict[str, Tuple[float, float]]
    zone: Tuple[float, float]  # prices of the last point at which every ratio fits
    target_prices: Tuple[float, float]
    invalidation_price: float


def _shape_key(value: Any) -> Optional[str]:
    """Key of a shape from its key or name in any spelling, such as ``Deep-Crab`` or ``5-0``."""
    wanted = re.sub(r"[^a-z0-9]", "", str(value).lower())
    for key, shape in _SHAPES.items():
        if wanted in (key.replace("_", ""), re.sub(r"[^a-z0-9]", "", shape.name.lower())):
            return key
    return None


def validate_harmonic_detector_config(cfg: HarmonicDetectorConfig) -> List[str]:
    """What is wrong with the settings, in words; empty if nothing is."""
    problems = []
    if not (math.isfinite(cfg.swing_atr) and cfg.swing_atr > 0):
        problems.append(f"swing_atr must be a number above 0, got {cfg.swing_atr}")
    if not 0 <= cfg.ratio_tolerance < 1:
        problems.append(f"ratio_tolerance must be at least 0 and below 1, got {cfg.ratio_tolerance}")
    if not (math.isfinite(cfg.stop_buffer_atr) and cfg.stop_buffer_atr >= 0):
        problems.append(f"stop_buffer_atr must not be negative, got {cfg.stop_buffer_atr}")
    unknown = [str(value) for value in cfg.pattern_types if _shape_key(value) is None]
    if unknown or not cfg.pattern_types:
        problems.append(f"pattern_types must name some of {', '.join(_SHAPES)}, got {', '.join(unknown) or 'none'}")
    return problems


def _ratios(shape: _Shape, prices: Dict[str, float]) -> Dict[str, float]:
    def length(leg: str) -> float:
        return abs(prices[leg[1]] - prices[leg[0]])

    # X and C are no neighbours, so they can have the same price
    return {key: length(key[:2]) / (length(key[3:]) or math.nan) for key in shape.ratios}


def _misfit(ratios: Dict[str, float], shape: _Shape, tolerance: float) -> Optional[float]:
    """Mean distance of the ratios from their bands as a share of the tolerance; None if one is too far off."""
    total = 0.0
    for key, (low, high) in shape.ratios.items():
        distance = max(low - ratios[key], ratios[key] - high, 0.0)
        if not distance <= tolerance * high:
            return None
        total += distance / (tolerance * high) if distance else 0.0
    return total / len(shape.ratios)


def _completion_zone(shape: _Shape, prices: Dict[str, float], sign: float, tolerance: float) -> Tuple[float, float]:
    """Where the ranges overlap in which the ratios of the last leg put the last point."""
    last = shape.labels[-1]
    ranges = []
    for key, (low, high) in shape.ratios.items():
        if last in key[:2]:
            anchor = prices[key[:2].replace(last, "")]
            unit = abs(prices[key[4]] - prices[key[3]])
            room = tolerance * high
            ranges.append(sorted(anchor - sign * ratio * unit for ratio in (low - room, high + room)))
    return max(low for low, _ in ranges), min(high for _, high in ranges)


def _status(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, last: Swing, sign: float, target: float, invalidation: float
) -> str:
    """The first bar that touches the target or the invalidation price after the last point decides. A bar that
    touches both counts as invalidated. Of the bar of the last point only the close is known to come later."""
    best, worst = (high, low) if sign > 0 else (low, high)
    best = np.r_[close[last.index], best[last.index + 1 :]]
    worst = np.r_[close[last.index], worst[last.index + 1 :]]
    void = sign * (worst - invalidation) <= 0
    touched = np.flatnonzero(void | (sign * (best - target) >= 0))
    if touched.size:
        return "invalidated" if void[touched[0]] else "target_reached"
    return "unconfirmed" if last.confirmed_at is None else "completed"


def _match(run: Sequence[Swing], shapes: Sequence[_Shape], tolerance: float) -> Optional[_Shape]:
    """The shape that fits the swings best."""
    prices = [swing.price for swing in run]
    fits = [
        (misfit, place)
        for place, shape in enumerate(shapes)
        if (misfit := _misfit(_ratios(shape, dict(zip(shape.labels, prices))), shape, tolerance)) is not None
    ]
    return shapes[min(fits)[1]] if fits else None


def detect_harmonic_patterns(
    df: pd.DataFrame, cfg: Optional[HarmonicDetectorConfig] = None, price: Optional[float] = None
) -> List[HarmonicPatternResult]:
    """Harmonic patterns among the swings of the bars, newest first. A ``price`` from after the last bar can
    touch a target or an invalidation price, too."""
    cfg = cfg or HarmonicDetectorConfig()
    problems = validate_harmonic_detector_config(cfg)
    if problems:
        raise ValueError(problems[0])
    open_, high, low, close = ohlc_arrays(df)
    atr_share = median_atr_share(high, low, close)
    swings = find_swings(open_, high, low, close, cfg.swing_atr * atr_share)
    wanted = {_shape_key(value) for value in cfg.pattern_types}
    if price is not None:
        high, low = np.r_[high, price], np.r_[low, price]

    found = []
    for count in (5, 4):
        shapes = [shape for key, shape in _SHAPES.items() if key in wanted and len(shape.labels) == count]
        for run in swing_runs(swings, count):
            shape = _match(run, shapes, cfg.ratio_tolerance)
            if shape is None:
                continue
            last = run[-1]
            sign = 1.0 if last.kind == "low" else -1.0
            prices = dict(zip(shape.labels, (swing.price for swing in run)))
            last_leg = abs(run[-2].price - last.price)
            targets = (last.price + sign * 0.382 * last_leg, last.price + sign * 0.618 * last_leg)
            furthest = min(sign * last.price, sign * run[0].price) * sign
            invalidation = furthest - sign * cfg.stop_buffer_atr * atr_share * last.price
            found.append(
                HarmonicPatternResult(
                    name=shape.name,
                    direction="bullish" if sign > 0 else "bearish",
                    status=_status(high, low, close, last, sign, targets[0], invalidation),
                    labels=shape.labels,
                    swings=run,
                    ratios=_ratios(shape, prices),
                    expected_ratios=shape.ratios,
                    zone=_completion_zone(shape, prices, sign, cfg.ratio_tolerance),
                    target_prices=targets,
                    invalidation_price=invalidation,
                )
            )
    return sorted(found, key=lambda pattern: pattern.swings[-1].index, reverse=True)
