"""Fractal levels: highs and lows that stand out from the bars next to them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .common import ohlc_arrays, smoothed_arrays


@dataclass
class FractalDetectorConfig:
    left_bars: int = 2
    right_bars: int = 2
    breakout_basis: str = "close"  # a level breaks at a close beyond it, with "high_low" at any price beyond it


@dataclass(frozen=True)
class FractalPatternResult:
    """One level. ``confirmed_at`` is the last bar that had to stay below the high or above the low."""

    index: int
    kind: Literal["high", "low"]
    price: float
    confirmed_at: int
    broken_at: Optional[int]


def validate_fractal_detector_config(cfg: FractalDetectorConfig) -> List[str]:
    """What is wrong with the settings, in words; empty if nothing is."""
    problems = [
        f"{name} must be >= 1, got {getattr(cfg, name)}" for name in ("left_bars", "right_bars") if getattr(cfg, name) < 1
    ]
    if cfg.breakout_basis not in ("close", "high_low"):
        problems.append(f"breakout_basis must be 'close' or 'high_low', got {cfg.breakout_basis!r}")
    return problems


def _tops(values: np.ndarray, left: int, right: int) -> np.ndarray:
    """Bars that reach the values on their left and exceed those on their right, as in MetaTrader's Fractals
    indicator. Of equal tops next to each other the last one counts."""
    if values.size <= left + right:
        return np.array([], dtype=int)
    windows = sliding_window_view(values, left + right + 1)
    centre = windows[:, left]
    reaches = centre >= windows[:, :left].max(axis=1)
    exceeds = centre > windows[:, left + 1 :].max(axis=1)
    return np.flatnonzero(reaches & exceeds) + left


def detect_fractal_patterns(
    df: pd.DataFrame, cfg: Optional[FractalDetectorConfig] = None
) -> List[FractalPatternResult]:
    """All fractal highs and lows of the bars, newest first."""
    cfg = cfg or FractalDetectorConfig()
    problems = validate_fractal_detector_config(cfg)
    if problems:
        raise ValueError(problems[0])
    prices = ohlc_arrays(df)
    smoothed = smoothed_arrays(df)
    close = prices[3]
    levels = []
    for kind, sign, column in (("high", 1.0, 1), ("low", -1.0, 2)):
        extreme = prices[column]
        judged = sign * (close if cfg.breakout_basis == "close" else extreme)
        for index in _tops(sign * (smoothed or prices)[column], cfg.left_bars, cfg.right_bars):
            confirmed_at = int(index) + cfg.right_bars
            if smoothed is not None:  # the real extreme is next to the smoothed one
                index -= cfg.left_bars
                index += int(np.argmax(sign * extreme[index : confirmed_at + 1]))
            beyond = judged[confirmed_at + 1 :] > sign * extreme[index]
            broken_at = confirmed_at + 1 + int(np.argmax(beyond)) if beyond.any() else None
            levels.append(FractalPatternResult(int(index), kind, float(extreme[index]), confirmed_at, broken_at))
    return sorted(levels, key=lambda level: level.index, reverse=True)
