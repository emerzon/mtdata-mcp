"""Elliott waves: five-wave impulses and three-wave corrections among the swings of a price history."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import pandas as pd

from .common import (
    DEFAULT_SWING_ATR,
    Swing,
    bar_count_problems,
    find_swings,
    median_atr_share,
    ohlc_arrays,
    smoothed_arrays,
    swing_runs,
)

_POINT_LABELS = {"Impulse": "012345", "Correction": "SABC"}


@dataclass
class ElliottWaveConfig:
    """Settings of the wave search. It counts waves of one size and does not look for waves inside waves."""

    swing_atr: float = DEFAULT_SWING_ATR  # smallest wave, in median ATR(14) of the bars
    pattern_types: List[str] = field(default_factory=lambda: ["impulse", "correction"])
    max_pattern_span_bars: int = 250


def validate_elliott_wave_config(cfg: ElliottWaveConfig) -> List[str]:
    """What is wrong with the settings, in words; empty if nothing is."""
    problems = bar_count_problems(cfg, "max_pattern_span_bars")
    if not (math.isfinite(cfg.swing_atr) and cfg.swing_atr > 0):
        problems.append(f"swing_atr must be a number above 0, got {cfg.swing_atr}")
    unknown = [str(kind) for kind in cfg.pattern_types if str(kind).lower() not in ("impulse", "correction")]
    if unknown or not cfg.pattern_types:
        problems.append(f"pattern_types must be impulse, correction or both, got {', '.join(unknown) or 'none'}")
    return problems


@dataclass(frozen=True)
class ElliottWaveResult:
    """One wave count with its turning points: 0 to 5 of an impulse, or start, A, B and C of a correction."""

    name: str  # "Impulse" or "Correction"
    swings: Tuple[Swing, ...]

    @property
    def direction(self) -> str:
        """Where waves 1, 3 and 5, or A and C, run."""
        return "up" if self.swings[0].kind == "low" else "down"

    @property
    def labels(self) -> str:
        return _POINT_LABELS[self.name]

    @property
    def confirmed_at_index(self) -> Optional[int]:
        """Bar that confirmed the last point; None while the last wave is still running."""
        return self.swings[-1].confirmed_at


def _prices_as_if_rising(run: Sequence[Swing]) -> List[float]:
    sign = 1.0 if run[0].kind == "low" else -1.0
    return [sign * swing.price for swing in run]


def _is_impulse(run: Sequence[Swing]) -> bool:
    start, one, two, three, four, five = _prices_as_if_rising(run)
    return (
        two > start  # wave 2 does not take back all of wave 1
        and three - two >= min(one - start, five - four)  # wave 3 is not the shortest
        and four > one  # wave 4 stays out of the range of wave 1
        and five > three  # wave 5 makes a new extreme
    )


def _is_correction(run: Sequence[Swing]) -> bool:
    start, a, b, c = _prices_as_if_rising(run)
    return b > start and c > a  # B does not take back all of A, and C ends beyond A


def detect_elliott_waves(df: pd.DataFrame, config: Optional[ElliottWaveConfig] = None) -> List[ElliottWaveResult]:
    """Wave counts among the swings of the bars, newest first. The three waves of a correction inside an impulse
    belong to the impulse and are not listed again."""
    cfg = config or ElliottWaveConfig()
    problems = validate_elliott_wave_config(cfg)
    if problems:
        raise ValueError(problems[0])
    prices = ohlc_arrays(df)
    swings = find_swings(*prices, cfg.swing_atr * median_atr_share(*prices[1:]), smoothed_arrays(df))

    impulses = [run for run in swing_runs(swings, 6) if _is_impulse(run)]
    parts = {run[first : first + 4] for run in impulses for first in range(3)}
    corrections = [run for run in swing_runs(swings, 4) if run not in parts and _is_correction(run)]
    wanted = {str(kind).lower() for kind in cfg.pattern_types}
    waves = [ElliottWaveResult("Impulse", run) for run in impulses if "impulse" in wanted]
    waves += [ElliottWaveResult("Correction", run) for run in corrections if "correction" in wanted]
    waves = [wave for wave in waves if wave.swings[-1].index - wave.swings[0].index < cfg.max_pattern_span_bars]
    return sorted(waves, key=lambda wave: wave.swings[-1].index, reverse=True)
