"""Candlestick patterns, as the library pandas-ta-classic finds them. They are names for shapes: none of them said
anything about the next move, so there is no score."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .common import ohlc_arrays, smoothed_arrays

# The detectors compare a candle with the ten before it or more.
_MIN_BARS = 11

# How many bars each pattern has
PATTERN_BARS: Dict[str, int] = {
    name: count
    for count, names in {
        1: "belthold closingmarubozu doji dragonflydoji gravestonedoji hammer hangingman highwave invertedhammer "
        "longleggeddoji longline marubozu rickshawman shootingstar shortline spinningtop takuri",
        2: "counterattack darkcloudcover dojistar engulfing harami haramicross homingpigeon inneck inside kicking "
        "kickingbylength matchinglow onneck piercing separatinglines thrusting",
        3: "2crows 3blackcrows 3inside 3outside 3starsinsouth 3whitesoldiers abandonedbaby advanceblock "
        "eveningdojistar eveningstar gapsidesidewhite hikkake identical3crows morningdojistar morningstar "
        "stalledpattern sticksandwich tasukigap tristar unique3river upsidegap2crows xsidegap3methods",
        4: "3linestrike concealbabyswall hikkakemod",
        5: "breakaway ladderbottom mathold risefall3methods",
    }.items()
    for name in names.split()
}
# Well-known patterns of two bars or more
CURATED = frozenset(
    "engulfing harami 3inside 3outside eveningstar morningstar darkcloudcover piercing inside hikkake".split()
)
# Single candles without a direction, the rarest first. One of them is listed if a bar shows nothing else.
_PLAIN = tuple(
    "gravestonedoji marubozu rickshawman highwave closingmarubozu longleggeddoji doji shortline longline "
    "spinningtop".split()
)
# The library marks these with a sign that says nothing about the direction
_NEUTRAL = frozenset((*_PLAIN, "inside", "dragonflydoji", "takuri"))
# A pattern is left out if the bar also shows a more exact one with the same direction
_MORE_EXACT = {"inside": ("harami", "haramicross"), "harami": ("haramicross",), "hikkake": ("hikkakemod",)}


@dataclass(frozen=True)
class CandlestickPattern:
    """One pattern. ``direction`` is what textbooks expect: bullish, bearish or neutral."""

    name: str
    direction: str
    start_index: int
    end_index: int


def select_patterns(whitelist: Optional[str], curated_only: bool) -> Tuple[List[str], List[str]]:
    """Patterns to search, and the requested names that do not exist. Case, blanks, a direction in front and the
    prefix of the library do not matter."""
    names = [name for name in PATTERN_BARS if name in CURATED or not curated_only]
    if not (whitelist or "").strip(" ,"):
        return names, []
    asked = [
        re.sub(r"[^a-z0-9]", "", re.sub(r"\b(bullish|bearish|neutral|cdl)\b", "", part.lower().replace("_", " ")))
        for part in whitelist.split(",")
        if part.strip()
    ]
    return [name for name in names if name in asked], [name for name in asked if name not in PATTERN_BARS]


def _listed(signals: Dict[str, float]) -> List[str]:
    """The patterns of one bar without those that another one describes better."""
    telling = [name for name in signals if name not in _PLAIN]
    if not telling:
        return [name for name in _PLAIN if name in signals][:1]
    return [
        name
        for name in telling
        if not any(
            other in signals and (name in _NEUTRAL or signals[other] * signals[name] > 0)
            for other in _MORE_EXACT.get(name, ())
        )
    ]


def _completed_at(signals: np.ndarray, bar: int) -> int:
    """The bar itself, unless its signal of 200 instead of 100 confirms a pattern that is up to three bars old."""
    if abs(signals[bar]) > 100:
        return next((earlier for earlier in range(bar - 1, max(bar - 4, -1), -1) if signals[earlier]), bar)
    return bar


def detect_candlestick_patterns(
    df: pd.DataFrame, names: Optional[Sequence[str]] = None, first: int = 0
) -> List[CandlestickPattern]:
    """Patterns that end at bar ``first`` or later, newest first. The bars before it only show the detectors how
    large candles usually are."""
    import pandas_ta_classic as ta  # takes a second, so only when it is needed

    if len(df) < _MIN_BARS:
        raise ValueError(f"Candlestick patterns need at least {_MIN_BARS} bars, got {len(df)}.")
    names = list(PATTERN_BARS if names is None else names)
    prices = map(pd.Series, smoothed_arrays(df) or ohlc_arrays(df))
    columns = ta.cdl_pattern(*prices, name=names)
    values = np.nan_to_num(columns.to_numpy(dtype=float))
    found = []
    for bar in range(len(df) - 1, first - 1, -1):
        for name in _listed({names[column]: values[bar, column] for column in np.flatnonzero(values[bar])}):
            signals = values[:, names.index(name)]
            direction = "neutral" if name in _NEUTRAL else "bullish" if signals[bar] > 0 else "bearish"
            start = max(0, _completed_at(signals, bar) - PATTERN_BARS[name] + 1)
            found.append(CandlestickPattern(name.upper(), direction, start, bar))
    return found
