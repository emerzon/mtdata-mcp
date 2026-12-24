"""Rows and answers of the pattern modes that name price swings: elliott and harmonic.

The rows hold facts, newest first: name, direction, state, times, prices and distances. They carry no score
and no bias, because the shapes say nothing about the next move (docs/forecast/PATTERN_SEARCH.md).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ..patterns.common import Swing, median_atr, ohlc_arrays
from ..patterns.elliott import ElliottWaveConfig, detect_elliott_waves
from ..patterns.harmonic import HarmonicDetectorConfig, detect_harmonic_patterns
from ..utils.time import _format_time_minimal, bar_close_epoch
from .patterns_requests import PatternsDetectRequest
from .patterns_support import _pattern_series

WAVE_MODES = ("elliott", "harmonic")
_LABELS = {"elliott": "Elliott waves", "harmonic": "harmonic patterns"}
# The price has met the target or the invalidation of these patterns
_FINISHED = ("target_reached", "invalidated")
# Only full detail shows these
_FULL_DETAIL_KEYS = (
    "confirmed_at_index", "target_price_2", "zone_low", "zone_high", "ratios", "expected_ratios", "points",
)


class _Bars:
    """Times and prices of the analysed bars, rounded and formatted for rows."""

    def __init__(self, df: pd.DataFrame) -> None:
        _, high, low, close = ohlc_arrays(df)
        self.count = len(df)
        self.atr = median_atr(high, low, close)
        self.last_close = float(close[-1])
        self._times = df["time"].to_numpy(dtype=float)
        self._timeframe = df.attrs.get("timeframe")
        self.digits = df.attrs.get("price_digits")

    def price(self, value: float) -> float:
        return round(float(value), 8 if self.digits is None else self.digits)

    def distance(self, price: float) -> float:
        """From the last close, in ATR."""
        return round(abs(price - self.last_close) / self.atr, 1)

    def opened(self, index: int) -> str:
        return _format_time_minimal(self._times[index])

    def closed(self, index: int) -> Optional[str]:
        """When the bar was known. Its opening time would be one bar too early."""
        if not self._timeframe:
            return None
        return _format_time_minimal(bar_close_epoch(self._times[index], self._timeframe))

    def points(self, labels: Sequence[str], swings: Sequence[Swing]) -> List[Dict[str, Any]]:
        return [
            {
                "label": label,
                "index": swing.index,
                "date": self.opened(swing.index),
                "price": self.price(swing.price),
                "confirmation_date": None if swing.confirmed_at is None else self.closed(swing.confirmed_at),
            }
            for label, swing in zip(labels, swings)
        ]


def elliott_rows(df: pd.DataFrame, config: ElliottWaveConfig) -> List[Dict[str, Any]]:
    """One row per wave count."""
    bars = _Bars(df)
    rows = []
    for wave in detect_elliott_waves(df, config):
        first, last = wave.swings[0], wave.swings[-1]
        row: Dict[str, Any] = {
            "name": wave.name,
            "direction": wave.direction,
            "status": "developing" if wave.confirmed_at_index is None else "confirmed",
            "start_date": bars.opened(first.index),
            "start_price": bars.price(first.price),
            "end_date": bars.opened(last.index),
            "end_price": bars.price(last.price),
        }
        if wave.confirmed_at_index is not None:
            row["bars_since_confirmation"] = bars.count - 1 - wave.confirmed_at_index
            row["confirmed_at_index"] = wave.confirmed_at_index
        row["points"] = bars.points(wave.labels, wave.swings)
        rows.append(row)
    return rows


def harmonic_rows(df: pd.DataFrame, config: HarmonicDetectorConfig) -> List[Dict[str, Any]]:
    """One row per pattern. Distances run from the last close, because nobody could trade the completion price:
    it is an extreme that only later bars confirm."""
    bars = _Bars(df)
    rows = []
    for pattern in detect_harmonic_patterns(df, config):
        first, last = pattern.swings[0], pattern.swings[-1]
        target, second_target = pattern.target_prices
        row: Dict[str, Any] = {
            "name": pattern.name,
            "direction": pattern.direction,
            "status": pattern.status,
            "start_date": bars.opened(first.index),
            "end_date": bars.opened(last.index),
            "completion_price": bars.price(last.price),
            "target_price": bars.price(target),
            "invalidation_price": bars.price(pattern.invalidation_price),
            "age_bars": bars.count - 1 - last.index,
        }
        if pattern.status not in _FINISHED:
            row["target_distance_atr"] = bars.distance(target)
            row["invalidation_distance_atr"] = bars.distance(pattern.invalidation_price)
        row.update(
            target_price_2=bars.price(second_target),
            zone_low=bars.price(pattern.zone[0]),
            zone_high=bars.price(pattern.zone[1]),
            ratios={key: round(value, 3) for key, value in pattern.ratios.items()},
            expected_ratios={key: list(band) for key, band in pattern.expected_ratios.items()},
            points=bars.points(pattern.labels, pattern.swings),
        )
        rows.append(row)
    return rows


def sorted_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Newest first, also across timeframes. Patterns that met their target or invalidation follow the others."""
    newest = sorted(rows, key=lambda row: str(row.get("end_date") or ""), reverse=True)
    return sorted(newest, key=lambda row: row.get("status") in _FINISHED)


def short_rows(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """The first ``limit`` rows without the points. Every timeframe gets one row before one gets a second."""
    seen: Counter = Counter()
    turn = []
    for place, row in enumerate(rows):
        turn.append((seen[row.get("timeframe")], place))
        seen[row.get("timeframe")] += 1
    return [
        {key: value for key, value in rows[place].items() if key not in _FULL_DETAIL_KEYS}
        for place in sorted(place for _, place in sorted(turn)[:limit])
    ]


def wave_response(
    request: PatternsDetectRequest,
    found: Dict[str, Tuple[pd.DataFrame, List[Dict[str, Any]]]],
    *,
    swing_atr: Optional[float] = None,
    scan: bool = False,
    failed_timeframes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Answer for the bars and rows of one timeframe, or of a scan over several. A scan lists the numbers that
    differ per timeframe in ``timeframe_findings``."""
    bars = {timeframe: _Bars(df) for timeframe, (df, _) in found.items()}
    facts = {}
    for timeframe, (_, rows) in found.items():
        own = bars[timeframe]
        facts[timeframe] = {"n_patterns": len(rows), "searched_bars": own.count, "atr": own.price(own.atr)}
        if swing_atr is not None:
            facts[timeframe]["swing_size"] = own.price(swing_atr * own.atr)
    rows = sorted_rows(
        [{"timeframe": timeframe, **row} if scan else row for timeframe, (_, own) in found.items() for row in own]
    )
    full = request.detail == "full"
    shown = rows if full else short_rows(rows, request.top_k)
    newest = max(found, key=lambda timeframe: float(found[timeframe][0]["time"].iloc[-1]))

    out: Dict[str, Any] = {
        "success": True,
        "symbol": request.symbol,
        "timeframe": "ALL" if scan else newest,
        "mode": request.mode,
        "current_price": bars[newest].price(bars[newest].last_close),
        "n_patterns": len(rows),
    }
    if len(shown) < len(rows):
        out["patterns_shown"] = len(shown)
    out["patterns" if request.detail in ("standard", "full") else "top_patterns"] = shown
    if not rows:
        searched = ", ".join(f"{own.count} {timeframe}" for timeframe, own in bars.items())
        out["note"] = f"No {_LABELS[request.mode]} in the last {searched} bars. A longer lookback searches more history."
    warnings = [
        f"{timeframe}: {warning}" if scan else str(warning)
        for timeframe, (df, _) in found.items()
        for warning in df.attrs.get("warnings") or []
    ]
    if warnings:
        out["warnings"] = warnings
    if failed_timeframes:
        out["failed_timeframes"] = failed_timeframes
    out["lookback"] = request.lookback
    if scan:
        out["timeframe_findings"] = [{"timeframe": timeframe, **own} for timeframe, own in facts.items()]
    else:
        out.update(facts[newest])
    if bars[newest].digits is not None:
        out["price_precision"] = bars[newest].digits
    if request.include_series:
        series = {timeframe: _pattern_series(df, request.series_time) for timeframe, (df, _) in found.items()}
        out.update({"series_by_timeframe": series} if scan else series[newest])
    return out
