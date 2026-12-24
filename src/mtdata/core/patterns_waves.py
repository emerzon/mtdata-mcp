"""Rows and answers of the pattern modes.

The rows hold facts, newest or nearest first: name, direction, state, times, prices and distances. They carry
no score and no bias, because the shapes say nothing about the next move (docs/forecast/PATTERN_SEARCH.md).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from ..patterns.candlestick import detect_candlestick_patterns
from ..patterns.classic import ClassicDetectorConfig, detect_classic_patterns
from ..patterns.common import Swing, median_atr_share, ohlc_arrays
from ..patterns.elliott import ElliottWaveConfig, detect_elliott_waves
from ..patterns.fractal import FractalDetectorConfig, detect_fractal_patterns
from ..patterns.harmonic import HarmonicDetectorConfig, detect_harmonic_patterns
from ..utils.time import _format_time_minimal, bar_close_epoch
from .patterns_requests import PatternsDetectRequest
from .patterns_support import _pattern_series

_LABELS = {
    "candlestick": "candlestick patterns",
    "classic": "chart patterns",
    "harmonic": "harmonic patterns",
    "elliott": "Elliott waves",
    "fractal": "unbroken fractal levels",
}
# The price has met the target or the invalidation of these patterns, or they never broke and are gone
_FINISHED = ("target_reached", "invalidated", "expired")
# How many rows are left out unless include_completed is set
_HIDDEN = {"fractal": "broken_levels_hidden", "classic": "completed_patterns_hidden"}
# Only full detail shows these
_FULL_DETAIL_KEYS = (
    "index", "start_index", "end_index", "confirmed_at_index", "confirmation_date", "target_price_2", "zone_low",
    "zone_high", "ratios", "expected_ratios", "points", "details",
)


class _Bars:
    """Times, prices and distances of the analysed bars, rounded and formatted for rows. Distances run from
    ``price``, or from the last close if there is no newer price. ``skipped`` bars before these count in the
    indices of the rows."""

    def __init__(self, df: pd.DataFrame, price: Optional[float] = None, skipped: int = 0) -> None:
        _, high, low, close = ohlc_arrays(df)
        self.count = len(df)
        self.skipped = skipped
        self.atr = median_atr_share(high, low, close) * float(close[-1])
        self._newest_price = float(close[-1]) if price is None else price
        self._digits = df.attrs.get("price_digits")
        self._times = df["time"].to_numpy(dtype=float)
        self._timeframe = df.attrs.get("timeframe")

    def price(self, value: float) -> float:
        return round(float(value), 8 if self._digits is None else self._digits)

    def distance(self, price: float) -> Optional[float]:
        """From the newest price, in ATR."""
        return round(abs(price - self._newest_price) / self.atr, 1) if self.atr else None

    def age(self, index: int) -> int:
        return self.count - 1 - index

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
                "index": swing.index + self.skipped,
                "date": self.opened(swing.index),
                "price": self.price(swing.price),
                "confirmation_date": None if swing.confirmed_at is None else self.closed(swing.confirmed_at),
            }
            for label, swing in zip(labels, swings)
        ]


def candlestick_rows(df: pd.DataFrame, names: Sequence[str], first: int = 0) -> List[Dict[str, Any]]:
    """One row per pattern that ends at bar ``first`` or later. ``end_price`` is the close of its last bar."""
    bars = _Bars(df)
    close = df["close"].to_numpy(dtype=float)
    return [
        {
            "name": pattern.name,
            "direction": pattern.direction,
            "start_date": bars.opened(pattern.start_index),
            "end_date": bars.opened(pattern.end_index),
            "end_price": bars.price(close[pattern.end_index]),
            "age_bars": bars.age(pattern.end_index),
        }
        for pattern in detect_candlestick_patterns(df, names, first)
    ]


def chart_rows(
    df: pd.DataFrame, config: ClassicDetectorConfig, price: Optional[float] = None
) -> List[Dict[str, Any]]:
    """One row per chart pattern among the newest ``max_bars`` bars. ``distance_atr`` runs from the last close or a
    newer ``price`` to the price whose break matters: the trigger or the nearest line."""
    searched = df.iloc[-config.max_bars :]
    bars = _Bars(searched, price, len(df) - len(searched))
    rows = []
    for pattern in detect_classic_patterns(searched, config, price):
        labels, swings = zip(*pattern.points)
        row: Dict[str, Any] = {
            "name": pattern.name,
            "direction": pattern.direction,
            "status": pattern.status,
            "start_date": bars.opened(pattern.start_index),
            "end_date": bars.opened(swings[-1].index),
        }
        if pattern.breakout_index is not None:
            row["breakout_date"] = bars.closed(pattern.breakout_index)
            row["bars_since_breakout"] = bars.age(pattern.breakout_index)
        for key in ("support", "resistance", "trigger_price", "target_price", "invalidation_price"):
            value = getattr(pattern, key)
            if value is not None:
                row[key] = bars.price(value)
        if pattern.status not in _FINISHED:
            row["distance_atr"] = min(
                bars.distance(value)
                for value in (pattern.trigger_price, pattern.support, pattern.resistance)
                if value is not None
            )
        row.update(
            start_index=pattern.start_index + bars.skipped,
            end_index=pattern.end_index + bars.skipped,
            confirmed_at_index=pattern.confirmed_at_index + bars.skipped,
            confirmation_date=bars.closed(pattern.confirmed_at_index),
            points=bars.points(labels, swings),
        )
        rows.append(row)
    return rows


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
            row["bars_since_confirmation"] = bars.age(wave.confirmed_at_index)
            row["confirmed_at_index"] = wave.confirmed_at_index
        row["points"] = bars.points(wave.labels, wave.swings)
        rows.append(row)
    return rows


def harmonic_rows(
    df: pd.DataFrame, config: HarmonicDetectorConfig, price: Optional[float] = None
) -> List[Dict[str, Any]]:
    """One row per pattern. Distances run from the last close or a newer ``price``, because nobody could trade
    the completion price: it is an extreme that only later bars confirm."""
    bars = _Bars(df, price)
    rows = []
    for pattern in detect_harmonic_patterns(df, config, price):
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
            "age_bars": bars.age(last.index),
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


def fractal_rows(
    df: pd.DataFrame, config: FractalDetectorConfig, price: Optional[float] = None
) -> List[Dict[str, Any]]:
    """One row per level: a high above the price is a resistance, a low below it a support. Distances run from
    the last close or a newer ``price``."""
    bars = _Bars(df, price)
    rows = []
    for level in detect_fractal_patterns(df, config):
        row: Dict[str, Any] = {
            "name": "resistance" if level.kind == "high" else "support",
            "status": "active" if level.broken_at is None else "broken",
            "level_price": bars.price(level.price),
            "distance_atr": bars.distance(level.price),
            "date": bars.opened(level.index),
            "bars_since_confirmation": bars.age(level.confirmed_at),
            "index": level.index,
            "confirmation_date": bars.closed(level.confirmed_at),
        }
        if level.broken_at is not None:
            row["breakout_date"] = bars.closed(level.broken_at)
            row["bars_since_breakout"] = bars.age(level.broken_at)
        rows.append(row)
    return rows


def _sorted_waves(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Latest event first, also across timeframes. Patterns that met their target or invalidation follow the others."""
    newest = sorted(rows, key=lambda row: str(row.get("breakout_date") or row.get("end_date") or ""), reverse=True)
    return sorted(newest, key=lambda row: row.get("status") in _FINISHED)


def _first_waves(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """The first rows, but every timeframe gets one before another gets its second."""
    seen: Counter = Counter()
    turns = []
    for place, row in enumerate(rows):
        turns.append((seen[row.get("timeframe")], place))
        seen[row.get("timeframe")] += 1
    return [rows[place] for place in sorted(place for _, place in sorted(turns)[:limit])]


def _sorted_levels(rows: List[Dict[str, Any]], price: float) -> List[Dict[str, Any]]:
    """Unbroken levels by their distance from the price, then the broken ones, latest break first."""
    unbroken = [row for row in rows if row.get("status") != "broken"]
    broken = [row for row in rows if row.get("status") == "broken"]
    return sorted(unbroken, key=lambda row: abs(row["level_price"] - price)) + sorted(
        broken, key=lambda row: str(row.get("breakout_date") or ""), reverse=True
    )


def _nearest_levels(rows: List[Dict[str, Any]], price: float, limit: int) -> List[Dict[str, Any]]:
    """The next unbroken levels above and below the price, ``limit`` on each side, and as many recent breaks."""
    nearest: List[Dict[str, Any]] = []
    for name, sign in (("resistance", 1.0), ("support", -1.0)):
        # One high can be a level on several timeframes: the row of the largest, which comes last, stays
        side = {
            row["level_price"]: row
            for row in rows
            if row["name"] == name and row["status"] != "broken" and sign * (row["level_price"] - price) >= 0
        }
        nearest += list(side.values())[:limit]
    return nearest + [row for row in rows if row["status"] == "broken"][:limit]


def _short_row(row: Dict[str, Any]) -> Dict[str, Any]:
    short = {key: value for key, value in row.items() if key not in _FULL_DETAIL_KEYS}
    near = short.pop("volume_profile_confluence", None)
    if near is not None:
        short["volume_profile_level"] = near.get("level") if near.get("within_tolerance") else None
    return short


def wave_section(
    mode: str, rows: List[Dict[str, Any]], price: float, *, limit: Optional[int], include_completed: bool
) -> Dict[str, Any]:
    """The rows of one mode in order: all of them with every field, or the first ``limit`` in short form. Broken
    levels and chart patterns that do not form any more are only counted unless they are asked for."""
    found = len(rows)
    rows = _sorted_levels(rows, price) if mode == "fractal" else _sorted_waves(rows)
    if not include_completed and mode in _HIDDEN:
        rows = [row for row in rows if row.get("status") not in ("broken", "completed", *_FINISHED)]
    hidden = found - len(rows)
    section: Dict[str, Any] = {"n_patterns": len(rows)}
    if limit is not None:
        first = _nearest_levels(rows, price, limit) if mode == "fractal" else _first_waves(rows, limit)
        if len(first) < len(rows):
            section["patterns_shown"] = len(first)
        rows = [_short_row(row) for row in first]
    if hidden:
        section[_HIDDEN[mode]] = hidden
    section["patterns"] = rows
    return section


def price_fields(frames: Iterable[pd.DataFrame]) -> Dict[str, Any]:
    """The last close, of several timeframes that of the newest bar."""
    df = max(frames, key=lambda frame: float(frame["time"].iloc[-1]))
    digits = df.attrs.get("price_digits")
    if digits is None:
        return {"current_price": round(float(df["close"].iloc[-1]), 8)}
    return {"current_price": round(float(df["close"].iloc[-1]), digits), "price_precision": digits}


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
    price = price_fields(df for df, _ in found.values())
    facts = {}
    for timeframe, (df, _) in found.items():
        bars = _Bars(df)
        facts[timeframe] = {"searched_bars": bars.count}
        if request.mode != "candlestick":
            facts[timeframe]["atr"] = float(f"{bars.atr:.3g}")
        if swing_atr is not None:
            facts[timeframe]["swing_size"] = float(f"{swing_atr * bars.atr:.3g}")
    section = wave_section(
        request.mode,
        [{"timeframe": timeframe, **row} if scan else row for timeframe, (_, own) in found.items() for row in own],
        price["current_price"],
        limit=None if request.detail == "full" else request.top_k,
        include_completed=request.include_completed,
    )
    rows = section.pop("patterns")

    out: Dict[str, Any] = {
        "success": True,
        "symbol": request.symbol,
        "timeframe": "ALL" if scan else next(iter(found)),
        "mode": request.mode,
        **price,
        **section,
        "patterns" if request.detail in ("standard", "full") else "top_patterns": rows,
    }
    if not rows:
        searched = ", ".join(f"{own['searched_bars']} {timeframe}" for timeframe, own in facts.items())
        label = _LABELS[request.mode]
        if request.mode == "classic" and not request.include_completed:
            label = "forming " + label
        out["note"] = f"No {label} in the {searched} bars searched."
        if any(own["searched_bars"] >= request.lookback for own in facts.values()):
            out["note"] += " A longer lookback covers more history."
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
        out["timeframe_findings"] = [
            {"timeframe": timeframe, "n_patterns": len(found[timeframe][1]), **own} for timeframe, own in facts.items()
        ]
    else:
        out.update(*facts.values())
    if request.include_series:
        series = {timeframe: _pattern_series(df, request.series_time) for timeframe, (df, _) in found.items()}
        out.update({"series_by_timeframe": series} if scan else next(iter(series.values())))
    return out
