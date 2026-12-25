"""Rows of the pattern modes, and the table that all of them share.

The rows hold facts: name, textbook direction, state, times, prices and distances. They carry no score and no bias,
because the shapes say nothing about the next move (docs/forecast/PATTERN_SEARCH.md).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Collection, Dict, List, Optional, Sequence

import pandas as pd

from ..patterns.candlestick import detect_candlestick_patterns
from ..patterns.classic import ClassicDetectorConfig, detect_classic_patterns
from ..patterns.common import Swing, median_atr_share, ohlc_arrays
from ..patterns.elliott import ElliottWaveConfig, detect_elliott_waves
from ..patterns.fractal import FractalDetectorConfig, detect_fractal_patterns
from ..patterns.harmonic import HarmonicDetectorConfig, detect_harmonic_patterns
from ..utils.time import _format_time_minimal, bar_close_epoch

# A break is news for so many bars. Older ones, and single lines further away from the price, are listed on request.
FRESH_BREAK_BARS = 5
NEAR_LINE_ATR = 2.0

Row = Dict[str, Any]
# The columns of all modes in their order. An answer has those of the modes that found something. Rows have a few
# more keys, which only sort and choose them.
COLUMNS = (
    "mode", "timeframe", "name", "direction", "status", "start_date", "end_date", "age_bars", "start_price", "end_price",
    "level_price", "trigger_price", "support", "resistance", "distance_bar_ranges", "target_price",
    "target_distance_bar_ranges", "invalidation_price", "invalidation_distance_bar_ranges", "source_engines",
    "native_scale_factors", "volume_profile_level",
)
FULL_DETAIL_COLUMNS = (
    "breakout_date", "confirmation_date", "target_price_2", "zone_low", "zone_high", "ratios", "expected_ratios", "points",
    "volume_profile_confluence", "details",
)


class _Bars:
    """Times, prices and distances of the analysed bars, rounded and formatted for rows. Distances run from
    ``price``, or from the last close if there is no newer price."""

    def __init__(self, df: pd.DataFrame, price: Optional[float] = None) -> None:
        _, high, low, close = ohlc_arrays(df)
        self.first = df.attrs.get("first", 0)  # patterns that ended or broke before this bar are not listed
        self.atr = median_atr_share(high, low, close) * float(close[-1])
        self._newest_price = float(close[-1]) if price is None else price
        self._digits = df.attrs.get("price_digits")
        self._times = df["time"].to_numpy(dtype=float)
        self._timeframe = df.attrs.get("timeframe")

    def price(self, value: Optional[float]) -> Optional[float]:
        return None if value is None else round(float(value), 8 if self._digits is None else self._digits)

    def distance(self, price: float) -> Optional[float]:
        """From the newest price, in usual bar ranges."""
        return round(abs(price - self._newest_price) / self.atr, 1) if self.atr else None

    def age(self, index: int) -> int:
        return len(self._times) - 1 - index

    def opened(self, index: int) -> str:
        return _format_time_minimal(self._times[index])

    def closed(self, index: Optional[int]) -> Optional[str]:
        """When the bar was known. Its opening time would be one bar too early."""
        if index is None or not self._timeframe:
            return None
        return _format_time_minimal(bar_close_epoch(self._times[index], self._timeframe))

    def span(self, start: int, end: int) -> Row:
        return {"start_date": self.opened(start), "end_date": self.opened(end), "age_bars": self.age(end)}

    def broke(self, up: bool, index: int) -> str:
        age = self.age(index)
        when = f"{age} bar{'' if age == 1 else 's'} ago" if age else "with the last bar"
        return f"broke {'up' if up else 'down'} {when}"

    def is_old(self, broken_at: int) -> bool:
        return self.age(broken_at) >= FRESH_BREAK_BARS

    def order(self, event: int, *, finished: bool = False, hidden: bool = False) -> Row:
        """What sorts and chooses a row: when the bar closed at which it ended or broke, whether nothing more can come
        of it, and whether it is listed on request only."""
        closed = bar_close_epoch(self._times[event], self._timeframe) if self._timeframe else self._times[event]
        return {"event_time": closed, "finished": finished, "hidden": hidden}

    def points(self, labels: Sequence[str], swings: Sequence[Swing]) -> List[Row]:
        return [
            {
                "label": label,
                "date": self.opened(swing.index),
                "price": self.price(swing.price),
                "confirmation_date": self.closed(swing.confirmed_at),
            }
            for label, swing in zip(labels, swings)
        ]


def candlestick_rows(df: pd.DataFrame, names: Sequence[str]) -> List[Row]:
    """One row per pattern. ``end_price`` is the close of its last bar."""
    bars = _Bars(df)
    close = df["close"].to_numpy(dtype=float)
    return [
        {
            "name": pattern.name,
            "direction": pattern.direction,
            **bars.span(pattern.start_index, pattern.end_index),
            "end_price": bars.price(close[pattern.end_index]),
            **bars.order(pattern.end_index),
        }
        for pattern in detect_candlestick_patterns(df, names, bars.first)
    ]


def chart_rows(df: pd.DataFrame, config: ClassicDetectorConfig, price: Optional[float] = None) -> List[Row]:
    """One row per chart pattern. ``distance_bar_ranges`` runs from the last close or a newer ``price`` to the price
    whose break matters: the trigger or the nearest line."""
    bars = _Bars(df, price)
    rows = []
    for pattern in detect_classic_patterns(df, config, price, bars.first):
        labels, swings = zip(*pattern.points)
        status, broken = pattern.status.replace("_", " "), pattern.breakout_index
        finished = pattern.status in ("target_reached", "invalidated", "expired")
        prices = [value for value in (pattern.trigger_price, pattern.support, pattern.resistance) if value is not None]
        distance = None if finished else min(map(bars.distance, prices))
        if broken is None:
            hidden = finished or pattern.name.endswith("Line") and distance > NEAR_LINE_ATR
        else:
            hidden = bars.is_old(broken)
            broke = bars.broke(pattern.direction == "bullish", broken)
            status = broke if status == "completed" else f"{broke}, {status}"
        rows.append({
            "name": pattern.name,
            "direction": pattern.direction,
            "status": status,
            **bars.span(pattern.start_index, swings[-1].index),
            "trigger_price": bars.price(pattern.trigger_price),
            "support": bars.price(pattern.support),
            "resistance": bars.price(pattern.resistance),
            "distance_bar_ranges": distance,
            "target_price": bars.price(pattern.target_price),
            "invalidation_price": bars.price(pattern.invalidation_price),
            "breakout_date": bars.closed(broken),
            "confirmation_date": bars.closed(pattern.confirmed_at_index),
            "points": bars.points(labels, swings),
            "start_index": pattern.start_index,
            "end_index": pattern.end_index,
            **bars.order(pattern.end_index, finished=finished, hidden=hidden),
        })
    return rows


def elliott_rows(df: pd.DataFrame, config: ElliottWaveConfig) -> List[Row]:
    """One row per wave count."""
    bars = _Bars(df)
    rows = []
    for wave in detect_elliott_waves(df, config):
        first, last = wave.swings[0], wave.swings[-1]
        if last.index < bars.first:
            continue
        rows.append({
            "name": wave.name,
            "direction": wave.direction,
            "status": "developing" if wave.confirmed_at_index is None else "confirmed",
            **bars.span(first.index, last.index),
            "start_price": bars.price(first.price),
            "end_price": bars.price(last.price),
            "confirmation_date": bars.closed(wave.confirmed_at_index),
            "points": bars.points(wave.labels, wave.swings),
            **bars.order(last.index),
        })
    return rows


def harmonic_rows(df: pd.DataFrame, config: HarmonicDetectorConfig, price: Optional[float] = None) -> List[Row]:
    """One row per pattern. Distances run from the last close or a newer ``price``, because nobody could trade
    ``end_price``: it is an extreme that only later bars confirm."""
    bars = _Bars(df, price)
    rows = []
    for pattern in detect_harmonic_patterns(df, config, price):
        first, last = pattern.swings[0], pattern.swings[-1]
        if last.index < bars.first:
            continue
        target, second_target = pattern.target_prices
        finished = pattern.status in ("target_reached", "invalidated")
        rows.append({
            "name": pattern.name,
            "direction": pattern.direction,
            "status": pattern.status.replace("_", " "),
            **bars.span(first.index, last.index),
            "end_price": bars.price(last.price),
            "target_price": bars.price(target),
            "target_distance_bar_ranges": None if finished else bars.distance(target),
            "invalidation_price": bars.price(pattern.invalidation_price),
            "invalidation_distance_bar_ranges": None if finished else bars.distance(pattern.invalidation_price),
            "confirmation_date": bars.closed(last.confirmed_at),
            "target_price_2": bars.price(second_target),
            "zone_low": bars.price(pattern.zone[0]),
            "zone_high": bars.price(pattern.zone[1]),
            "ratios": {key: round(value, 3) for key, value in pattern.ratios.items()},
            "expected_ratios": {key: list(band) for key, band in pattern.expected_ratios.items()},
            "points": bars.points(pattern.labels, pattern.swings),
            **bars.order(last.index, finished=finished),
        })
    return rows


def fractal_rows(df: pd.DataFrame, config: FractalDetectorConfig, price: Optional[float] = None) -> List[Row]:
    """One row per level: a high above the price is a resistance, a low below it a support. Distances run from
    the last close or a newer ``price``."""
    bars = _Bars(df, price)
    rows = []
    for level in detect_fractal_patterns(df, config):
        broken, is_high = level.broken_at, level.kind == "high"
        event = level.index if broken is None else broken
        if event < bars.first:
            continue
        rows.append({
            "name": "resistance" if is_high else "support",
            "status": "active" if broken is None else bars.broke(is_high, broken),
            "end_date": bars.opened(level.index),
            "age_bars": bars.age(level.index),
            "level_price": bars.price(level.price),
            "distance_bar_ranges": bars.distance(level.price),
            "breakout_date": bars.closed(broken),
            "confirmation_date": bars.closed(level.confirmed_at),
            **bars.order(event, hidden=broken is not None and bars.is_old(broken)),
        })
    return rows


def in_order(rows: List[Row]) -> List[Row]:
    """Latest event first, also across timeframes. Patterns of which nothing more can come follow the others. With
    several engines, those that most of them found come first."""
    return sorted(rows, key=lambda row: (-len(row.get("source_engines", ())), row["finished"], -row["event_time"]))


def first_rows(rows: List[Row], limit: int) -> List[Row]:
    """The first rows, but every timeframe gets one before another gets its second."""
    seen: Counter = Counter()
    turns = []
    for place, row in enumerate(rows):
        turns.append((seen[row["timeframe"]], place))
        seen[row["timeframe"]] += 1
    return [rows[place] for place in sorted(place for _, place in sorted(turns)[:limit])]


def levels_in_order(rows: List[Row], price: float) -> List[Row]:
    """Unbroken levels by their distance from the price, then the broken ones, latest break first."""
    unbroken = [row for row in rows if row["status"] == "active"]
    broken = [row for row in rows if row["status"] != "active"]
    return sorted(unbroken, key=lambda row: abs(row["level_price"] - price)) + in_order(broken)


def nearest_levels(rows: List[Row], price: float, limit: int) -> List[Row]:
    """The next unbroken levels above and below the price, ``limit`` on each side, and as many recent breaks."""
    nearest: List[Row] = []
    for name, sign in (("resistance", 1.0), ("support", -1.0)):
        # One high can be a level on several timeframes: the row of the largest, which comes last, stays
        side = {
            row["level_price"]: row
            for row in rows
            if row["name"] == name and row["status"] == "active" and sign * (row["level_price"] - price) >= 0
        }
        nearest += list(side.values())[:limit]
    return nearest + [row for row in rows if row["status"] != "active"][:limit]


def table(rows: List[Row], *, full: bool, without: Collection[str] = ()) -> List[Row]:
    """The rows with the same columns in the same order, those of the modes that found something."""
    columns = [
        key for key in (*COLUMNS, *(FULL_DETAIL_COLUMNS if full else ()))
        if key not in without and any(key in row for row in rows)
    ]
    return [{key: row.get(key) for key in columns} for row in rows]


def window(df: pd.DataFrame) -> Row:
    """The bars whose patterns are listed, and the usual range of a bar, in which all distances count.

    It is not called ATR, because the ATR(14) of the level tools and of the indicator is that of the last bars.
    """
    bars = _Bars(df)
    return {
        "first_bar": bars.opened(bars.first),
        "last_bar": bars.opened(len(df) - 1),
        "searched_bars": len(df) - bars.first,
        "usual_bar_range": float(f"{bars.atr:.3g}"),
    }
