"""Past turning points of a price, grouped into levels and described by facts.

Levels are a map, not a forecast. In 94,455 first touches on 14 markets from M5 to D1, price
moved one ATR back before one ATR beyond at 47.5% of the levels, and at 47.5% of other prices
at the same distance (95% interval of the difference: -0.3 to +0.4 points). Neither the number
of touches nor the status told which level would hold. So there is no score: levels are listed
by their distance from the price.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import find_peaks

from ..shared.constants import TIMEFRAME_SECONDS
from .time import _format_time_minimal, bar_close_epoch

AUTO_TIMEFRAMES = ("M15", "H1", "H4", "D1")
# Distances of merged levels need one unit that everybody can convert into a price.
_AUTO_ATR_TIMEFRAME = "H1"
_ATR_BARS = 14
# A high or low counts once price has moved this far away from it.
_TURN_ATR = 1.3
# With this and 500 bars, a side of the price has no level in 3 to 7% of the answers on every
# timeframe from M1 to D1 (14 markets). With a fixed 0.15% and 200 bars it was 30 to 72%.
_TOLERANCE_ATR = 0.5
# Closes this far beyond a level have crossed it.
_CROSSING_ATR = 0.15
# Turning points closer than this are one touch.
_TOUCH_GAP_BARS = 6
_RETRACEMENTS = (0.236, 0.382, 0.5, 0.618, 0.786)
_EXTENSIONS = (1.272, 1.618)
_HIGH, _LOW = 1, -1


@dataclass(frozen=True)
class _Turn:
    """A high or low from which price moved away."""

    bar: int
    opened: float
    closed: float
    price: float
    kind: int


@dataclass(frozen=True)
class _Level:
    """Turning points at about the same price, by timeframe, and how price went through them."""

    turns: Dict[str, List[_Turn]]
    crossings: int
    crossed_at: Optional[float]
    side: int
    status: str

    @property
    def prices(self) -> List[float]:
        return [turn.price for turns in self.turns.values() for turn in turns]

    @property
    def touches(self) -> int:
        count = 0
        for turns in self.turns.values():
            at = sorted(turn.bar for turn in turns)
            count += bool(at) + sum(later - earlier >= _TOUCH_GAP_BARS for earlier, later in zip(at, at[1:]))
        return count


@dataclass(frozen=True)
class _Scan:
    """What one timeframe shows."""

    timeframe: str
    bars: pd.DataFrame
    atr: Optional[float]
    tolerance: Dict[str, Any]
    turns: List[_Turn]
    levels: List[_Level]


def group_prices(prices: Sequence[float], tolerance: float) -> List[np.ndarray]:
    """Group prices so that no group is wider than the tolerance.

    Returns the positions of the prices, from the lowest group to the highest.
    """
    values = np.asarray(prices, dtype=float)
    if len(values) < 2:
        return [np.arange(len(values))] if len(values) else []
    # The difference of two decimal prices can be off in the last binary digits.
    limit = tolerance + 4 * np.spacing(np.abs(values).max())
    labels = fcluster(linkage(values[:, None], "complete", metric="cityblock"), limit, criterion="distance")
    return sorted((np.flatnonzero(labels == label) for label in np.unique(labels)), key=lambda group: values[group[0]])


def distance_pct(value: float, price: float) -> float:
    return (value / price - 1) * 100


def _bar_ranges(bars: pd.DataFrame) -> Tuple[np.ndarray, Optional[float]]:
    """The usual size of a bar at every bar, and ATR(14) at the last one if there are enough bars."""
    import pandas_ta_classic as ta  # takes a second, so only when it is needed

    enough = len(bars) >= _ATR_BARS
    atr = ta.atr(bars["high"], bars["low"], bars["close"], length=_ATR_BARS, talib=False) if enough else None
    if atr is None or atr.isna().all():
        return np.full(len(bars), (bars["high"] - bars["low"]).median()), None
    return atr.bfill().to_numpy(), float(atr.iloc[-1])


def percent_tolerance(percent: float, price: float) -> Dict[str, Any]:
    return {"price": price * percent / 100, "basis": f"{percent:g}% of the price" if percent else "equal prices only"}


def _atr_tolerance(bar_range: float, atr: Optional[float], timeframe: str) -> Dict[str, Any]:
    unit = f"ATR({_ATR_BARS}) of {timeframe}" if atr is not None else f"the median {timeframe} bar range"
    return {"price": _TOLERANCE_ATR * bar_range, "basis": f"{_TOLERANCE_ATR:g} x {unit}"}


def _find_turns(bars: pd.DataFrame, timeframe: str, bar_range: np.ndarray) -> List[_Turn]:
    """Highs and lows from which price has moved away, oldest first. They alternate.

    The path visits the low and the high of each bar, in the order that the direction of the bar
    suggests. The last extreme counts only after a move away from it, so later bars cannot shift it.
    """
    opened, high, low = (bars[name].to_numpy(dtype=float) for name in ("time", "high", "low"))
    rising = (bars["close"] >= bars["open"]).to_numpy()
    path = np.ravel(np.column_stack((np.where(rising, low, high), np.where(rising, high, low))))
    # Without the usual range up to each bar, every small move in a quiet hour would count.
    usual = pd.Series(bar_range).expanding().median().to_numpy()
    move = np.repeat(_TURN_ATR * np.maximum(bar_range, usual), 2)
    found = [(int(at), _HIGH) for at in find_peaks(path, prominence=move)[0]]
    found += [(int(at), _LOW) for at in find_peaks(-path, prominence=move)[0]]
    turns: List[Tuple[int, int]] = []
    for at, kind in sorted(found):
        if turns and turns[-1][1] == kind:
            last = turns[-1][0]
            if path[at] == path[last]:
                continue
            # Volatility changed in between, so the turn that parts them was too small for its own time.
            turns.append((last + int(np.argmin(kind * path[last:at])), -kind))
        turns.append((at, kind))
    return [
        _Turn(at // 2, opened[at // 2], bar_close_epoch(opened[at // 2], timeframe), float(path[at]), kind)
        for at, kind in turns
    ]


def _trace_level(turns: List[_Turn], bars: pd.DataFrame, timeframe: str, bar_range: float) -> _Level:
    """Count how often closes went through the level since its first touch, in either direction."""
    prices = [turn.price for turn in turns]
    margin = _CROSSING_ATR * bar_range
    closes = bars["close"].to_numpy(dtype=float)
    side = np.where(closes > max(prices) + margin, 1, np.where(closes < min(prices) - margin, -1, 0))
    side[: min(turn.bar for turn in turns)] = 0
    beyond = np.flatnonzero(side)
    crossed = beyond[1:][np.diff(side[beyond]) != 0]
    status = "intact"
    if len(crossed):
        before = {turn.kind for turn in turns if turn.bar < crossed[0]}
        after = {turn.kind for turn in turns if turn.bar >= crossed[0]}
        status = "role_reversal" if after - before else "broken"
    return _Level(
        turns={timeframe: turns},
        crossings=len(crossed),
        crossed_at=float(bars["time"].iloc[crossed[-1]]) if len(crossed) else None,
        side=int(side[beyond[-1]]) if len(beyond) else 0,
        status=status,
    )


def _scan(timeframe: str, bars: pd.DataFrame, tolerance_pct: Optional[float]) -> _Scan:
    bars = bars.reset_index(drop=True)
    bar_ranges, atr = _bar_ranges(bars)
    bar_range = float(bar_ranges[-1])
    if tolerance_pct is None:
        tolerance = _atr_tolerance(bar_range, atr, timeframe)
    else:
        tolerance = percent_tolerance(tolerance_pct, float(bars["close"].iloc[-1]))
    turns = _find_turns(bars, timeframe, bar_ranges)
    levels = [
        _trace_level([turns[at] for at in group], bars, timeframe, bar_range)
        for group in group_prices([turn.price for turn in turns], tolerance["price"])
    ]
    return _Scan(timeframe, bars, atr, tolerance, turns, levels)


def _merge_levels(levels: List[_Level]) -> _Level:
    """Join levels of several timeframes. A turning point that several of them show counts once."""
    turns: Dict[str, List[_Turn]] = {}
    seen: List[_Turn] = []
    by_timeframe = [(timeframe, found) for level in levels for timeframe, found in level.turns.items()]
    for timeframe, found in sorted(by_timeframe, key=lambda item: TIMEFRAME_SECONDS[item[0]]):
        new = [
            turn for turn in found
            if not any(turn.kind == other.kind and turn.opened <= other.opened < turn.closed for other in seen)
        ]
        turns.setdefault(timeframe, []).extend(new)
        seen += new
    latest = max(levels, key=lambda level: (level.crossed_at or 0, level.side != 0))
    statuses = {level.status for level in levels}
    return replace(
        latest,
        turns=turns,
        crossings=max(level.crossings for level in levels),
        status=next(status for status in ("role_reversal", "broken", "intact") if status in statuses),
    )


def _describe(level: _Level, price: float, atr: Optional[float], show_timeframes: bool) -> Dict[str, Any]:
    prices = level.prices
    low, high, value = min(prices), max(prices), float(np.median(prices))
    opened = [turn.opened for turns in level.turns.values() for turn in turns]
    row: Dict[str, Any] = {
        "type": "range" if low <= price <= high else "support" if high < price else "resistance",
        "value": value,
        "zone_low": low,
        "zone_high": high,
        "distance_pct": round(distance_pct(value, price), 3),
    }
    if atr:
        row["distance_atr"] = round((value - price) / atr, 2)
    row.update(
        touches=level.touches,
        first_touch=_format_time_minimal(min(opened)),
        last_touch=_format_time_minimal(max(opened)),
        status=level.status,
        crossings=level.crossings,
    )
    if level.crossed_at is not None:
        row["last_crossing"] = _format_time_minimal(level.crossed_at)
    if level.side:
        row["side"] = "above" if level.side > 0 else "below"
    if show_timeframes:
        row["source_timeframes"] = sorted(level.turns, key=lambda name: TIMEFRAME_SECONDS[name])
    return row


def _fibonacci(scan: _Scan, price: float) -> Optional[Dict[str, Any]]:
    """Retracements and extensions of the latest swing that contains the price, else of the latest one."""
    # Inside one bar, nobody knows whether the high or the low came first.
    swings = [(start, end) for start, end in zip(scan.turns, scan.turns[1:]) if start.bar < end.bar]
    if not swings:
        return None

    def contains(swing: Tuple[_Turn, _Turn]) -> bool:
        return min(turn.price for turn in swing) <= price <= max(turn.price for turn in swing)

    chosen = next((swing for swing in reversed(swings) if contains(swing)), swings[-1])
    rises = chosen[1].kind == _HIGH
    low, high = sorted(turn.price for turn in chosen)
    size = high - low
    targets = [("retracement", ratio, high - ratio * size if rises else low + ratio * size) for ratio in _RETRACEMENTS]
    if rises or price > high:
        targets += [("extension", ratio, high + (ratio - 1) * size) for ratio in _EXTENSIONS]
    if not rises or price < low:
        targets += [("extension", ratio, low - (ratio - 1) * size) for ratio in _EXTENSIONS]

    def swing_row(swing: Tuple[_Turn, _Turn]) -> Dict[str, Any]:
        start, end = ({"time": _format_time_minimal(turn.opened), "value": turn.price} for turn in swing)
        return {
            "direction": "up" if swing[1].kind == _HIGH else "down",
            "start": start,
            "end": end,
            "contains_current_price": contains(swing),
        }

    return {
        "timeframe": scan.timeframe,
        "selection_rule": "latest confirmed swing that contains the price, else the latest confirmed one",
        "swing": swing_row(chosen),
        "levels": [
            {
                "label": f"{ratio:.1%}".replace(".0%", "%"),
                "kind": kind,
                "value": value,
                "type": "support" if value <= price else "resistance",
                "distance_pct": round(distance_pct(value, price), 3),
            }
            for kind, ratio, value in sorted(targets, key=lambda target: target[2])
        ],
        "selection_candidates": [
            {"selected": swing is chosen, **swing_row(swing)} for swing in reversed(swings[-5:])
        ],
    }


def _choose_side(
    rows: List[Dict[str, Any]], side: str, *, price: float, min_touches: int, max_levels: Optional[int],
    max_distance_pct: Optional[float], first_bar: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The nearest levels of one side. ``rows`` are sorted by distance.

    If none has enough touches, the nearest turning point stands in, and a warning says so.
    """
    rows = [row for row in rows if row["type"] == side]
    reach = np.inf if max_distance_pct is None else max_distance_pct + 1e-9
    near = [row for row in rows if abs(distance_pct(row["value"], price)) <= reach]
    enough = [row for row in near if row["touches"] >= min_touches]
    if enough:
        return enough[:max_levels], []
    if near:
        code = "fewer_touches"
        within = "" if max_distance_pct is None else f" within max_distance_pct={max_distance_pct:g}"
        message = f"No {side}{within} has {min_touches} touches; the nearest turning point is shown instead."
    elif rows:
        code = f"no_{side}_levels"
        away = abs(rows[0]["distance_pct"])
        message = f"The nearest {side} is {away:g}% away, beyond max_distance_pct={max_distance_pct:g}."
    else:
        code = f"no_{side}_levels"
        message = f"No {side} in the bars since {first_bar}. A longer lookback or timeframe looks further back."
    return near[:1], [{"code": code, "side": side, "message": message}]


def find_levels(
    history: Mapping[str, pd.DataFrame],
    *,
    price: float,
    tolerance_pct: Optional[float] = None,
    min_touches: int = 2,
    max_levels: Optional[int] = 4,
    max_distance_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Find levels around ``price`` in the bars of one timeframe, or of several and merge them.

    ``history`` holds complete bars by timeframe. ``max_levels`` counts per side; None returns all.
    """
    by_length = sorted(history.items(), key=lambda item: TIMEFRAME_SECONDS[item[0]])
    scans = [_scan(name, bars, tolerance_pct) for name, bars in by_length]
    unit = next((scan for scan in scans if scan.timeframe == _AUTO_ATR_TIMEFRAME), scans[0])
    levels = [level for scan in scans for level in scan.levels]
    merged = len(scans) > 1
    if merged:
        middles = [float(np.median(level.prices)) for level in levels]
        levels = [
            _merge_levels([levels[at] for at in group]) for group in group_prices(middles, unit.tolerance["price"])
        ]
    rows = [_describe(level, price, unit.atr, merged) for level in levels]
    rows.sort(key=lambda row: abs(row["value"] - price))
    window = {
        "start": _format_time_minimal(min(_opened(scan) for scan in scans)),
        "end": _format_time_minimal(max(_closed(scan) for scan in scans)),
    }
    limits: Dict[str, Any] = {
        "price": price, "min_touches": min_touches, "max_levels": max_levels, "max_distance_pct": max_distance_pct,
    }
    supports, below = _choose_side(rows, "support", first_bar=window["start"], **limits)
    resistances, above = _choose_side(rows, "resistance", first_bar=window["start"], **limits)
    ranges = [row for row in rows if row["type"] == "range" and row["touches"] >= min_touches]
    # The longest timeframe whose swing contains the price, else the longest one.
    grids = [grid for scan in reversed(scans) if (grid := _fibonacci(scan, price)) is not None]
    grids.sort(key=lambda grid: not grid["swing"]["contains_current_price"])
    return {
        "supports": supports,
        "resistances": resistances,
        "ranges": ranges[:max_levels],
        "atr": None if unit.atr is None else _significant(unit.atr),
        "atr_timeframe": unit.timeframe if merged else None,
        "tolerance": show_tolerance(unit.tolerance),
        "scan_window": window,
        "lookback_bars": max(len(scan.bars) for scan in scans),
        "per_timeframe": [_describe_scan(scan) for scan in scans] if merged else None,
        "fibonacci": grids[0] if grids else None,
        "warnings": below + above,
    }


def _opened(scan: _Scan) -> float:
    return float(scan.bars["time"].iloc[0])


def _closed(scan: _Scan) -> float:
    return bar_close_epoch(float(scan.bars["time"].iloc[-1]), scan.timeframe)


def _significant(value: float) -> float:
    return float(f"{value:.3g}")


def show_tolerance(tolerance: Dict[str, Any]) -> Dict[str, Any]:
    return {**tolerance, "price": _significant(tolerance["price"])}


def _describe_scan(scan: _Scan) -> Dict[str, Any]:
    return {
        "timeframe": scan.timeframe,
        "bars": len(scan.bars),
        "start": _format_time_minimal(_opened(scan)),
        "end": _format_time_minimal(_closed(scan)),
        "atr": None if scan.atr is None else _significant(scan.atr),
        "tolerance": show_tolerance(scan.tolerance),
    }


_STANDARD_ONLY = ("first_touch", "side")


def shape_levels(answer: Mapping[str, Any], detail: str) -> Dict[str, Any]:
    """Leave out what the detail level does not promise."""
    out = dict(answer)
    if detail != "full":
        out.pop("fibonacci", None)
    if detail == "compact":
        out.pop("per_timeframe", None)
        for key in ("supports", "resistances"):
            out[key] = [_without(row, _STANDARD_ONLY) for row in answer[key]]
        out["ranges"] = [_without(row, _STANDARD_ONLY[:1]) for row in answer["ranges"]]
    return {key: value for key, value in out.items() if value is not None}


def _without(row: Mapping[str, Any], names: Iterable[str]) -> Dict[str, Any]:
    return {key: value for key, value in row.items() if key not in names}
