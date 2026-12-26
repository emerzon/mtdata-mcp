"""Shorter answers: choose some rows, merge rows into longer bars, or write a column as a short text."""

import heapq
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import ruptures as rpt
from tsdownsample import LTTBDownsampler

from ..shared.constants import (
    SIMPLIFY_DEFAULT_METHOD,
    SIMPLIFY_DEFAULT_MODE,
    SIMPLIFY_DEFAULT_POINTS,
    TIMEFRAME_SECONDS,
)
from .swings import DEFAULT_SWING_ATR, find_swings, median_atr_share
from .time import _broker_calendar_timezone

_DAY = 86_400
_PRICES = ("open", "high", "low", "close")
_VOLUMES = ("tick_volume", "real_volume", "volume", "volume_real")
# Lengths of merged bars in seconds. Those of less than a day fill it evenly.
_LENGTHS = (
    1, 2, 3, 5, 10, 15, 20, 30, *(60 * minutes for minutes in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30)),
    *(3600 * hours for hours in (1, 2, 3, 4, 6, 8, 12)),
    *(_DAY * days for days in (1, 2, 3, 7, 14, 28, 91, 182, 364, 728, 1_820, 3_640, 18_200)),
)
_WITH_POINTS = ("select", "approximate", "resample")
_LETTERS = "abcdefghijklmnopqrstuvwxyz"

Result = Tuple[pd.DataFrame, Optional[Dict[str, Any]]]


def complete_simplify_spec(simplify: Dict[str, Any], rows: int) -> Dict[str, Any]:
    """Fill in mode, method and size. A ratio becomes a number of rows here, so every method understands it."""
    spec = {"mode": SIMPLIFY_DEFAULT_MODE, "method": SIMPLIFY_DEFAULT_METHOD}
    spec.update((name, value) for name, value in simplify.items() if value is not None)
    ratio = spec.pop("ratio", None)
    if ratio is not None:
        spec["points"] = max(2, round(rows * ratio))
    elif spec["mode"] in _WITH_POINTS and not spec.keys() & {"points", "epsilon", "max_error", "segments", "bucket_seconds"}:
        spec["points"] = SIMPLIFY_DEFAULT_POINTS
    return spec


def nothing_left_out(spec: Dict[str, Any], rows: int) -> Dict[str, Any]:
    """What an answer says if it was to be shortened and has all its rows."""
    points = spec.get("points")
    why = f"simplify keeps up to {points}. Set fewer points for fewer rows" if points and rows <= points else "these settings leave none out"
    return {"simplified": False, "simplify_note": f"All {rows} rows are shown, because {why}."}


def _corners(x: np.ndarray, y: np.ndarray, points: Optional[int], epsilon: float) -> List[int]:
    """Ramer, Douglas and Peucker: keep the row that is furthest from the line through its neighbours, and look again.

    It ends with ``points`` rows, or if no row is further than ``epsilon`` from the line.
    """
    kept, found = [0, len(x) - 1], []

    def search(first: int, last: int) -> None:
        if last - first > 1:
            line = np.interp(x[first + 1:last], x[[first, last]], y[[first, last]])
            distance = np.abs(y[first + 1:last] - line)
            furthest = int(distance.argmax())
            heapq.heappush(found, (-distance[furthest], first, first + 1 + furthest, last))

    search(*kept)
    while found and -found[0][0] > epsilon and (points is None or len(kept) < points):
        _, first, corner, last = heapq.heappop(found)
        kept.append(corner)
        search(first, corner)
        search(corner, last)
    return kept


def _best_parts(x: np.ndarray, y: np.ndarray, count: int, lines: bool) -> List[int]:
    """The first rows of so many parts that a line, or else a level, fits best."""
    signal = y.reshape(-1, 1)
    if lines:
        # Without the column of ones a line has to pass through zero, so a level was fitted instead.
        signal = np.column_stack([y, (x - x[0]) / (x[-1] - x[0] or 1.0), np.ones(len(x))])
    count = min(count, len(x) // 2)
    if count < 2:
        return [0]
    # If every row can start a part, 100,000 rows take 90 seconds. With 20 places for each part, lines are 3.9 usual
    # moves away from 10,000 closes of 3 markets instead of 4.0, and levels 2.5 as before.
    places = max(2_000, min(20 * count, 10_000), 2 * count)
    search = rpt.BottomUp(model="linear" if lines else "l2", min_size=2, jump=max(1, len(x) // places))
    return search.fit(signal).predict(n_bkps=count - 1)


def _level_parts(y: np.ndarray, max_error: float) -> List[int]:
    """The first rows of parts in which no value is further than ``max_error`` from their mean, from left to right."""
    starts, low, high, total = [0], y[0], y[0], y[0]
    for row in range(1, len(y)):
        low, high, total = min(low, y[row]), max(high, y[row]), total + y[row]
        mean = total / (row + 1 - starts[-1])
        if max(high - mean, mean - low) > max_error * (1 + 1e-9):
            starts.append(row)
            low = high = total = y[row]
    return starts


def choose_rows(x: Sequence[float], y: Sequence[float], spec: Dict[str, Any]) -> Tuple[List[int], Dict[str, Any]]:
    """The rows that keep the shape of ``y``, always with the first and the last one, and how exact they are."""
    x = np.asarray(x, dtype=float)
    y = pd.Series(y, dtype=float).ffill().bfill().fillna(0.0).to_numpy()
    method, points, max_error = spec["method"], spec.get("points"), spec.get("max_error")
    if points and points >= len(x):
        kept = range(len(x))
    elif method == "lttb":
        kept = LTTBDownsampler().downsample(x, y, n_out=points) if points > 2 else []
    elif method == "rdp" or (method == "pla" and max_error):
        kept = _corners(x, y, points, spec.get("epsilon") or max_error or 0.0)
    elif max_error:
        kept = _level_parts(y, max_error)
    else:
        kept = _best_parts(x, y, spec.get("segments") or points - 1, lines=method == "pla")
        if method == "pla":
            # Lines through the last rows of the parts are closer to the closes of 14 markets than lines through the
            # first ones: 1.81 against 1.94 usual moves away on average.
            kept = [row - 1 for row in kept if row]
    rows = np.unique([0, *(int(row) for row in kept if row < len(x)), len(x) - 1])
    if method == "apca":
        sketch = pd.Series(y).groupby(np.searchsorted(rows, np.arange(len(x)), side="right")).transform("mean")
    else:
        sketch = np.interp(x, x[rows], y[rows])
    given = {name: spec[name] for name in ("points", "epsilon", "max_error", "segments") if name in spec}
    return rows.tolist(), {"method": method, **given, "observed_max_error": float(f"{np.abs(y - sketch).max():.3g}")}


def choose_shared_rows(x: Sequence[float], columns: Dict[str, Sequence[float]], spec: Dict[str, Any]) -> List[int]:
    """Rows that keep the shape of several columns at once. Each column has its share, so that no spike of any is lost."""
    points = spec.get("points")
    share = {**spec, "points": max(3, round(points / len(columns)))} if points else spec
    kept = set().union(*(choose_rows(x, values, share)[0] for values in columns.values()))
    if not points or len(kept) == points:
        return sorted(kept)
    # The columns can agree on rows. Others from the shape of all together fill the places that are left.
    table = pd.DataFrame(columns, dtype=float)
    together = ((table - table.min()) / (table.max() - table.min()).replace(0.0, 1.0)).sum(axis=1)
    best = choose_rows(x, together, {"method": "lttb", "points": points})[0]
    if len(kept) > points:
        return best
    spare = [row for row in best if row not in kept]
    return sorted(kept.union(spare[at] for at in np.linspace(0, len(spare) - 1, points - len(kept)).round().astype(int)))


def _merge(df: pd.DataFrame, parts: np.ndarray, averages: Sequence[str] = ()) -> pd.DataFrame:
    """One row per part, as a longer bar: first open, highest high, lowest low, sum of volumes, last of all others."""
    rules = {
        **{name: "last" for name in df}, **{name: "mean" for name in averages}, **{name: "sum" for name in _VOLUMES},
        "time": "first", "__epoch": "first", "open": "first", "high": "max", "low": "min", "spread_low": "min",
        "spread_low_points": "min",
    }
    return df.groupby(parts).agg({name: rules[name] for name in df}).reset_index(drop=True)


def _select(df: pd.DataFrame, spec: Dict[str, Any]) -> Result:
    rows, found = choose_rows(df["__epoch"], _values(df, spec), spec)
    return df.iloc[rows], found


def _approximate(df: pd.DataFrame, spec: Dict[str, Any]) -> Result:
    rows, found = choose_rows(df["__epoch"], _values(df, spec), spec)
    known = {"time", "__epoch", "time_epoch", "flags", *_PRICES, *_VOLUMES}
    averages = [
        name for name in df if name not in known
        and pd.api.types.is_numeric_dtype(df[name]) and not pd.api.types.is_bool_dtype(df[name])
    ]
    parts = np.searchsorted(rows, np.arange(len(df)), side="right")
    return _merge(df, parts, averages), {**found, **({"segment_mean_columns": averages} if averages else {})}


def _part_is_cut(missing: np.ndarray, clock: np.ndarray, at: int) -> bool:
    """Whether a merged bar lacks more of its time than those of other days at the same hours, or anything at all."""
    others = missing[clock == clock[at]]
    return bool(missing[at] > (0 if len(others) == 1 else np.delete(others, 0 if at == 0 else -1).min()))


def _resample(df: pd.DataFrame, spec: Dict[str, Any], bar_seconds: Optional[int]) -> Result:
    """Merge the rows of equal periods. Like the candles of MT5, they count from midnight on the broker's clock."""
    if bar_seconds == TIMEFRAME_SECONDS["MN1"]:
        raise ValueError("simplify.mode=resample cannot merge months, which differ in length. Use select or approximate.")
    opened = pd.to_datetime(df["__epoch"], unit="s", utc=True)
    zone = _broker_calendar_timezone(opened.iloc[0].to_pydatetime())
    clock = (opened.dt.tz_convert(zone).dt.tz_localize(None) - pd.Timestamp(0)).dt.total_seconds().to_numpy()

    def since_start(length: int) -> np.ndarray:
        if length < _DAY:
            return clock % _DAY % length
        # Weeks start on Sunday, and 1970 started on a Thursday.
        return (clock - (3 * _DAY if length % (7 * _DAY) == 0 else 0)) % length

    shortest = bar_seconds or 1
    length = spec.get("bucket_seconds")
    if length is None:
        fitting = (
            seconds for seconds in _LENGTHS
            if seconds % shortest == 0 and len(np.unique(clock - since_start(seconds))) <= spec["points"]
        )
        length = next(fitting, _LENGTHS[-1])
    elif length % shortest:
        raise ValueError(
            f"simplify.bucket_seconds={length} does not fit bars of {shortest} seconds. Use a multiple of {shortest}."
        )
    since = since_start(length)
    starts, first_rows, parts = np.unique(clock - since, return_index=True, return_inverse=True)
    merged = _merge(df, parts)
    merged["__epoch"] = (df["__epoch"].to_numpy(dtype=float) - since)[first_rows]
    found: Dict[str, Any] = {"bucket_seconds": length}
    if bar_seconds:
        late = since[first_rows]
        early = length - bar_seconds - since[np.r_[first_rows[1:] - 1, len(df) - 1]]
        found["partial_rows"] = [
            name for name, at, missing in (("first", 0, late), ("last", len(starts) - 1, early))
            if _part_is_cut(missing, starts % _DAY, at)
        ]
        same = [name for name, seconds in TIMEFRAME_SECONDS.items() if seconds == length and name != "MN1"]
        if same:
            found["note"] = f"timeframe={same[0]} loads such candles directly, and none of them is cut."
    return merged, found


def _column(df: pd.DataFrame, spec: Dict[str, Any]) -> str:
    """The column that a shape or a text is made of: the one that the request names, or the close or bid."""
    return spec.get("value_col") or ("close" if "close" in df else "bid")


def _values(df: pd.DataFrame, spec: Dict[str, Any], *, complete: bool = False) -> np.ndarray:
    name = _column(df, spec)
    if name not in df:
        names = [str(column) for column in df if not str(column).startswith("_") and column != "time"]
        raise ValueError(f"simplify.value_col: there is no column {name!r}. Available: {', '.join(names)}.")
    values = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
    if complete and (gaps := int(np.isnan(values).sum())):
        raise ValueError(f"simplify.value_col: {name} has no value on {gaps} of {len(values)} rows.")
    return values


def _zigzag(df: pd.DataFrame, spec: Dict[str, Any]) -> Result:
    """The first and the last row, and the turning points between them."""
    named = spec.get("value_col")
    if named is None and set(_PRICES) <= set(df):
        prices = [df[name].to_numpy(dtype=float) for name in _PRICES]
    else:
        prices = [_values(df, spec, complete=True)] * 4
    if min(column.min() for column in prices) <= 0:
        raise ValueError(f"simplify.mode=segment measures percent, so {named or 'the price'} has to be above zero.")
    percent = spec.get("threshold_pct") or float(f"{100 * DEFAULT_SWING_ATR * median_atr_share(*prices[1:]):.3g}")
    _, high, low, _ = prices
    swings = find_swings(*prices, percent / 100)
    rows = {0, len(df) - 1, int(high.argmax()), int(low.argmin()), *(swing.index for swing in swings)}
    if swings:  # The first leg starts at an extreme, too.
        before = slice(0, swings[0].index + 1)
        rows.add(int(low[before].argmin() if swings[0].kind == "high" else high[before].argmax()))
    return df.iloc[sorted(rows)], {"threshold_pct": percent} if percent else {}  # Six candles have no usual range yet.


def _encode(df: pd.DataFrame, spec: Dict[str, Any]) -> Result:
    values = _values(df, spec, complete=True)
    found: Dict[str, Any] = {"value_col": _column(df, spec), "schema": spec.get("schema") or "delta"}
    if found["schema"] == "envelope":
        text = "|".join(
            f"{name}={value:.10g}"
            for name, value in (("start", values[0]), ("end", values[-1]), ("min", values.min()), ("max", values.max()))
        )
        return pd.DataFrame({"encoding": [text]}), found
    changes = np.abs(np.diff(values))
    scale = spec.get("scale") or float(f"{np.median(changes[changes > 0]) if changes.any() else 1.0:.3g}")
    # Rounding the level and not each change keeps every value within half a step.
    steps = np.diff(np.round((values - values[0]) / scale), prepend=0).astype(int)
    if spec.get("as_chars"):
        text = "".join("+" if step > 0 else "-" if step < 0 else spec.get("zero_char") or "0" for step in steps)
    else:
        text = ",".join(map(str, steps))
    return pd.DataFrame({"encoding": [text]}), {**found, "start": float(f"{values[0]:.10g}"), "scale": scale}


def _symbolize(df: pd.DataFrame, spec: Dict[str, Any]) -> Result:
    """SAX: one letter for the mean of each part, by its place among normally distributed values."""
    values = _values(df, spec, complete=True)
    if spec.get("znorm", True):
        values = (values - values.mean()) / (values.std() or 1.0)
    letters = spec.get("alphabet") or _LETTERS
    parts = np.array_split(values, min(spec.get("paa") or 8, len(values)))
    limits = [NormalDist().inv_cdf(place / len(letters)) for place in range(1, len(letters))]
    text = "".join(letters[at] for at in np.searchsorted(limits, [part.mean() for part in parts], side="right"))
    found = {"value_col": _column(df, spec), "alphabet": letters, "paa": len(parts)}
    return pd.DataFrame({"symbolic": [text]}), found


def simplify_rows(df: pd.DataFrame, spec: Dict[str, Any], *, bar_seconds: Optional[int] = None) -> Result:
    """The shorter table and what was done, or the same table and None if it is short enough.

    ``spec`` comes from ``complete_simplify_spec``. ``bar_seconds`` is the length of the rows, if they are bars. The
    modes encode and symbolic return one row with a text instead of rows with times.
    """
    mode = spec["mode"]
    if mode not in {"encode", "symbolic"} and len(df) <= max(2, spec.get("points", 0)):
        return df, None
    if mode == "resample":
        result, found = _resample(df, spec, bar_seconds)
    else:
        run = {"select": _select, "approximate": _approximate, "segment": _zigzag, "encode": _encode, "symbolic": _symbolize}
        result, found = run[mode](df, spec)
    return result.reset_index(drop=True), {"mode": mode, **found, "original_rows": len(df), "returned_rows": len(result)}
