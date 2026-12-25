"""Helpers for the engines that find chart patterns, for settings and for the price series of an answer."""

import importlib
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..patterns.common import SMOOTHED
from ..utils.coercion import UNPARSED_BOOL, exact_integer, parse_bool_like
from ..utils.coercion import safe_float as _safe_float
from ..utils.ohlcv import select_ohlcv_volume
from ..utils.time import _format_time_minimal
from ..utils.utils import to_float_np as __to_float_np

_STOCK_PATTERN_CODE_TO_NAME = {
    "TRNG": "Triangle",
    "DTOP": "Double Top",
    "DBOT": "Double Bottom",
    "HNSD": "Head and Shoulders",
    "HNSU": "Inverse Head and Shoulders",
    "UPTL": "Ascending Support Line",
    "DNTL": "Descending Resistance Line",
    "FLAGU": "Bull Flag",
    "FLAGD": "Bear Flag",
    "VCPU": "Bull VCP",
    "VCPD": "Bear VCP",
    "ABCDU": "Bull AB=CD",
    "ABCDD": "Bear AB=CD",
    "BATU": "Bull Bat",
    "BATD": "Bear Bat",
    "GARTU": "Bull Gartley",
    "GARTD": "Bear Gartley",
    "CRABU": "Bull Crab",
    "CRABD": "Bear Crab",
    "BFLYU": "Bull Butterfly",
    "BFLYD": "Bear Butterfly",
}
_STOCK_PATTERN_UTILS_CACHE: Dict[str, Any] = {}
_STOCK_PATTERN_UTILS_CACHE_LOCK = threading.Lock()


def _pattern_series(
    frame: pd.DataFrame,
    series_time: str,
    *,
    to_float_np: Any = __to_float_np,
    format_time: Any = _format_time_minimal,
) -> Dict[str, Any]:
    """Keep one slot per bar so detector indices address both series."""
    def _values(column: str) -> List[Optional[float]]:
        return [_safe_float(value) for value in to_float_np(frame.get(column)).tolist()]

    series: Dict[str, Any] = {"series_close": _values("close")}
    if "time" in frame.columns:
        epoch_mode = str(series_time).lower() == "epoch"
        times = []
        for epoch in _values("time"):
            try:
                times.append(epoch if epoch_mode or epoch is None else format_time(epoch))
            except (OverflowError, OSError, ValueError):
                times.append(None)
        series["series_epoch" if epoch_mode else "series_time"] = times
    return series


def _config_bool(config: Optional[Dict[str, Any]], key: str, default: bool) -> bool:
    parsed = parse_bool_like((config or {}).get(key), allow_none=True)
    return default if parsed is None or parsed is UNPARSED_BOOL else bool(parsed)


def _config_int(config: Optional[Dict[str, Any]], key: str, default: int) -> int:
    return int(_config_float(config, key, default))


def _config_float(config: Optional[Dict[str, Any]], key: str, default: float) -> float:
    """A number of the config, at least 0, or the default if there is none."""
    value = _safe_float((config or {}).get(key), default)
    return max(0.0, float(default if value is None else value))


def _round_value(value: Any) -> Any:
    """Round floats while preserving JSON scalar and container types."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(key): _round_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_value(item) for item in value]
    try:
        return float(np.round(float(value), 8))
    except Exception:
        return value


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return _format_pandas_timestamp(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    return value


def _timestamp_to_label(ts: Any) -> Optional[str]:
    try:
        if isinstance(ts, pd.Timestamp):
            return _format_pandas_timestamp(ts)
    except Exception:
        return None
    return None


def _format_pandas_timestamp(ts: pd.Timestamp) -> str:
    normalized = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return _format_time_minimal(float(normalized.timestamp()))


def _load_stock_pattern_utils(
    config: Optional[Dict[str, Any]],
) -> Tuple[Optional[Any], Optional[str]]:
    _ = config
    # Try known module paths for stock_pattern (underscore and no-separator variants)
    candidate_modules = (
        "stock_pattern.utils",
        "stockpattern.utils",
    )
    required = ("get_max_min", "find_double_top", "find_double_bottom")
    last_err: Optional[str] = None
    for module_name in candidate_modules:
        module = _STOCK_PATTERN_UTILS_CACHE.get(module_name)
        if module is not None:
            return module, None

        with _STOCK_PATTERN_UTILS_CACHE_LOCK:
            module = _STOCK_PATTERN_UTILS_CACHE.get(module_name)
            if module is not None:
                return module, None
            try:
                module = importlib.import_module(module_name)
            except Exception as ex:
                last_err = str(ex)
                continue
            if not all(callable(getattr(module, fn, None)) for fn in required):
                last_err = (
                    f"module '{module_name}' missing required stock-pattern functions"
                )
                continue
            _STOCK_PATTERN_UTILS_CACHE[module_name] = module
            return module, None

    tail = f" Last import error: {last_err}" if last_err else ""
    return None, (
        "stock-pattern engine unavailable in current environment; "
        "install stock-pattern from https://github.com/BennyThadikaran/stock-pattern"
        + tail
    )


def _index_pos_for_timestamp(index: pd.Index, ts: Any) -> Optional[int]:
    try:
        if isinstance(index, pd.DatetimeIndex):
            stamp = pd.Timestamp(ts)
            if pd.isna(stamp):
                return None
            if stamp.tzinfo is not None:
                stamp = stamp.tz_convert(index.tz)
            elif index.tz is not None:
                stamp = stamp.tz_localize("UTC").tz_convert(index.tz)
            loc = index.get_loc(stamp)
        else:
            loc = index.get_loc(exact_integer(ts))
        # A slice or boolean mask cannot identify a unique candle.
        return int(loc) if isinstance(loc, (int, np.integer)) else None
    except Exception:
        return None


def _build_stock_pattern_frame(df: pd.DataFrame) -> pd.DataFrame:
    src = df.copy()
    suffix = SMOOTHED if f"close{SMOOTHED}" in src.columns else ""
    close_col = f"close{suffix}" if "close" in src.columns else "Close"
    open_col = f"open{suffix}" if "open" in src.columns else "Open"
    high_col = f"high{suffix}" if "high" in src.columns else "High"
    low_col = f"low{suffix}" if "low" in src.columns else "Low"
    _, volume = select_ohlcv_volume(src)

    out = pd.DataFrame(
        {
            "Open": pd.to_numeric(src.get(open_col), errors="coerce"),
            "High": pd.to_numeric(src.get(high_col), errors="coerce"),
            "Low": pd.to_numeric(src.get(low_col), errors="coerce"),
            "Close": pd.to_numeric(src.get(close_col), errors="coerce"),
            "Volume": np.nan if volume is None else volume,
        }
    )

    # Build a UTC-normalized DatetimeIndex from the 'time' column when available;
    # fall back to an existing DatetimeIndex (after stripping timezone) or a RangeIndex.
    if "time" in src.columns:
        try:
            idx = pd.to_datetime(
                pd.to_numeric(src["time"], errors="coerce"), unit="s", utc=True
            )
            out.index = pd.DatetimeIndex(idx).tz_localize(None)
        except Exception:
            out.index = pd.RangeIndex(start=0, stop=len(out), step=1)
    elif isinstance(src.index, pd.DatetimeIndex):
        out.index = src.index.tz_convert(None) if src.index.tz is not None else src.index
    else:
        out.index = pd.RangeIndex(start=0, stop=len(out), step=1)
    return out.dropna(subset=["Open", "High", "Low", "Close"]).copy()


def _map_stock_pattern_name(row: Dict[str, Any]) -> str:
    code = str(row.get("pattern", "")).upper().strip()
    alt = str(row.get("alt_name", "")).strip()
    if code == "TRNG" and alt:
        return f"{'Symmetrical' if alt == 'Symmetric' else alt} Triangle"
    if alt:
        return alt
    return _STOCK_PATTERN_CODE_TO_NAME.get(code, code or "Unknown")


def _normalize_engine_name(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def _parse_engine_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [
            part.strip() for part in value.replace(";", ",").split(",") if part.strip()
        ]
        return [_normalize_engine_name(part) for part in parts]
    if isinstance(value, (list, tuple, set)):
        return [_normalize_engine_name(part) for part in value if str(part).strip()]
    return [_normalize_engine_name(value)]


def _parse_native_scale_factors(config: Optional[Dict[str, Any]]) -> List[float]:
    cfg_map = config if isinstance(config, dict) else {}
    raw = cfg_map.get("native_scale_factors", cfg_map.get("native_scales"))
    vals: List[float] = []
    if isinstance(raw, str):
        parts = [
            part.strip() for part in raw.replace(";", ",").split(",") if part.strip()
        ]
        for part in parts:
            try:
                vals.append(float(part))
            except Exception:
                continue
    elif isinstance(raw, (list, tuple, set)):
        for item in raw:
            try:
                vals.append(float(item))
            except Exception:
                continue
    if not vals:
        vals = [0.8, 1.0, 1.25]
    out: List[float] = []
    seen = set()
    for value in vals:
        if not np.isfinite(value) or value <= 0:
            continue
        clamped = float(max(0.3, min(3.0, value)))
        key = round(clamped, 4)
        if key in seen:
            continue
        seen.add(key)
        out.append(clamped)
    if 1.0 not in [round(value, 4) for value in out]:
        out.insert(0, 1.0)
    return out
