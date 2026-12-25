"""The engines that find chart patterns: our own detectors, and the library stock-pattern if somebody installed it."""

import importlib
import threading
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..patterns.classic import ClassicDetectorConfig
from ..patterns.common import SMOOTHED
from ..patterns.ensemble import merge_classic_ensemble
from ..utils.coercion import exact_integer, parse_bool_like
from ..utils.ohlcv import select_ohlcv_volume
from ..utils.time import _format_time_minimal
from .patterns_rows import Row, chart_rows
from .patterns_settings import PatternsError

_SCALE_FACTORS = (0.8, 1.0, 1.25)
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


def _scale_factors(options: Dict[str, Any]) -> List[float]:
    """The factors of swing_atr that native_multiscale searches. 1 is always among them."""
    factors = options.get("native_scale_factors", options.get("native_scales", _SCALE_FACTORS))
    if isinstance(factors, str):
        factors = factors.replace(";", ",").split(",")
    return sorted({1.0, *map(float, factors)})


def _native_rows(
    symbol: str, df: pd.DataFrame, cfg: ClassicDetectorConfig, options: Dict[str, Any], price: Optional[float]
) -> List[Row]:
    """Chart patterns of our own detectors, with ``native_multiscale`` among swings of several sizes."""
    if parse_bool_like(options.get("native_multiscale", False)) is not True:
        return chart_rows(df, cfg, price)
    merged = merge_classic_ensemble({
        f"{scale:g}": chart_rows(df, replace(cfg, swing_atr=cfg.swing_atr * scale), price)
        for scale in _scale_factors(options)
    })
    for row in merged:
        row["native_scale_factors"] = [float(scale) for scale in row.pop("source_engines")]
    return merged


def _infer_stock_pattern_status(row: Dict[str, Any]) -> str:
    """Map explicit external lifecycle metadata without inventing a state."""
    status = str(row.get("status") or "").strip().lower()
    if status in {"completed", "confirmed"}:
        return "completed"
    if status in {"forming", "developing", "fallback"}:
        return "forming"
    return "detected"


def _stock_pattern_rows(
    symbol: str, df: pd.DataFrame, cfg: ClassicDetectorConfig, options: Dict[str, Any], price: Optional[float]
) -> List[Row]:
    """Chart patterns of the library stock-pattern. They have no prices, but ``details`` with what it says."""
    sp_utils, load_err = _load_stock_pattern_utils(options)
    if load_err:
        raise RuntimeError(load_err)
    sp_df = _build_stock_pattern_frame(df)
    if len(sp_df) != len(df) or sp_df.index.hasnans or not sp_df.index.is_unique or not sp_df.index.is_monotonic_increasing:
        raise ValueError("Stock-pattern requires one ordered observation per candle.")

    bars_left = exact_integer(options.get("stock_bars_left", 6))
    bars_right = exact_integer(options.get("stock_bars_right", 6))

    pivots_cache: Dict[str, pd.DataFrame] = {}

    def _get_pivots(pivot_type: str) -> pd.DataFrame:
        if pivot_type not in pivots_cache:
            piv = sp_utils.get_max_min(sp_df, barsLeft=bars_left, barsRight=bars_right, pivot_type=pivot_type)
            pivots_cache[pivot_type] = piv if isinstance(piv, pd.DataFrame) else pd.DataFrame()
        return pivots_cache[pivot_type]

    fn_specs = [
        ("find_double_top", "both", "bearish"),
        ("find_double_bottom", "both", "bullish"),
        ("find_triangles", "both", "neutral"),
        ("find_hns", "both", "bearish"),
        ("find_reverse_hns", "both", "bullish"),
        ("find_bullish_flag", "low", "bullish"),
        ("find_bearish_flag", "high", "bearish"),
        ("find_uptrend_line", "low", "bullish"),
        ("find_downtrend_line", "high", "bearish"),
    ]
    out_list: List[Dict[str, Any]] = []
    for fn_name, pivot_type, direction in fn_specs:
        fn = getattr(sp_utils, fn_name, None)
        if not callable(fn):
            continue
        pivots = _get_pivots(pivot_type)
        if pivots.empty:
            continue
        try:
            res = fn(symbol, sp_df, pivots, options)
        except Exception:
            continue
        if not isinstance(res, dict):
            continue
        start_ts = res.get("start")
        end_ts = res.get("end")
        s_idx = _index_pos_for_timestamp(sp_df.index, start_ts)
        e_idx = _index_pos_for_timestamp(sp_df.index, end_ts)
        if s_idx is None or e_idx is None or e_idx < max(s_idx, df.attrs.get("first", 0)):
            continue

        details = {
            key: value
            for key, value in res.items()
            if key not in {"sym", "pattern", "alt_name", "start", "end", "df_start", "df_end", "confidence"}
        }
        status = _infer_stock_pattern_status(res)
        if status == "detected":
            # Williams-style right confirmation: a structure whose end is
            # still inside bars_right of the right edge is forming.
            status = "forming" if e_idx >= len(sp_df) - max(1, bars_right) - 1 else "completed"
        name = _map_stock_pattern_name(res)
        out_list.append(
            {
                "name": name,
                "direction": {"Ascending Triangle": "bullish", "Descending Triangle": "bearish"}.get(name, direction),
                "status": status,
                "start_date": _timestamp_to_label(sp_df.index[s_idx]),
                "end_date": _timestamp_to_label(sp_df.index[e_idx]),
                "age_bars": len(sp_df) - 1 - e_idx,
                "start_index": s_idx,
                "end_index": e_idx,
                "details": _round_value(_to_jsonable(details)),
                # Most spans end at the newest bar, whatever happened there. So these rows follow ours.
                "event_time": 0.0,
                "finished": False,
                "hidden": status == "completed",
            }
        )
    return out_list


# Every engine takes the symbol, its bars, the settings of our detectors, those of the engines, and the newest price
_ENGINES: Dict[str, Callable[..., List[Row]]] = {"native": _native_rows, "stock_pattern": _stock_pattern_rows}


def find_chart_patterns(
    symbol: str,
    df: pd.DataFrame,
    cfg: ClassicDetectorConfig,
    options: Dict[str, Any],
    price: Optional[float] = None,
    engine: Optional[str] = None,
    ensemble: bool = False,
) -> Tuple[List[Row], Row]:
    """The rows of the chosen engines, one per shape, and what the answer says about the engines. An ensemble has
    ours and all others, or ours and those that ``engine`` names."""
    names = engine.split(",") if engine else ["native"]
    if ensemble:
        names = ["native", *(_ENGINES if names == ["native"] else names)]
    names = list(dict.fromkeys(names))
    if names == ["native"]:
        return _native_rows(symbol, df, cfg, options, price), {}
    found: Dict[str, List[Row]] = {}
    errors: Dict[str, str] = {}
    for name in names:
        try:
            found[name] = _ENGINES[name](symbol, df, cfg, options, price)
        except Exception as exc:
            errors[name] = str(exc) or type(exc).__name__
    if not found:
        problem = "; ".join(errors.values() if len(names) == 1 else map(": ".join, errors.items()))
        raise PatternsError(problem, code="pattern_engines_failed")
    if len(names) == 1:
        return found[names[0]], {"engine": names[0]}
    facts: Row = {
        "engine": "ensemble",
        "engine_findings": [{"engine": name, "n_patterns": len(rows)} for name, rows in found.items()],
    }
    if errors:
        facts.update(engine_errors=errors, partial_failure=True)
    return merge_classic_ensemble(found), facts
