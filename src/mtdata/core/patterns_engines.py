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

ClassicEngineRunner = Callable[
    [str, pd.DataFrame, ClassicDetectorConfig, Optional[Dict[str, Any]], Optional[float]],
    Tuple[List[Dict[str, Any]], Optional[str]],
]
_CLASSIC_ENGINE_ORDER = ("native", "stock_pattern")
_CLASSIC_ENGINE_REGISTRY: Dict[str, ClassicEngineRunner] = {}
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


def _register_classic_engine(name: str) -> Callable[[ClassicEngineRunner], ClassicEngineRunner]:
    norm_name = _normalize_engine_name(name)

    def _decorator(func: ClassicEngineRunner) -> ClassicEngineRunner:
        _CLASSIC_ENGINE_REGISTRY[norm_name] = func
        return func

    return _decorator


def _available_classic_engines() -> Tuple[str, ...]:
    ordered = [name for name in _CLASSIC_ENGINE_ORDER if name in _CLASSIC_ENGINE_REGISTRY]
    ordered.extend(name for name in _CLASSIC_ENGINE_REGISTRY.keys() if name not in ordered)
    return tuple(ordered)


def _select_classic_engines(engine: str, ensemble: bool) -> Tuple[List[str], List[str]]:
    available = _available_classic_engines()
    requested = _parse_engine_list(engine)
    if not requested:
        requested = ["native"]
    if ensemble and requested == ["native"]:
        requested = list(available)
    if ensemble and "native" not in requested:
        requested = ["native"] + requested
    unique: List[str] = []
    invalid: List[str] = []
    for e in requested:
        if e in unique:
            continue
        if e in available:
            unique.append(e)
        else:
            invalid.append(e)
    if not unique:
        unique = ["native"]
    return unique, invalid


@_register_classic_engine("native")
def _run_classic_engine_native(
    symbol: str,
    df: pd.DataFrame,
    cfg: ClassicDetectorConfig,
    config: Optional[Dict[str, Any]],
    price: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Chart patterns of our own detectors, with ``native_multiscale`` among swings of several sizes."""
    options = config or {}
    scales = [1.0]
    if parse_bool_like(options.get("native_multiscale", False)) is True:
        scales = _parse_native_scale_factors(config)
    try:
        found = {
            f"{scale:g}": chart_rows(df, replace(cfg, swing_atr=cfg.swing_atr * scale), price)
            for scale in scales
        }
    except ValueError as exc:
        return [], str(exc)
    if len(found) == 1:
        return next(iter(found.values())), None
    merged = merge_classic_ensemble(found)
    for row in merged:
        row["native_scale_factors"] = [float(scale) for scale in row.pop("source_engines")]
    return merged, None


def _infer_stock_pattern_status(row: Dict[str, Any]) -> str:
    """Map explicit external lifecycle metadata without inventing a state."""
    status = str(row.get("status") or "").strip().lower()
    if status in {"completed", "confirmed"}:
        return "completed"
    if status in {"forming", "developing", "fallback"}:
        return "forming"
    return "detected"


@_register_classic_engine("stock_pattern")
def _run_classic_engine_stock_pattern(
    symbol: str,
    df: pd.DataFrame,
    cfg: ClassicDetectorConfig,
    config: Optional[Dict[str, Any]],
    price: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    _ = cfg, price
    sp_utils, load_err = _load_stock_pattern_utils(config)
    if load_err:
        return [], load_err
    if sp_utils is None:
        return [], "stock-pattern module unavailable"

    try:
        sp_df = _build_stock_pattern_frame(df)
    except Exception as ex:
        return [], f"Failed preparing data for stock-pattern: {ex}"

    if sp_df.empty:
        return [], "No valid candles after stock-pattern dataframe normalization"
    if len(sp_df) != len(df) or sp_df.index.hasnans or not sp_df.index.is_unique or not sp_df.index.is_monotonic_increasing:
        return [], "Stock-pattern requires one ordered observation per candle."

    cfg_map = config if isinstance(config, dict) else {}
    bars_left = exact_integer(cfg_map.get("stock_bars_left", 6))
    bars_right = exact_integer(cfg_map.get("stock_bars_right", 6))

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
            res = fn(symbol, sp_df, pivots, cfg_map)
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
    return out_list, None


def _run_classic_engine(
    engine: str,
    symbol: str,
    df: pd.DataFrame,
    cfg: ClassicDetectorConfig,
    config: Optional[Dict[str, Any]],
    price: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Rows of one engine or why it has none. Distances run from the last close or a newer ``price``."""
    runner = _CLASSIC_ENGINE_REGISTRY.get(_normalize_engine_name(engine))
    if runner is None:
        return [], f"Unsupported classic engine: {engine}"
    return runner(symbol, df, cfg, config, price)


def find_chart_patterns(
    symbol: str,
    df: pd.DataFrame,
    cfg: ClassicDetectorConfig,
    options: Dict[str, Any],
    price: Optional[float] = None,
    engine: Optional[str] = None,
    ensemble: bool = False,
) -> Tuple[List[Row], Row]:
    """The rows of the chosen engines, one per shape, and what the answer says about the engines."""
    engines, _ = _select_classic_engines(engine or "native", ensemble)
    found: Dict[str, List[Row]] = {}
    errors: Dict[str, str] = {}
    for name in engines:
        try:
            rows, error = _run_classic_engine(name, symbol, df, cfg, options, price)
        except Exception as exc:
            rows, error = [], str(exc) or type(exc).__name__
        if error:
            errors[name] = error
        else:
            found[name] = rows
    if engines == ["native"]:
        if errors:
            raise ValueError(errors["native"])
        return found["native"], {}
    if not found:
        problem = "; ".join(errors.values() if len(engines) == 1 else map(": ".join, errors.items()))
        raise PatternsError(problem, code="pattern_engines_failed")
    if len(engines) == 1:
        return found[engines[0]], {"engine": engines[0]}
    facts: Row = {
        "engine": "ensemble",
        "engine_findings": [{"engine": name, "n_patterns": len(rows)} for name, rows in found.items()],
    }
    if errors:
        facts.update(engine_errors=errors, partial_failure=True)
    return merge_classic_ensemble(found), facts
