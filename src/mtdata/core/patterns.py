import logging
import warnings
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mtdata.shared.output_contract import attach_completed_bar_input_policy
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..patterns.candlestick import WARMUP_BARS
from ..patterns.classic import ClassicDetectorConfig as _ClassicCfg
from ..patterns.classic import (
    validate_classic_detector_config as _validate_classic_detector_config,
)
from ..patterns.common import (
    closed_bar_cutoff_epoch,
    data_quality_warnings,
    keep_bars_closed_at_or_before,
    should_drop_last_live_bar,
)
from ..patterns.elliott import ElliottWaveConfig as _ElliottCfg
from ..patterns.ensemble import merge_classic_ensemble as _merge_classic_ensemble
from ..patterns.fractal import FractalDetectorConfig as _FractalCfg
from ..patterns.fractal import (
    validate_fractal_detector_config as _validate_fractal_detector_config,
)
from ..patterns.harmonic import HarmonicDetectorConfig as _HarmonicCfg
from ..patterns.harmonic import (
    validate_harmonic_detector_config as _validate_harmonic_detector_config,
)
from ..shared.constants import TIMEFRAME_MAP, TIMEFRAME_SECONDS
from ..shared.validators import invalid_timeframe_error
from ..utils.coercion import UNPARSED_BOOL, exact_integer, parse_bool_like
from ..utils.denoise import apply_denoise as apply_denoise_util
from ..utils.denoise import normalize_denoise_spec as _normalize_denoise_spec
from ..utils.freshness import completed_bar_freshness_fields
from ..utils.mt5 import (
    _mt5_copy_rates_from,
    _mt5_copy_rates_range,
    ensure_mt5_connection_or_raise,
    get_symbol_info_cached,
    mt5,
    resolve_public_symbol,
    symbol_price_digits_optional,
)
from ..utils.ohlcv import validate_and_clean_ohlcv_frame
from ..utils.time import _format_time_minimal, format_epoch_utc
from ..utils.utils import _parse_end_datetime, _parse_start_datetime
from ..utils.utils import to_float_np as __to_float_np
from ..utils.volume_profile import annotate_level_confluence
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway, mt5_connection_error
from .patterns_requests import PatternsDetectRequest
from .patterns_support import (
    _build_stock_pattern_frame,
    _index_pos_for_timestamp,
    _load_stock_pattern_utils,
    _map_stock_pattern_name,
    _normalize_engine_name,
    _parse_engine_list,
    _parse_native_scale_factors,
    _round_value,
    _timestamp_to_label,
    _to_jsonable,
)
from .patterns_use_cases import PatternsDetectDeps, run_patterns_detect
from .patterns_waves import candlestick_rows as _format_candlestick_patterns
from .patterns_waves import chart_rows as _format_chart_patterns
from .patterns_waves import elliott_rows as _format_elliott_patterns
from .patterns_waves import fractal_rows as _format_fractal_patterns
from .patterns_waves import harmonic_rows as _format_harmonic_patterns
from .volume_profile import compute_volume_profile_payload

logger = logging.getLogger(__name__)

_CLASSIC_ENGINE_ORDER = ("native", "stock_pattern")
_DEFAULT_ELLIOTT_SCAN_TIMEFRAMES = ("H1", "H4", "D1")
ClassicEngineRunner = Callable[
    [str, pd.DataFrame, _ClassicCfg, Optional[Dict[str, Any]], Optional[float]],
    Tuple[List[Dict[str, Any]], Optional[str]],
]
_CLASSIC_ENGINE_REGISTRY: Dict[str, ClassicEngineRunner] = {}


def _should_drop_last_pattern_bar(
    df: pd.DataFrame,
    timeframe: str,
    *,
    now_utc: Optional[datetime] = None,
    current_time_epoch: Optional[float] = None,
) -> bool:
    return should_drop_last_live_bar(
        df,
        timeframe,
        now_utc=now_utc,
        current_time_epoch=current_time_epoch,
    )


def _materialize_denoise_for_detectors(
    df: pd.DataFrame,
    spec: Dict[str, Any],
) -> bool:
    """Copy suffixed denoise columns onto canonical OHLC for pattern detectors.

    Detectors read ``close``/``high``/``low``. Default keep_original only adds
    ``close_dn``, so without this copy a denoise request is a no-op. Returns
    True when the close series used for pivots was replaced.
    """
    suffix = str(spec.get("suffix") or "_dn")
    application = df.attrs.get("denoise_last_application")
    added = (
        [str(name) for name in (application.get("added_columns") or [])]
        if isinstance(application, dict)
        else []
    )
    overwritten = (
        [str(name) for name in (application.get("overwrote_columns") or [])]
        if isinstance(application, dict)
        else []
    )
    close_applied = "close" in overwritten
    for name in ("open", "high", "low", "close", "volume", "tick_volume"):
        candidate = f"{name}{suffix}"
        if candidate in added and candidate in df.columns:
            df[name] = df[candidate]
            if name == "close":
                close_applied = True
    return close_applied


def _require_full_ohlc_denoise_columns(
    spec: Dict[str, Any],
    *,
    requested: Any,
) -> Dict[str, Any]:
    """Force OHLC-wide denoising, rejecting an explicitly partial column set.

    ``normalize_denoise_spec`` defaults ``columns`` to ``["close"]``, which is
    right for indicator inputs but wrong for candle geometry.
    """
    explicit_columns = isinstance(requested, dict) and "columns" in requested
    if not explicit_columns:
        out = dict(spec)
        out["columns"] = "ohlc"
        return out

    selected = spec.get("columns")
    if isinstance(selected, str):
        complete = selected in {"ohlc", "ohlcv"}
    else:
        complete = {
            str(column).strip().lower() for column in (selected or [])
        }.issuperset({"open", "high", "low", "close"})
    if not complete:
        raise ValueError(
            "Pattern denoising requires all OHLC columns; pass "
            "denoise.columns='ohlc' or omit columns to use the pattern-safe "
            "default. Smoothing a subset leaves the remaining prices raw, so "
            "pivot geometry would come from bars that never existed."
        )
    return dict(spec)


def _denoise_bars(
    df: pd.DataFrame, denoise: Dict[str, Any], symbol: str, timeframe: str, warnings_out: List[str]
) -> None:
    """Smooth open, high, low and close together, because a shape needs all four. If that fails, the raw prices stay
    and ``attrs`` says so, or the answer would claim smoothed prices."""
    try:
        dn = _normalize_denoise_spec(denoise, default_when="pre_ti")
        if not dn:
            return
        dn = _require_full_ohlc_denoise_columns(dn, requested=denoise)
        apply_denoise_util(df, dn)
        df.attrs["pattern_denoise_applied"] = _materialize_denoise_for_detectors(df, dn)
        df.attrs["pattern_denoise_effective_spec"] = dict(dn)
        application = df.attrs.get("denoise_last_application")
        repaired_rows = (
            int(application.get("ohlc_geometry_repaired") or 0) if isinstance(application, dict) else 0
        )
        if repaired_rows:
            warnings_out.append(
                f"Repaired denoised OHLC bounds on {repaired_rows} row(s) before pattern detection."
            )
    except Exception as exc:
        warning = f"Denoise failed for pattern detection on {symbol} {timeframe}; raw prices were used."
        logger.warning(warning, exc_info=True)
        warnings_out.append(f"{warning} {exc}")
        df.attrs["pattern_denoise_failed"] = str(exc)


def _fetch_candles(
    symbol: str,
    timeframe: str,
    limit: int,
    denoise: Optional[Dict[str, Any]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Closed bars for candlestick patterns, with bars before the searched ones that the detectors need.
    ``attrs["warmup_bars"]`` counts these."""
    from ..services.data_service.candles import fetch_history_frame
    from ..services.data_service.query import _parse_fetch_datetime_arg

    since = None
    if start:
        since, error = _parse_fetch_datetime_arg(start, timeframe=timeframe)
        if error or since is None:
            return None, {"error": error or "Invalid start time."}
    try:
        df = fetch_history_frame(symbol, timeframe, limit + WARMUP_BARS, end=end)
    except (RuntimeError, ValueError) as exc:
        return None, {"error": str(exc)}
    warnings_out = list(df.attrs.get("warnings") or [])
    warmup = max(0, len(df) - limit)
    if since is not None:
        earlier = int((df["time"] < since.timestamp()).sum())
        if earlier < warmup:
            warnings_out.append(
                f"Only the last {limit} bars were searched, not all since {start}: lookback and last_n_bars limit them."
            )
        warmup = max(warmup, earlier)
    if warmup >= len(df):
        return None, {"error": f"No closed {timeframe} bars for {symbol} in the requested time range."}
    if denoise:
        _denoise_bars(df, denoise, symbol, timeframe, warnings_out)
    warnings_out += data_quality_warnings(
        df.iloc[warmup:], symbol=symbol, timeframe_seconds=float(TIMEFRAME_SECONDS[timeframe])
    )
    df.attrs.update(
        warnings=list(dict.fromkeys(warnings_out)),
        warmup_bars=warmup,
        timeframe=timeframe,
        price_digits=symbol_price_digits_optional(get_symbol_info_cached(symbol)),
    )
    return df, None


def _fetch_pattern_data(  # noqa: C901
    symbol: str,
    timeframe: str,
    limit: int,
    denoise: Optional[Dict[str, Any]] = None,
    gateway: Any = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    fetch_floor_bars: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Fetch and prepare OHLCV data for pattern detection.
    
    Returns (df, error_dict) where error_dict is None on success.
    """
    if timeframe not in TIMEFRAME_MAP:
        return None, {"error": invalid_timeframe_error(timeframe, TIMEFRAME_MAP)}

    mt5_gateway = gateway or create_mt5_gateway(
        adapter=mt5,
        ensure_connection_impl=ensure_mt5_connection_or_raise,
    )
    mt5_tf = TIMEFRAME_MAP[timeframe]
    _info = mt5_gateway.symbol_info(symbol)
    if _info is None:
        return None, {"error": f"Symbol '{symbol}' not found or is not available in MT5."}
    _was_visible = bool(_info.visible) if _info is not None else None
    selected_temporarily = False
    try:
        if _was_visible is False:
            if not mt5_gateway.symbol_select(symbol, True):
                return None, {"error": f"Symbol '{symbol}' is not visible and could not be selected in MT5."}
            selected_temporarily = True
    except Exception as exc:
        return None, {"error": f"Failed to enable symbol '{symbol}' in MT5: {exc}"}

    try:
        df, error = _fetch_pattern_data_after_select(
            symbol,
            timeframe,
            limit,
            denoise=denoise,
            mt5_gateway=mt5_gateway,
            mt5_tf=mt5_tf,
            start=start,
            end=end,
            fetch_floor_bars=fetch_floor_bars,
        )
        if df is not None:
            df.attrs["price_digits"] = symbol_price_digits_optional(_info)
        return df, error
    finally:
        if selected_temporarily:
            try:
                mt5_gateway.symbol_select(symbol, False)
            except Exception:
                pass


def _fetch_pattern_data_after_select(  # noqa: C901
    symbol: str,
    timeframe: str,
    limit: int,
    *,
    denoise: Optional[Dict[str, Any]],
    mt5_gateway: Any,
    mt5_tf: Any,
    start: Optional[str],
    end: Optional[str],
    fetch_floor_bars: Optional[int],
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    utc_now = datetime.now(timezone.utc)
    start_dt = _parse_start_datetime(start) if start else None
    if start and start_dt is None:
        return None, {"error": "Invalid start time."}
    end_dt = _parse_end_datetime(end) if end else None
    if end and end_dt is None:
        return None, {"error": "Invalid end time."}
    if start_dt is not None and end_dt is None:
        end_dt = utc_now.replace(tzinfo=None)
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        return None, {"error": "start must be before or equal to end."}
    default_fetch_floor = 5 if (start_dt is not None or end_dt is not None) else 100
    try:
        configured_fetch_floor = int(fetch_floor_bars) if fetch_floor_bars is not None else default_fetch_floor
    except Exception:
        configured_fetch_floor = default_fetch_floor
    count = max(max(1, configured_fetch_floor), int(limit) + 2)

    if start_dt is not None:
        rates = _mt5_copy_rates_range(symbol, mt5_tf, start_dt, end_dt)
    elif end_dt is not None:
        rates = _mt5_copy_rates_from(symbol, mt5_tf, end_dt, count)
    else:
        rates = _mt5_copy_rates_from(symbol, mt5_tf, utc_now, count)
    
    # Do not hard-fail a shorter but usable broker history. Detector minima
    # are reported as recommended_min_bars rather than a 100-bar fetch wall.
    minimum_bars = 5
    if start_dt is None and end_dt is None:
        minimum_bars = max(5, min(int(limit), 20))
    if rates is None or len(rates) < minimum_bars:
        return None, {"error": f"Failed to fetch sufficient bars for {symbol}"}
    
    df = pd.DataFrame(rates)
    if 'volume' not in df.columns and 'tick_volume' in df.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df['volume'] = df['tick_volume']

    warnings_out: List[str] = []
    try:
        df, quality_warnings = validate_and_clean_ohlcv_frame(df, epoch_col="time")
    except ValueError as exc:
        return None, {"error": str(exc)}
    if len(df) == 0:
        return None, {"error": f"No valid bars available for {symbol}"}
    warnings_out.extend(quality_warnings)

    # Drop bars that had not closed at the historical cutoff, then the live tail.
    from ..services.data_service.candles import _resolve_live_bar_reference_epoch
    from ..services.data_service.query import bar_completion_cutoff

    cutoff_epoch = closed_bar_cutoff_epoch(
        bar_completion_cutoff(end, end_dt) if end_dt else None, utc_now
    )
    if cutoff_epoch is not None:
        df = keep_bars_closed_at_or_before(df, timeframe, cutoff_epoch)
        if len(df) == 0:
            return None, {"error": f"No valid bars available for {symbol}"}
        drop_reference_epoch = cutoff_epoch
    else:
        drop_reference_epoch = _resolve_live_bar_reference_epoch(symbol, timeframe)
    if _should_drop_last_pattern_bar(
        df,
        timeframe,
        now_utc=utc_now,
        current_time_epoch=drop_reference_epoch,
    ):
        df = df.iloc[:-1].copy()
    
    if denoise:
        _denoise_bars(df, denoise, symbol, timeframe, warnings_out)

    # Trim to requested limit
    if len(df) > int(limit):
        df = df.iloc[-int(limit):].copy()
        if start:
            warnings_out.append(f"Only the last {limit} bars were searched, not all since {start}: lookback limits them.")

    # Freshness warning: flag when the most recent bar is unusually old.
    # Uses a generous threshold (7 days) to tolerate weekend/holiday closures.
    # Bounded historical queries are evaluated against their requested cutoff,
    # not live wall-clock freshness.
    tf_secs = float(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
    if tf_secs > 0 and len(df) > 0 and not start and not end:
        try:
            last_epoch = float(df["time"].iloc[-1])
            staleness = utc_now.timestamp() - last_epoch
            if staleness > 7 * 86400:
                warnings_out.append(
                    f"Data may be stale for {symbol} {timeframe}: "
                    f"latest bar is {staleness / 86400:.1f} days old."
                )
        except Exception:
            pass

    warnings_out.extend(
        data_quality_warnings(
            df,
            symbol=symbol,
            timeframe_seconds=float(TIMEFRAME_SECONDS.get(timeframe, 0) or 0),
        )
    )
    if warnings_out:
        df.attrs["warnings"] = list(warnings_out)
    df.attrs["timeframe"] = timeframe
    
    return df, None


def _resolve_elliott_scan_timeframes(cfg: _ElliottCfg) -> List[str]:
    raw_scan = getattr(cfg, "scan_timeframes", None)
    requested: List[str] = []
    if isinstance(raw_scan, str):
        requested = [part.strip().upper() for part in raw_scan.replace(";", ",").split(",") if part.strip()]
    elif isinstance(raw_scan, (list, tuple, set)):
        requested = [str(part).strip().upper() for part in raw_scan if str(part).strip()]

    try:
        max_scan = int(getattr(cfg, "max_scan_timeframes", 3))
    except Exception:
        max_scan = 3
    if max_scan < 1:
        max_scan = 3

    def _take(candidates: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for timeframe in candidates:
            if timeframe not in TIMEFRAME_MAP or timeframe in seen:
                continue
            seen.add(timeframe)
            out.append(timeframe)
            if len(out) >= max_scan:
                break
        return out

    if requested:
        # Unknown tokens are ignored. If none survive, return empty so the
        # caller can error instead of silently scanning M1/M2/M3.
        return _take(requested)

    defaults = [tf for tf in _DEFAULT_ELLIOTT_SCAN_TIMEFRAMES if tf in TIMEFRAME_MAP]
    return _take(defaults)


def _patterns_detect_deps() -> PatternsDetectDeps:
    return PatternsDetectDeps(
        fetch_pattern_data=_fetch_pattern_data,
        classic_cfg_cls=_ClassicCfg,
        elliott_cfg_cls=_ElliottCfg,
        fractal_cfg_cls=_FractalCfg,
        harmonic_cfg_cls=_HarmonicCfg,
        apply_config_to_obj=_apply_config_to_obj,
        select_classic_engines=_select_classic_engines,
        available_classic_engines=_available_classic_engines,
        run_classic_engine=_run_classic_engine,
        merge_classic_ensemble=_merge_classic_ensemble,
        format_elliott_patterns=_format_elliott_patterns,
        format_fractal_patterns=_format_fractal_patterns,
        format_harmonic_patterns=_format_harmonic_patterns,
        fetch_candles=_fetch_candles,
        format_candlestick_patterns=_format_candlestick_patterns,
        resolve_elliott_scan_timeframes=_resolve_elliott_scan_timeframes,
        validate_classic_config=_validate_classic_detector_config,
        validate_fractal_config=_validate_fractal_detector_config,
        validate_harmonic_config=_validate_harmonic_detector_config,
        compute_volume_profile_payload=compute_volume_profile_payload,
        annotate_level_confluence=annotate_level_confluence,
        format_time_minimal=_format_time_minimal,
        to_float_np=__to_float_np,
    )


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
    cfg: _ClassicCfg,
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
            f"{scale:g}": _format_chart_patterns(df, replace(cfg, swing_atr=cfg.swing_atr * scale), price)
            for scale in scales
        }
    except ValueError as exc:
        return [], str(exc)
    if len(found) == 1:
        return next(iter(found.values())), None
    merged = _merge_classic_ensemble(found, overlap_threshold=float(options.get("native_multiscale_overlap", 0.45)))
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
    cfg: _ClassicCfg,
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
        if s_idx is None or e_idx is None or e_idx < s_idx:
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
                "start_index": s_idx,
                "end_index": e_idx,
                "details": _round_value(_to_jsonable(details)),
            }
        )
    return out_list, None


def _run_classic_engine(
    engine: str,
    symbol: str,
    df: pd.DataFrame,
    cfg: _ClassicCfg,
    config: Optional[Dict[str, Any]],
    price: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Rows of one engine or why it has none. Distances run from the last close or a newer ``price``."""
    runner = _CLASSIC_ENGINE_REGISTRY.get(_normalize_engine_name(engine))
    if runner is None:
        return [], f"Unsupported classic engine: {engine}"
    return runner(symbol, df, cfg, config, price)


def _apply_config_to_obj(cfg: Any, config: Optional[Dict[str, Any]]) -> List[str]:
    """Apply config dict values to a config object's attributes.

    Returns keys that were not applied to the target object, including both
    unknown keys and keys whose values were invalid or could not be coerced.
    """

    if not isinstance(config, dict):
        return []
    invalid_keys: List[str] = []
    for k, v in config.items():
        if k.startswith("_") or not hasattr(cfg, k) or callable(getattr(cfg, k)):
            invalid_keys.append(str(k))
            continue
        current = getattr(cfg, k)
        try:
            # Handle list-like attrs from common CLI forms, e.g. "impulse,correction".
            if isinstance(current, list):
                if isinstance(v, str):
                    parsed = [p.strip() for p in v.replace(";", ",").split(",") if p.strip()]
                    setattr(cfg, k, parsed)
                elif isinstance(v, (list, tuple, set)):
                    setattr(cfg, k, [x for x in v])
                else:
                    setattr(cfg, k, [v])
            elif isinstance(current, bool):
                if isinstance(v, (float, int)) and v not in (0, 1):
                    raise ValueError
                coerced = parse_bool_like(v)
                if coerced is UNPARSED_BOOL:
                    invalid_keys.append(str(k))
                    continue
                setattr(cfg, k, bool(coerced))
            elif isinstance(current, int):
                setattr(cfg, k, exact_integer(v))
            elif isinstance(current, float):
                if isinstance(v, bool) or not np.isfinite(float(v)):
                    raise ValueError
                setattr(cfg, k, float(v))
            elif current is None:
                setattr(cfg, k, v)
            else:
                setattr(cfg, k, type(current)(v))
        except Exception:
            invalid_keys.append(str(k))
    deduped: List[str] = []
    for key in invalid_keys:
        if key not in deduped:
            deduped.append(key)
    return deduped


def _attach_pattern_usage_notice(result: Dict[str, Any]) -> None:
    if not isinstance(result, dict) or result.get("error"):
        return
    result.setdefault("is_signal", False)
    result.setdefault("usage", "information_only")


_LIVE_FRESHNESS_AGE_KEYS = (
    "data_age_seconds",
    "data_stale",
    "stale_after_seconds",
    "freshness",
    "stale_warning",
    "history_policy_ok",
    "freshness_age_metric",
    "freshness_policy_relaxed",
    "market_status",
    "market_status_reason",
    "market_status_source",
    "assumed_closure_start",
    "assumed_closure_end",
    "assumed_closure_seconds",
    "note",
)


def _strip_live_freshness_age(freshness: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(freshness)
    for key in _LIVE_FRESHNESS_AGE_KEYS:
        out.pop(key, None)
    if out.get("data_as_of"):
        out["freshness_basis"] = "historical_cutoff_last_completed_bar_close"
    return out


def _attach_pattern_observation_window(
    result: Dict[str, Any],
    request: "PatternsDetectRequest",
    freshness_by_timeframe: Dict[str, Dict[str, Any]],
) -> None:
    if not isinstance(result, dict) or result.get("error"):
        return
    if request.start not in (None, ""):
        result["requested_start"] = request.start
    if request.end not in (None, ""):
        result["requested_end"] = request.end
    first_opens = [
        freshness.get("first_bar_open")
        for freshness in freshness_by_timeframe.values()
        if isinstance(freshness, dict) and freshness.get("first_bar_open")
    ]
    last_opens = [
        freshness.get("last_bar_open")
        for freshness in freshness_by_timeframe.values()
        if isinstance(freshness, dict) and freshness.get("last_bar_open")
    ]
    if first_opens:
        result.setdefault("effective_start", min(str(value) for value in first_opens))
    if last_opens:
        last_bar_open = max(str(value) for value in last_opens)
        result.setdefault("last_bar_open", last_bar_open)
        result.setdefault("effective_end", last_bar_open)


def _record_pattern_observation(
    request: "PatternsDetectRequest",
    freshness_by_timeframe: Dict[str, Dict[str, Any]],
    timeframe: Any,
    last_bar_epoch: Any,
    first_bar_epoch: Any = None,
) -> None:
    freshness = completed_bar_freshness_fields(
        request.symbol,
        timeframe,
        last_bar_epoch,
        item="bar",
    )
    if not freshness:
        freshness = {}
    try:
        last_open = format_epoch_utc(float(last_bar_epoch))
    except Exception:
        last_open = None
    if last_open:
        freshness["last_bar_open"] = last_open
        try:
            freshness["last_bar_open_epoch"] = float(last_bar_epoch)
        except Exception:
            pass
    if first_bar_epoch is not None:
        try:
            first_open = format_epoch_utc(float(first_bar_epoch))
        except Exception:
            first_open = None
        if first_open:
            freshness["first_bar_open"] = first_open
    if request.start or request.end:
        freshness = _strip_live_freshness_age(freshness)
    if freshness:
        freshness_by_timeframe[str(timeframe).upper()] = freshness


def _track_pattern_data_deps(
    request: "PatternsDetectRequest",
    deps: "PatternsDetectDeps",
    freshness_by_timeframe: Dict[str, Dict[str, Any]],
    denoise_outcome: Optional[Dict[str, Any]] = None,
) -> "PatternsDetectDeps":
    def tracked(fetch: Callable[..., Any]) -> Callable[..., Any]:
        def _fetch(symbol: str, timeframe: str, *args: Any, **kwargs: Any) -> Any:
            frame, error = fetch(symbol, timeframe, *args, **kwargs)
            if not isinstance(frame, pd.DataFrame):
                return frame, error
            frame.attrs["timeframe"] = timeframe
            if denoise_outcome is not None:
                # The response echoes effective_denoise from the request, which is a
                # false claim when normalization raised and raw prices were used.
                failure = frame.attrs.get("pattern_denoise_failed")
                if failure:
                    denoise_outcome["failed"] = str(failure)
                effective_spec = frame.attrs.get("pattern_denoise_effective_spec")
                if isinstance(effective_spec, dict):
                    denoise_outcome.setdefault("spec", dict(effective_spec))
                    denoise_outcome["applied"] = True
            searched = frame.iloc[frame.attrs.get("warmup_bars", 0) :]
            if error is None and not searched.empty and "time" in searched:
                _record_pattern_observation(
                    request,
                    freshness_by_timeframe,
                    timeframe,
                    searched["time"].iloc[-1],
                    first_bar_epoch=searched["time"].iloc[0],
                )
            return frame, error

        return _fetch

    return replace(
        deps, fetch_pattern_data=tracked(deps.fetch_pattern_data), fetch_candles=tracked(deps.fetch_candles)
    )


def _attach_pattern_freshness_contract(
    result: Dict[str, Any],
    freshness_by_timeframe: Dict[str, Dict[str, Any]],
) -> None:
    available = {
        str(timeframe): dict(freshness)
        for timeframe, freshness in freshness_by_timeframe.items()
        if isinstance(freshness, dict) and freshness
    }
    if not available:
        return
    if len(available) == 1:
        freshness = next(iter(available.values()))
        # While the market is closed, both have a note
        notes = [note for note in (result.get("note"), freshness.get("note")) if note]
        result.update(freshness)
        if notes:
            result["note"] = " ".join(notes)
        return

    result["freshness_by_timeframe"] = available
    stale_count = sum(
        1 for freshness in available.values() if freshness.get("data_stale") is True
    )
    ages = [
        int(freshness["data_age_seconds"])
        for freshness in available.values()
        if freshness.get("data_age_seconds") is not None
    ]
    as_of_values = [
        (float(freshness["data_as_of_epoch"]), freshness.get("data_as_of"))
        for freshness in available.values()
        if freshness.get("data_as_of_epoch") is not None
    ]
    result["data_stale"] = stale_count > 0
    result["history_policy_ok"] = all(
        freshness.get("history_policy_ok") is True
        for freshness in available.values()
    )
    result["freshness_basis"] = "per_timeframe_last_completed_bar_close"
    if ages:
        result["data_age_seconds"] = max(ages)
    if as_of_values:
        _, result["data_as_of"] = min(as_of_values, key=lambda item: item[0])
        result["data_as_of_basis"] = "oldest_analyzed_timeframe_close"
    if stale_count:
        result["freshness"] = (
            f"stale, {stale_count}/{len(available)} analyzed timeframes outside policy"
        )
        result["stale_warning"] = (
            "At least one analyzed timeframe is outside the completed-bar "
            "freshness policy window."
        )
    else:
        result["freshness"] = (
            f"fresh, all {len(available)} analyzed timeframes within policy"
        )


@mcp.tool()
def patterns_detect(
    request: PatternsDetectRequest,
) -> Dict[str, Any]:
    """Detect chart patterns (candlestick, classic, harmonic, fractal, or Elliott Wave).

    They describe past prices. In our tests none of them told the next move better than a coin.
    
    **REQUIRED**: symbol parameter must be provided (e.g., "EURUSD", "BTCUSD")
    
    By default (mode="candlestick"), scans recent H1 candlestick patterns.
    Use `mode="all"` to run all pattern types across the default multi-timeframe
    set (`M30`, `H1`, `H4`, `D1`, `W1`).
    
    Parameters:
    -----------
    symbol : str (REQUIRED)
        Trading symbol to analyze (e.g., "EURUSD", "GBPUSD", "BTCUSD")
    
    timeframe : str, optional
        Chart timeframe: "M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"
        For `mode="all"`, when omitted, a default multi-timeframe set
        (`M30`, `H1`, `H4`, `D1`, `W1`) is scanned automatically.
        For `mode="elliott"`, when omitted, `H1`, `H4` and `D1` are scanned.
    
    mode : str, optional (default="candlestick")
        Pattern detection method:
        - "all": Comprehensive scan - candlestick + classic + harmonic + fractal + Elliott across
          multiple timeframes. Returns sectioned output.
        - "candlestick": Japanese candlestick patterns (Doji, Hammer, Engulfing, etc.)
        - "classic": Chart patterns (head and shoulders, triangles, flags, etc.) with the
          price that would complete them, target and invalidation
        - "harmonic": Fibonacci-ratio patterns (ABCD, Gartley, Bat, Butterfly, Crab, etc.)
        - "fractal": nearest unbroken fractal highs and lows (Bill Williams) as resistance
          and support, with their distance from the last close
        - "elliott": five-wave impulses and three-wave corrections with their
          start and end prices

    detail : str, optional (default="compact")
        Output verbosity:
        - "compact": the first `top_k` patterns, one short row each
        - "standard": the same rows as compact
        - "summary": the same rows as compact; for mode="all" only the number of patterns
        - "full": every pattern with its turning points
    
    lookback : int, optional (default=150)
        Maximum number of historical bars to analyze after applying any time window

    start/end : str, optional
        UTC-compatible analysis window. If only `end` is supplied, the most recent
        `lookback` bars ending at `end` are used.
    
    Candlestick Mode Parameters:
    ----------------------------
    robust_only : bool, optional (default=False)
        Search only well-known patterns of two bars or more, such as engulfing
        and morning star.
    
    whitelist : str, optional
        Candlestick mode only. Comma-separated list of specific candlestick
        patterns to detect (e.g., "doji,hammer,engulfing").
    
    top_k : int, optional (default=3)
        How many rows summary, compact and standard show. Full detail returns
        every row.

    last_n_bars : int, optional
        Candlestick mode only. Restrict detections to patterns that occur in the
        most recent N bars.
    
    Classic/Elliott Mode Parameters:
    ---------------------------------
    denoise : dict, optional
        Denoising configuration to smooth price data
    
    config : dict, optional
        Pattern-specific configuration parameters.
        Classic options:
        - swing_atr: smallest swing in average bar ranges (default 3)
        - native_multiscale: true to search swings of several sizes at once
        - native_scale_factors: factors of swing_atr for that (default [0.8, 1, 1.25])
        - scan_historical: true to list the patterns of the past, too, each with the
          bar at which it could first be seen (use with include_completed)
        Elliott options:
        - swing_atr: smallest wave in average bar ranges (default 3)
        - pattern_types: ["impulse", "correction"], max_pattern_span_bars
        - scan_timeframes: what to scan when no timeframe is given
        Elliott mode counts waves of one size on highs and lows. It names no
        waves inside waves, no current wave number and no next leg.
        Fractal options:
        - left_bars, right_bars: how many neighbours a high or low must top (default 2)
        - breakout_basis: "close" (default) or "high_low"
        - volume_profile: true to compare the levels with a volume profile
        Harmonic options:
        - pattern_types: list[str] (for example ["gartley", "bat", "crab", "abcd"])
        - swing_atr: smallest leg in average bar ranges (default 3)
        - ratio_tolerance: how far a ratio may be off (default 0.06)
        - stop_buffer_atr: room before a pattern is void (default 0.5)

    engine : str, optional
        Classic-mode engine selection: "native", "stock_pattern", or a
        comma-separated list when `ensemble=True` (for example
        "native,stock_pattern"). Omitted classic calls use "native".
        Supplying engine for another mode is an error.

    ensemble : bool, optional (default=False)
        For classic mode, merge the patterns that several engines found. `source_engines`
        names the engines behind each row.
    
    include_series : bool, optional (default=False)
        Include the price series data in the response
    
    series_time : str, optional (default="string")
        Time format for series data
    
    include_completed : bool, optional (default=False)
        Include chart patterns that have broken out and broken fractal levels.
        Candlestick mode always scans closed-bar detections; use
        `last_n_bars` to restrict their recency. Harmonic and Elliott modes
        always return both states.

    allow_partial : bool, optional (default=True)
        In `mode="all"`, retain usable detector/timeframe results after some
        requested items fail. Set false to return `success=false` for any
        incomplete scan while preserving the usable results and failure list.
    
    Returns:
    --------
    dict
        Pattern detection results including:
        - success: bool
        - symbol: str
        - timeframe: str
        - patterns: list of detected patterns with metadata
    
    Examples:
    ---------
    # Candlestick-only H1 scan (default)
    patterns_detect(symbol="EURUSD")

    # Comprehensive scan across all pattern types and default timeframes
    patterns_detect(symbol="EURUSD", mode="all")
    
    # Comprehensive scan on a single timeframe
    patterns_detect(symbol="EURUSD", mode="all", timeframe="H4")
    
    # Detect candlestick patterns only
    patterns_detect(symbol="EURUSD", mode="candlestick", timeframe="M15", last_n_bars=5)
    
    # Detect classic chart patterns
    patterns_detect(symbol="GBPUSD", mode="classic", lookback=500)

    # Detect fractal levels and breakouts
    patterns_detect(symbol="EURUSD", mode="fractal", timeframe="H1", config={"breakout_basis": "high_low"})

    # Detect Fibonacci harmonic patterns
    patterns_detect(symbol="EURUSD", mode="harmonic", timeframe="H1", lookback=500)

    # Detect Elliott Wave patterns
    patterns_detect(symbol="BTCUSD", mode="elliott", timeframe="H4", detail="full")
    """
    def _run() -> Dict[str, Any]:
        gateway = create_mt5_gateway(
            ensure_connection_impl=ensure_mt5_connection_or_raise,
        )
        connection_error = mt5_connection_error(gateway)
        if connection_error is not None:
            return connection_error
        resolved_symbol, symbol_input = resolve_public_symbol(
            request.symbol,
            gateway=gateway,
        )
        effective_request = request.model_copy(update={"symbol": resolved_symbol})
        freshness_by_timeframe: Dict[str, Dict[str, Any]] = {}
        denoise_outcome: Dict[str, Any] = {}
        deps = _track_pattern_data_deps(
            effective_request,
            _patterns_detect_deps(),
            freshness_by_timeframe,
            denoise_outcome,
        )
        result = run_patterns_detect(effective_request, deps)
        if isinstance(result, dict) and "error" not in result:
            result["symbol"] = resolved_symbol
            if symbol_input is not None:
                result["symbol_input"] = symbol_input
            _attach_pattern_freshness_contract(result, freshness_by_timeframe)
            _attach_pattern_observation_window(
                result, effective_request, freshness_by_timeframe
            )
            result.setdefault("timezone", "UTC")
            if request.denoise is not None:
                requested_denoise = (
                    request.denoise.model_dump(exclude_none=True)
                    if hasattr(request.denoise, "model_dump")
                    else dict(request.denoise)
                )
                denoise_failure = denoise_outcome.get("failed")
                if denoise_failure:
                    # Raw prices were analyzed, so claiming a causal denoise was
                    # applied would invert the truth for a machine consumer.
                    result["effective_denoise"] = None
                    result["requested_denoise"] = requested_denoise
                    result["denoise_applied"] = False
                    result["denoise_error"] = str(denoise_failure)
                    result["preprocessing_causality"] = "raw_prices"
                    result["denoise_lookahead_bias"] = False
                    causality = "raw_prices"
                else:
                    effective_denoise = (
                        denoise_outcome.get("spec") or requested_denoise
                    )
                    causality = str(effective_denoise.get("causality") or "causal")
                    result["effective_denoise"] = effective_denoise
                    result["denoise_applied"] = bool(
                        denoise_outcome.get("applied", True)
                    )
                    result["preprocessing_causality"] = causality
                    result["denoise_lookahead_bias"] = causality == "zero_phase"
                if causality == "zero_phase":
                    result.setdefault("warnings", []).append(
                        "Zero-phase denoising uses future bars within the requested window; "
                        "historical pattern values are retrospective and may repaint."
                    )
            _attach_pattern_usage_notice(result)
            result = attach_completed_bar_input_policy(result)
        return result

    return run_mt5_logged_operation(
        logger,
        operation="patterns_detect",
        symbol=request.symbol,
        timeframe=request.timeframe,
        mode=request.mode,
        detail=request.detail,
        func=_run,
    )

