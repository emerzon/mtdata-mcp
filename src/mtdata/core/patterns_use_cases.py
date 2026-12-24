from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..patterns.candlestick import select_patterns
from ..patterns.ensemble import classic_engine_config_error
from ..shared.constants import TIMEFRAME_SECONDS
from ..shared.error_envelope import build_error_payload
from ..shared.validators import unknown_mapping_keys_error
from ..utils.volume_profile import profile_level_rows
from .patterns_requests import PatternsDetectRequest
from .patterns_support import _config_bool, _config_float, _config_int, _pattern_series
from .patterns_waves import price_fields, wave_response, wave_section

_ALL_MODE_TIMEFRAMES = ("M30", "H1", "H4", "D1", "W1")
_ALL_MODE_SECTIONS = ("candlestick", "classic", "harmonic", "elliott", "fractal")


def _all_mode_failed_items(
    section_errors: Dict[str, Dict[str, str]],
) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for section in _ALL_MODE_SECTIONS:
        for timeframe, error in sorted(section_errors.get(section, {}).items()):
            items.append(
                {
                    "section": section,
                    "timeframe": str(timeframe),
                    "error": str(error),
                }
            )
    return items


def _apply_all_mode_partial_policy(
    payload: Dict[str, Any],
    *,
    allow_partial: bool,
) -> Dict[str, Any]:
    if not payload.get("partial_failure") or allow_partial:
        return payload
    return {
        **payload,
        "success": False,
        "error": (
            "Pattern scan was incomplete and allow_partial=false requires every "
            "detector/timeframe item to succeed."
        ),
        "error_code": "patterns_partial_failure",
    }


def _apply_classic_age_limit(cfg: Any, options: Dict[str, Any], timeframe: str) -> None:
    """The last event of a chart pattern may be 180 days old, or 30 to 400 bars, unless the caller chose a limit."""
    if "max_pattern_age_bars" not in options:
        cfg.max_pattern_age_bars = max(30, min(400, 180 * 86400 // TIMEFRAME_SECONDS[timeframe]))


def _search_limit_warnings(cfg: Any, lookback: int, frames: Iterable[Any]) -> List[str]:
    """Say so if chart patterns were searched in fewer bars than the caller asked for and there are."""
    if lookback <= cfg.max_bars or all(len(frame) < cfg.max_bars for frame in frames):
        return []
    return [f"Only the newest {cfg.max_bars} bars were searched for chart patterns: max_bars in config limits them."]


_ALL_MODE_SECTION_KEYS = ("classic", "elliott", "fractal", "harmonic", "candlestick")


def _section_config(
    config: Optional[Dict[str, Any]],
    section: str,
    *,
    extra_keys: Optional[set[str]] = None,
    detector: Any = None,
) -> Optional[Dict[str, Any]]:
    """Split a mode='all' config dict into per-detector settings.

    Un-namespaced keys still apply to every detector that has the field
    (back-compat). Nest under a section name to retune only one detector,
    e.g. ``{"harmonic": {"swing_atr": 4}}``.
    """
    if not isinstance(config, dict):
        return None
    namespaced = config.get(section)
    extra = extra_keys or set()
    shared: Dict[str, Any] = {}
    for key, value in config.items():
        if key in _ALL_MODE_SECTION_KEYS:
            continue
        if key in extra or (detector is not None and hasattr(detector, key)):
            shared[key] = value
    if isinstance(namespaced, dict):
        return {**shared, **namespaced}
    return shared or None


_CLASSIC_CONFIG_EXTRA_KEYS = {
    "native_multiscale",
    "native_scale_factors",
    "native_scales",
    "stock_bars_left",
    "stock_bars_right",
}
_FRACTAL_CONFIG_EXTRA_KEYS = {
    "volume_profile",
    "volume_profile_source",
    "volume_profile_tolerance_points",
    "volume_profile_max_tick_window_days",
    "volume_profile_max_ticks",
}
# Of 465 recent patterns on 13 markets a history of 60 bars still finds 14%, 100 bars half and 150 bars 70%
_MODE_RECOMMENDED_MIN_BARS = {
    "harmonic": 120,
    "elliott": 150,
}
_MODE_FETCH_FLOOR_BARS = {
    "classic": 100,
    "fractal": 100,
    "harmonic": 120,
    "elliott": 150,
    "all": 150,
}
def _unknown_config_keys_for_mode(mode: str, unknown_keys: List[str]) -> List[str]:
    mode_key = str(mode).strip().lower()
    if mode_key == "classic":
        return [key for key in unknown_keys if key not in _CLASSIC_CONFIG_EXTRA_KEYS]
    if mode_key == "fractal":
        return [key for key in unknown_keys if key not in _FRACTAL_CONFIG_EXTRA_KEYS]
    return list(unknown_keys)


def _attach_recommended_min_bars(resp: Dict[str, Any], mode: str, searched_bars: int) -> None:
    """Say so if the history is too short for patterns of four to six swings."""
    recommended = _MODE_RECOMMENDED_MIN_BARS[mode]
    if searched_bars < recommended:
        resp["recommended_min_bars"] = recommended
        resp["data_quality"] = {
            "status": "insufficient_history",
            "patterns_reliability": "limited",
            "note": f"{mode.capitalize()} patterns are long: half of the recent ones began about 80 bars ago or earlier. "
            "A short history misses many of them.",
        }


def _all_mode_invalid_config_keys(
    config: Optional[Dict[str, Any]],
    *,
    classic_cfg: Any,
    elliott_cfg: Any,
    fractal_cfg: Any,
    harmonic_cfg: Any,
    classic_invalid: List[str],
    elliott_invalid: List[str],
    fractal_invalid: List[str],
    harmonic_invalid: List[str],
) -> List[str]:
    if not isinstance(config, dict):
        return []

    known_keys = _CLASSIC_CONFIG_EXTRA_KEYS | _FRACTAL_CONFIG_EXTRA_KEYS
    for cfg in (classic_cfg, elliott_cfg, fractal_cfg, harmonic_cfg):
        try:
            known_keys.update(vars(cfg).keys())
        except Exception:
            continue

    classic_invalid_set = {str(key) for key in classic_invalid}
    elliott_invalid_set = {str(key) for key in elliott_invalid}
    fractal_invalid_set = {str(key) for key in fractal_invalid}
    harmonic_invalid_set = {str(key) for key in harmonic_invalid}
    invalid_by_section = {
        "classic": classic_invalid_set, "elliott": elliott_invalid_set,
        "fractal": fractal_invalid_set, "harmonic": harmonic_invalid_set,
    }

    section_cfgs = {
        "classic": classic_cfg,
        "elliott": elliott_cfg,
        "fractal": fractal_cfg,
        "harmonic": harmonic_cfg,
    }

    out: List[str] = []
    for key, value in config.items():
        key_str = str(key)
        if key_str in _CLASSIC_CONFIG_EXTRA_KEYS or key_str in _FRACTAL_CONFIG_EXTRA_KEYS:
            continue
        if key_str in _ALL_MODE_SECTION_KEYS:
            # A section name is the documented namespacing mechanism, not a
            # detector field. Validate what it contains against that detector
            # only; reporting the section name itself as unknown made
            # {"harmonic": {...}} fail the harmonic and fractal sections.
            section_cfg = section_cfgs.get(key_str)
            if section_cfg is None:
                continue
            if not isinstance(value, dict):
                out.append(f"{key_str}.config")
                continue
            section_extra = (
                _CLASSIC_CONFIG_EXTRA_KEYS
                if key_str == "classic"
                else _FRACTAL_CONFIG_EXTRA_KEYS
                if key_str == "fractal"
                else set()
            )
            for nested_key in value.keys():
                nested_str = str(nested_key)
                if nested_str in section_extra:
                    continue
                if not hasattr(section_cfg, nested_str) or nested_str in invalid_by_section[key_str]:
                    out.append(f"{key_str}.{nested_str}")
            continue
        if key_str not in known_keys:
            out.append(key_str)
            continue

        owners = [section for section, cfg in section_cfgs.items() if hasattr(cfg, key_str)]
        rejected = [section for section in owners if key_str in invalid_by_section[section]]
        if owners and len(rejected) == len(owners):
            out.append(key_str)
        else:
            out.extend(f"{section}.{key_str}" for section in rejected)

    return list(dict.fromkeys(out))


@dataclass(frozen=True)
class PatternsDetectDeps:
    fetch_pattern_data: Any
    classic_cfg_cls: Any
    elliott_cfg_cls: Any
    fractal_cfg_cls: Any
    harmonic_cfg_cls: Any
    apply_config_to_obj: Any
    select_classic_engines: Any
    available_classic_engines: Any
    run_classic_engine: Any
    merge_classic_ensemble: Any
    format_elliott_patterns: Any
    format_fractal_patterns: Any
    format_harmonic_patterns: Any
    fetch_candles: Any
    format_candlestick_patterns: Any
    resolve_elliott_scan_timeframes: Any
    validate_classic_config: Any
    validate_fractal_config: Any
    validate_harmonic_config: Any
    compute_volume_profile_payload: Any
    annotate_level_confluence: Any
    format_time_minimal: Any
    to_float_np: Any


def _search_candles(
    request: PatternsDetectRequest, deps: PatternsDetectDeps, timeframe: str, names: List[str]
) -> Tuple[Any, List[Dict[str, Any]]]:
    """The searched bars of one timeframe and their candlestick patterns."""
    limit = min(request.lookback, request.last_n_bars or request.lookback)
    frame, error = deps.fetch_candles(
        request.symbol, timeframe, limit, request.denoise, start=request.start, end=request.end
    )
    if error:
        raise ValueError(error["error"])
    first = frame.attrs["warmup_bars"]
    return frame.iloc[first:], deps.format_candlestick_patterns(frame, names, first)


def run_patterns_detect(  # noqa: C901
    request: PatternsDetectRequest,
    deps: PatternsDetectDeps,
) -> Dict[str, Any]:
    tf_norm: Optional[str] = (
        str(request.timeframe).strip().upper()
        if request.timeframe is not None
        else None
    )
    if not tf_norm:
        tf_norm = None

    mode_value = str(request.mode).strip().lower()
    detail_value = str(request.detail).strip().lower()
    if detail_value not in ("summary", "compact", "standard", "full"):
        return {
            "error": (
                "Invalid detail. Use 'summary', 'compact', 'standard', or 'full'."
            )
        }
    if request.whitelist and mode_value != "candlestick":
        return {"error": "whitelist applies only to mode='candlestick'."}
    if request.engine is not None and mode_value != "classic":
        return {
            "success": False,
            "error": "engine applies only to mode='classic'.",
            "error_code": "incompatible_parameters",
            "details": {
                "parameter": "engine",
                "received": request.engine,
                "mode": mode_value,
            },
            "valid_values": {
                "engine": list(deps.available_classic_engines()),
                "mode_with_engine": ["classic"],
            },
            "remediation": (
                "Remove engine for this mode, or set mode='classic' and choose "
                "a supported classic engine."
            ),
            "example": "--mode classic --engine native",
        }
    if request.ensemble and mode_value != "classic":
        return {"error": "ensemble applies only to mode='classic'."}
    if request.last_n_bars is not None and mode_value not in {"candlestick", "all"}:
        return {
            "error": "last_n_bars applies only to mode='candlestick' or mode='all'."
        }
    if request.robust_only and mode_value not in {"candlestick", "all"}:
        return build_error_payload(
            "robust_only applies only to mode='candlestick' or mode='all'.",
            code="incompatible_parameters",
            operation="patterns_detect",
            details={"parameter": "robust_only", "received": True, "mode": mode_value},
            remediation="Remove robust_only for this mode, or set mode='candlestick'.",
        )

    def _fetch_pattern_frame(
        timeframe: str,
        limit: int,
        *,
        fetch_floor_bars: Optional[int] = None,
    ) -> tuple[Any, Any]:
        fetch_kwargs: Dict[str, Any] = {}
        if request.start or request.end:
            fetch_kwargs["start"] = request.start
            fetch_kwargs["end"] = request.end
        if fetch_floor_bars is not None:
            fetch_kwargs["fetch_floor_bars"] = int(fetch_floor_bars)
        try:
            return deps.fetch_pattern_data(
                request.symbol,
                timeframe,
                limit,
                request.denoise,
                **fetch_kwargs,
            )
        except TypeError as exc:
            if "fetch_floor_bars" not in str(exc):
                raise
            fetch_kwargs.pop("fetch_floor_bars", None)
            return deps.fetch_pattern_data(
                request.symbol,
                timeframe,
                limit,
                request.denoise,
                **fetch_kwargs,
            )

    if mode_value == "candlestick":
        # Candlestick patterns have no settings
        config_error = unknown_mapping_keys_error(
            request.config or {}, (), subject="candlestick config", error_code="unknown_config_key",
        )
        if config_error is not None:
            return config_error
        names, unknown = select_patterns(request.whitelist, request.robust_only)
        if not names:
            return build_error_payload(
                f"No candlestick pattern matches whitelist '{request.whitelist}'"
                f"{' and robust_only' if request.robust_only else ''}.",
                code="unsupported_detector",
                operation="patterns_detect",
                valid_values={"whitelist": sorted(name.upper() for name in select_patterns(None, request.robust_only)[0])},
            )
        tf_single = tf_norm or "H1"
        try:
            searched, rows = _search_candles(request, deps, tf_single, names)
        except ValueError as exc:
            return {"error": str(exc)}
        resp = wave_response(request, {tf_single: (searched, rows)})
        if unknown:
            resp.setdefault("warnings", []).append(f"Unknown candlestick patterns were skipped: {', '.join(unknown)}.")
        return resp

    if mode_value == "classic":
        tf_single = tf_norm or "H1"
        cfg = deps.classic_cfg_cls()
        unknown_cfg = _unknown_config_keys_for_mode(
            mode_value,
            deps.apply_config_to_obj(cfg, request.config),
        )
        if unknown_cfg:
            return {"error": f"Invalid config key(s): {sorted(unknown_cfg)}"}
        if problems := deps.validate_classic_config(cfg):
            return build_error_payload(
                f"Invalid classic config: {problems[0]}", code="invalid_parameter", operation="patterns_detect"
            )
        options = request.config or {}
        if error := classic_engine_config_error(options):
            return build_error_payload(error, code="invalid_parameter", operation="patterns_detect")
        _apply_classic_age_limit(cfg, options, tf_single)
        engines, invalid_engines = deps.select_classic_engines(request.engine or "native", request.ensemble)
        if invalid_engines:
            return {
                "error": (
                    f"Invalid classic engine(s): {invalid_engines}. "
                    f"Valid options: {list(deps.available_classic_engines())}"
                )
            }
        df, err = _fetch_pattern_frame(
            tf_single, min(request.lookback, cfg.max_bars), fetch_floor_bars=_MODE_FETCH_FLOOR_BARS["classic"]
        )
        if err:
            return err
        per_engine: Dict[str, List[Dict[str, Any]]] = {}
        engine_errors: Dict[str, str] = {}
        for engine in engines:
            try:
                rows, error = deps.run_classic_engine(engine, request.symbol, df, cfg, options)
            except Exception as exc:
                rows, error = [], str(exc) or type(exc).__name__
            if error:
                engine_errors[engine] = error
            else:
                per_engine[engine] = rows
        if not per_engine:
            return build_error_payload(
                "; ".join(engine_errors.values() if len(engines) == 1 else map(": ".join, engine_errors.items())),
                code="pattern_engines_failed",
                operation="patterns_detect",
            )
        rows = deps.merge_classic_ensemble(per_engine) if len(engines) > 1 else per_engine[engines[0]]
        resp = wave_response(request, {tf_single: (df, rows)}, swing_atr=cfg.swing_atr)
        if limits := _search_limit_warnings(cfg, request.lookback, [df]):
            resp.setdefault("warnings", []).extend(limits)
        resp["engine"] = "ensemble" if len(engines) > 1 else engines[0]
        if len(engines) > 1:
            resp["engine_findings"] = [
                {"engine": engine, "n_patterns": len(found)} for engine, found in per_engine.items()
            ]
        if engine_errors:
            resp["engine_errors"] = engine_errors
            resp["partial_failure"] = True
        return resp

    if mode_value == "fractal":
        tf_single = tf_norm or "H1"
        cfg = deps.fractal_cfg_cls()
        unknown_cfg = _unknown_config_keys_for_mode(
            mode_value,
            deps.apply_config_to_obj(cfg, request.config),
        )
        if unknown_cfg:
            return {"error": f"Invalid config key(s): {sorted(unknown_cfg)}"}
        config_errors = deps.validate_fractal_config(cfg)
        if config_errors:
            return {"error": f"Invalid fractal config: {config_errors[0]}"}

        df, err = _fetch_pattern_frame(
            tf_single,
            request.lookback,
            fetch_floor_bars=_MODE_FETCH_FLOOR_BARS["fractal"],
        )
        if err:
            return err

        levels = deps.format_fractal_patterns(df, cfg)
        vp_payload = None
        if _config_bool(request.config, "volume_profile", False):
            vp_source = (
                str((request.config or {}).get("volume_profile_source") or "auto")
                .strip()
                .lower()
                if isinstance(request.config, dict)
                else "auto"
            )
            vp_payload = deps.compute_volume_profile_payload(
                symbol=request.symbol,
                start=request.start,
                end=request.end,
                source=vp_source,
                price_source="mid",
                volume_source="auto",
                bucket_count=80,
                max_buckets=120,
                value_area_pct=70.0,
                max_tick_window_days=_config_int(
                    request.config, "volume_profile_max_tick_window_days", 1
                ),
                max_ticks=_config_int(
                    request.config, "volume_profile_max_ticks", 50_000
                ),
                max_m1_bars=max(1, min(int(request.lookback) * 60, 50_000)),
                detail="compact",
                round_prices=False,
            )
            if not isinstance(vp_payload, dict):
                vp_payload = build_error_payload(
                    "Volume profile unavailable.", code="volume_profile_unavailable", operation="patterns_detect",
                )
            if vp_payload.get("success") is True and not vp_payload.get("error"):
                levels = deps.annotate_level_confluence(
                    levels,
                    profile_level_rows(vp_payload),
                    tolerance_points=_config_float(
                        request.config, "volume_profile_tolerance_points", 25.0
                    ),
                    price_point=vp_payload.get("price_point"),
                    price_key="level_price",
                )
        resp = wave_response(request, {tf_single: (df, levels)})
        if vp_payload is not None:
            resp["volume_profile"] = vp_payload
            visible = [row for row in levels if request.include_completed or row.get("status") != "broken"]
            comparisons = [(row.get("volume_profile_confluence") or {}).get("within_tolerance") for row in visible]
            resp["n_volume_profile_compared"] = sum(isinstance(value, bool) for value in comparisons)
            if (
                resp["n_volume_profile_compared"] == len(visible)
                and vp_payload.get("success") is True and not vp_payload.get("error")
            ):
                resp["n_volume_profile_confluences"] = sum(value is True for value in comparisons)
        return resp

    if mode_value == "harmonic":
        tf_single = tf_norm or "H1"
        cfg = deps.harmonic_cfg_cls()
        unknown_cfg = _unknown_config_keys_for_mode(
            mode_value,
            deps.apply_config_to_obj(cfg, request.config),
        )
        if unknown_cfg:
            return {"error": f"Invalid config key(s): {sorted(unknown_cfg)}"}
        config_errors = deps.validate_harmonic_config(cfg)
        if config_errors:
            return {"error": f"Invalid harmonic config: {config_errors[0]}"}

        df, err = _fetch_pattern_frame(
            tf_single,
            request.lookback,
            fetch_floor_bars=_MODE_FETCH_FLOOR_BARS["harmonic"],
        )
        if err:
            return err

        resp = wave_response(
            request, {tf_single: (df, deps.format_harmonic_patterns(df, cfg))}, swing_atr=cfg.swing_atr,
        )
        _attach_recommended_min_bars(resp, mode_value, len(df))
        return resp

    if mode_value == "elliott":
        cfg = deps.elliott_cfg_cls()
        unknown_cfg = _unknown_config_keys_for_mode(
            mode_value,
            deps.apply_config_to_obj(cfg, request.config),
        )
        if unknown_cfg:
            return {"error": f"Invalid config key(s): {sorted(unknown_cfg)}"}
        try:
            cfg.validate()
        except ValueError as exc:
            return {"error": f"Invalid Elliott config: {exc}"}

        if tf_norm:
            df, err = _fetch_pattern_frame(
                tf_norm, request.lookback, fetch_floor_bars=_MODE_FETCH_FLOOR_BARS["elliott"],
            )
            if err:
                return err
            resp = wave_response(
                request, {tf_norm: (df, deps.format_elliott_patterns(df, cfg))}, swing_atr=cfg.swing_atr,
            )
            _attach_recommended_min_bars(resp, mode_value, len(df))
            return resp

        scanned_timeframes = deps.resolve_elliott_scan_timeframes(cfg)
        if not scanned_timeframes:
            return {
                "error": (
                    "No valid Elliott scan_timeframes. "
                    "Use H1, H4, D1 (or other TIMEFRAME_MAP keys). "
                    "Omit scan_timeframes to use the H1/H4/D1 default."
                )
            }
        found: Dict[str, Any] = {}
        failed_timeframes: Dict[str, str] = {}
        for tf in scanned_timeframes:
            try:
                df, err = _fetch_pattern_frame(
                    tf, request.lookback, fetch_floor_bars=_MODE_FETCH_FLOOR_BARS["elliott"],
                )
                if err or df is None:
                    failed_timeframes[tf] = str((err or {}).get("error", "No candle data"))
                else:
                    found[tf] = (df, deps.format_elliott_patterns(df, cfg))
            except Exception as exc:
                failed_timeframes[tf] = str(exc) or type(exc).__name__
        if not found:
            return {
                **build_error_payload(
                    f"Elliott scan failed for {request.symbol} across all timeframes.",
                    code="patterns_all_timeframes_failed", operation="patterns_detect",
                ),
                "failed_timeframes": failed_timeframes,
            }
        resp = wave_response(
            request, found, swing_atr=cfg.swing_atr, scan=True, failed_timeframes=failed_timeframes,
        )
        _attach_recommended_min_bars(resp, mode_value, min(len(df) for df, _ in found.values()))
        return resp

    if mode_value == "all":
        timeframes = [tf_norm] if tf_norm else list(_ALL_MODE_TIMEFRAMES)

        candlesticks: List[Dict[str, Any]] = []
        frames: Dict[str, Any] = {}
        series_by_timeframe: Dict[str, Dict[str, Any]] = {}
        section_errors: Dict[str, Dict[str, str]] = {}

        classic_cfg = deps.classic_cfg_cls()
        elliott_cfg = deps.elliott_cfg_cls()
        fractal_cfg = deps.fractal_cfg_cls()
        harmonic_cfg = deps.harmonic_cfg_cls()

        classic_options = _section_config(
            request.config, "classic", extra_keys=_CLASSIC_CONFIG_EXTRA_KEYS, detector=classic_cfg,
        ) or {}
        elliott_options = _section_config(request.config, "elliott", detector=elliott_cfg) or {}
        fractal_options = _section_config(
            request.config, "fractal", extra_keys=_FRACTAL_CONFIG_EXTRA_KEYS, detector=fractal_cfg,
        ) or {}
        harmonic_options = _section_config(request.config, "harmonic", detector=harmonic_cfg)
        candle_options = (request.config or {}).get("candlestick", {})
        if not isinstance(candle_options, dict):
            section_errors["candlestick"] = {tf: "Invalid candlestick config." for tf in timeframes}
        elif candle_error := unknown_mapping_keys_error(candle_options, (), subject="candlestick config"):
            section_errors["candlestick"] = {tf: candle_error["error"] for tf in timeframes}

        all_unapplied_keys = _all_mode_invalid_config_keys(
            request.config,
            classic_cfg=classic_cfg,
            elliott_cfg=elliott_cfg,
            fractal_cfg=fractal_cfg,
            harmonic_cfg=harmonic_cfg,
            classic_invalid=deps.apply_config_to_obj(classic_cfg, classic_options),
            elliott_invalid=deps.apply_config_to_obj(elliott_cfg, elliott_options),
            fractal_invalid=deps.apply_config_to_obj(fractal_cfg, fractal_options),
            harmonic_invalid=deps.apply_config_to_obj(harmonic_cfg, harmonic_options),
        )
        if all_unapplied_keys:
            # Every detector that could have owned the key must report it.
            # Restricting this to fractal and harmonic let a misspelling fail
            # those two while classic and elliott ignored it silently.
            cfgs_by_section = {
                "classic": classic_cfg,
                "elliott": elliott_cfg,
                "fractal": fractal_cfg,
                "harmonic": harmonic_cfg,
            }
            all_known_keys: set[str] = set()
            for cfg in (classic_cfg, elliott_cfg, fractal_cfg, harmonic_cfg):
                try:
                    all_known_keys.update(str(key) for key in vars(cfg).keys())
                except Exception:
                    continue
            for section_name, section_cfg in cfgs_by_section.items():
                section_keys = [
                    key
                    for key in all_unapplied_keys
                    # A "section.field" key belongs only to that section.
                    if str(key).startswith(f"{section_name}.")
                    or (
                        "." not in str(key)
                        and (
                            hasattr(section_cfg, str(key))
                            or str(key) not in all_known_keys
                        )
                    )
                ]
                if section_keys:
                    msg = f"Invalid config key(s): {section_keys}"
                    section_errors[section_name] = {tf: msg for tf in timeframes}

        try:
            elliott_cfg.validate()
        except ValueError as exc:
            section_errors["elliott"] = {
                tf: f"Invalid Elliott config: {exc}" for tf in timeframes
            }

        classic_problems = [
            *deps.validate_classic_config(classic_cfg), *filter(None, [classic_engine_config_error(classic_options)]),
        ]
        if classic_problems and "classic" not in section_errors:
            section_errors["classic"] = {tf: f"Invalid classic config: {classic_problems[0]}" for tf in timeframes}

        fractal_config_errors = deps.validate_fractal_config(fractal_cfg)
        if fractal_config_errors:
            msg = f"Invalid fractal config: {fractal_config_errors[0]}"
            section_errors.setdefault("fractal", {})
            for tf in timeframes:
                section_errors["fractal"][tf] = msg

        harmonic_config_errors = deps.validate_harmonic_config(harmonic_cfg)
        if harmonic_config_errors:
            msg = f"Invalid harmonic config: {harmonic_config_errors[0]}"
            section_errors.setdefault("harmonic", {})
            for tf in timeframes:
                section_errors["harmonic"][tf] = msg

        for tf in timeframes:
            # ── Candlestick ──
            if tf not in section_errors.get("candlestick", {}):
                try:
                    _, rows = _search_candles(request, deps, tf, select_patterns(None, request.robust_only)[0])
                    candlesticks += [{"timeframe": tf, **row} for row in rows]
                except Exception as exc:
                    section_errors.setdefault("candlestick", {})[tf] = str(exc) or type(exc).__name__

            # ── Shared data fetch for classic + harmonic + elliott + fractal ──
            try:
                df, fetch_err = _fetch_pattern_frame(
                    tf, request.lookback, fetch_floor_bars=_MODE_FETCH_FLOOR_BARS["all"],
                )
            except Exception as exc:
                df, fetch_err = None, {"error": str(exc) or type(exc).__name__}
            if fetch_err or df is None:
                err_msg = str((fetch_err or {}).get("error", "data fetch failed"))
                for section in ("classic", "harmonic", "elliott", "fractal"):
                    section_errors.setdefault(section, {}).setdefault(tf, err_msg)
                continue

            frames[tf] = df
            if request.include_series:
                series_by_timeframe[tf] = _pattern_series(
                    df, request.series_time, to_float_np=deps.to_float_np, format_time=deps.format_time_minimal,
                )

        # The last daily or weekly close can be days old, so all distances run from the newest one
        price = price_fields(frames.values()) if frames else {}
        newest = price.get("current_price", 0.0)
        limit = None if detail_value == "full" else request.top_k
        sections: Dict[str, Dict[str, Any]] = {
            "candlestick": wave_section("candlestick", candlesticks, newest, limit=limit, include_completed=True)
        }

        def chart_patterns(timeframe: str, frame: Any) -> List[Dict[str, Any]]:
            _apply_classic_age_limit(classic_cfg, classic_options, timeframe)
            found, error = deps.run_classic_engine(
                "native", request.symbol, frame, classic_cfg, classic_options, price=newest
            )
            if error:
                raise ValueError(error)
            return found

        for section, rows_of in (
            ("classic", chart_patterns),
            ("harmonic", lambda _, frame: deps.format_harmonic_patterns(frame, harmonic_cfg, newest)),
            ("elliott", lambda _, frame: deps.format_elliott_patterns(frame, elliott_cfg)),
            ("fractal", lambda _, frame: deps.format_fractal_patterns(frame, fractal_cfg, newest)),
        ):
            rows = []
            for tf, df in frames.items():
                if tf in section_errors.get(section, {}):
                    continue
                try:
                    rows += [{"timeframe": tf, **row} for row in rows_of(tf, df)]
                except Exception as exc:
                    section_errors.setdefault(section, {})[tf] = str(exc)
            sections[section] = wave_section(
                section, rows, newest, limit=limit, include_completed=request.include_completed,
            )
        counts = {section: found["n_patterns"] for section, found in sections.items()}

        failed_items = _all_mode_failed_items(section_errors)
        requested_count = len(_ALL_MODE_SECTIONS) * len(timeframes)
        failed_count = len(failed_items)
        succeeded_count = requested_count - failed_count
        partial_failure = bool(failed_count and succeeded_count)

        if failed_count == requested_count:
            flat: Dict[str, str] = {}
            for section, tf_errs in section_errors.items():
                for tf_name, msg in tf_errs.items():
                    flat[f"{section}/{tf_name}"] = msg
            return {
                "success": False,
                "error": "No patterns detected across any mode or timeframe.",
                "error_code": "patterns_all_sections_failed",
                "details": flat,
                "errors": section_errors,
                "requested_count": requested_count,
                "succeeded_count": 0,
                "failed_count": failed_count,
                "failed_items": failed_items,
                "partial_failure": False,
                "allow_partial": bool(request.allow_partial),
            }

        resp: Dict[str, Any] = {
            "success": True,
            "symbol": request.symbol,
            "mode": "all",
            "timeframes": timeframes,
            **price,
            **({"section_counts": counts} if detail_value == "summary" else sections),
            "total_patterns": sum(counts.values()),
            "requested_count": requested_count,
            "succeeded_count": succeeded_count,
            "failed_count": failed_count,
            "failed_items": failed_items,
            "partial_failure": partial_failure,
            "allow_partial": bool(request.allow_partial),
        }
        if request.include_series and series_by_timeframe:
            resp["series_by_timeframe"] = series_by_timeframe

        warnings = [
            f"{tf}: {warning}" for tf, frame in frames.items() for warning in frame.attrs.get("warnings") or []
        ] + _search_limit_warnings(classic_cfg, request.lookback, frames.values())
        if warnings:
            resp["warnings"] = warnings
        if section_errors:
            resp["errors"] = section_errors
        return _apply_all_mode_partial_policy(resp, allow_partial=request.allow_partial)

    return {
        "error": (
            f"Unknown mode: {request.mode}. "
            "Use all, candlestick, classic, harmonic, fractal, or elliott."
        )
    }
