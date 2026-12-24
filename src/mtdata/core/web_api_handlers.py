"""Endpoint orchestration helpers for the Web API transport."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from mtdata.shared.output_contract import ensure_common_meta

from ..forecast.forecast_methods import get_forecast_methods_payload
from ..shared.constants import DEFAULT_ROW_LIMIT
from ..utils.coercion import UNPARSED_BOOL, parse_bool_like
from ..utils.denoise import DenoiseCausalityError, split_denoise_companion_params
from ..utils.denoise.parameters import require_filter_inputs
from ..utils.utils import parse_kv_or_json
from ._mcp_tools import shape_public_tool_output
from .data.requests import DATA_FETCH_CANDLES_DEFAULT_LIMIT, DataFetchCandlesRequest
from .data.use_cases import run_data_fetch_candles
from .mt5_gateway import create_mt5_gateway
from .tool_calling import resolve_sync_tool_result
from .web_api_errors import http_error, require_success

_MAX_DENOISE_PARAMS_CHARS = 4096


def _require_mt5_connection() -> None:
    create_mt5_gateway().ensure_connection()


def _history_denoise_bool(value: Any, *, field_name: str) -> bool:
    parsed = parse_bool_like(value)
    if parsed is UNPARSED_BOOL:
        raise ValueError(f"denoise_params.{field_name} must be a boolean value.")
    return bool(parsed)


def _history_denoise_choice(value: Any, *, field_name: str, allowed: set[str]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"denoise_params.{field_name} must be a string.")
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise ValueError(f"denoise_params.{field_name} must be one of: {', '.join(sorted(allowed))}.")
    return normalized


def _history_denoise_params_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("denoise_params.params must be a JSON object.")
    return dict(value)


def _history_denoise_columns(value: Any) -> List[str]:
    if isinstance(value, str):
        columns = [col.strip() for col in value.split(",") if col.strip()]
    elif isinstance(value, list):
        columns = []
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"denoise_params.columns[{index}] must be a string.")
            name = item.strip()
            if name:
                columns.append(name)
    else:
        raise ValueError("denoise_params.columns must be a string or list of strings.")
    if not columns:
        raise ValueError("denoise_params.columns must contain at least one column name.")
    return columns


def _apply_history_denoise_controls(
    spec_input: Dict[str, Any],
    controls: Dict[str, Any],
) -> None:
    if "suffix" in controls:
        spec_input["suffix"] = controls["suffix"]
    if "columns" in controls:
        spec_input["columns"] = _history_denoise_columns(controls["columns"])
    if "when" in controls:
        spec_input["when"] = _history_denoise_choice(
            controls["when"],
            field_name="when",
            allowed={"post_ti", "pre_ti"},
        )
    if "causality" in controls:
        spec_input["causality"] = _history_denoise_choice(
            controls["causality"],
            field_name="causality",
            allowed={"causal", "zero_phase"},
        )
    if "keep_original" in controls:
        spec_input["keep_original"] = _history_denoise_bool(
            controls["keep_original"],
            field_name="keep_original",
        )


def _history_denoise_spec(
    method: str, params: Optional[str], normalize_denoise_spec: Callable[..., Any]
) -> Optional[Dict[str, Any]]:
    """Read the filter of a history request. Raises ValueError with a text for the caller."""
    spec_input: Dict[str, Any] = {
        "method": method,
        "when": "post_ti",
        "columns": ["close"],
        "keep_original": True,
        "suffix": "_dn",
        "params": {},
    }
    if params:
        if len(params) > _MAX_DENOISE_PARAMS_CHARS:
            raise ValueError(f"denoise_params exceeds {_MAX_DENOISE_PARAMS_CHARS} characters.")
        stripped_params = params.strip()
        if stripped_params.startswith("["):
            raise ValueError("denoise_params must be a JSON object or key=value pairs.")
        payload = parse_kv_or_json(stripped_params)
        if not payload and not stripped_params.startswith("{"):
            raise ValueError("denoise_params must be a JSON object or key=value pairs.")
        nested = _history_denoise_params_dict(payload.pop("params", None))
        controls, flat = split_denoise_companion_params(payload)
        spec_input["params"] = {**flat, **nested}
        _apply_history_denoise_controls(spec_input, controls)
    denoise_spec = normalize_denoise_spec(spec_input, default_when="pre_ti")
    if denoise_spec:
        require_filter_inputs(method, denoise_spec.get("params") or {})
    return denoise_spec


def get_instruments_response(
    *,
    search: Optional[str],
    limit: Optional[int],
    symbols_list_tool: Any,
    call_tool_raw: Callable[[Any], Any],
) -> Dict[str, Any]:
    tool = call_tool_raw(symbols_list_tool)
    result = require_success(
        resolve_sync_tool_result(
            tool(
                search_term=search,
                limit=int(limit) if limit is not None else DEFAULT_ROW_LIMIT,
                detail="compact",
            )
        ),
        operation="get_instruments",
    )
    items = [
        {
            "symbol": row.get("symbol"),
            "group": row.get("group"),
            "description": row.get("description"),
        }
        for row in result.get("data", [])
        if isinstance(row, dict)
    ]
    return {
        "items": items,
        "count": len(items),
        "pagination": result.get("pagination"),
    }


def _compact_forecast_method_definition(method_def: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in (
        "method",
        "available",
        "requires",
        "category",
        "description",
        "supports_ci",
        "params",
    ):
        value = method_def.get(key)
        if value is not None:
            out[key] = value
    return out


def _require_internal_collection(
    data: Any,
    *,
    key: str,
    operation: str,
    error_code: str,
    label: str,
) -> List[Dict[str, Any]]:
    if isinstance(data, dict) and data.get("error"):
        raise http_error(data, operation=operation)
    rows = data.get(key) if isinstance(data, dict) else None
    if (
        not isinstance(data, dict)
        or not isinstance(rows, list)
        or any(not isinstance(row, dict) for row in rows)
        or data.get("success") is False
    ):
        raise http_error(
            f"Unexpected {label} payload.",
            status=500,
            code=error_code,
            operation=operation,
            details={"required_collection": key},
        )
    return rows


def get_methods_response(
    *,
    get_methods_impl: Callable[[], Any],
    detail: str = "compact",
) -> Dict[str, Any]:
    data = get_methods_impl()
    _require_internal_collection(
        data,
        key="methods",
        operation="get_methods",
        error_code="forecast_methods_payload_invalid",
        label="forecast methods",
    )
    payload = get_forecast_methods_payload(method_data=data)
    methods_payload = _require_internal_collection(
        payload,
        key="methods",
        operation="get_methods",
        error_code="forecast_methods_payload_invalid",
        label="forecast methods",
    )
    out = dict(payload)
    if detail == "compact":
        out["methods"] = [
            _compact_forecast_method_definition(method_def)
            for method_def in methods_payload
        ]
    out.pop("detail", None)
    out["detail_level"] = detail
    return out


def get_models_response(
    *,
    get_models_impl: Callable[..., Any],
    method: Optional[str],
    detail: str = "compact",
) -> Dict[str, Any]:
    data = get_models_impl(method=method, detail=detail)
    models = _require_internal_collection(
        data,
        key="models",
        operation="get_models",
        error_code="forecast_models_payload_invalid",
        label="forecast models",
    )
    out = dict(data)
    out.pop("detail", None)
    out["detail_level"] = detail
    out["count"] = len(models)
    return out


def get_vol_methods_response(*, get_vol_methods: Callable[[], Any]) -> Dict[str, Any]:
    data = get_vol_methods()
    _require_internal_collection(
        data,
        key="methods",
        operation="get_volatility_methods",
        error_code="volatility_methods_payload_invalid",
        label="volatility methods",
    )
    return data


def get_denoise_methods_response(*, get_denoise_methods: Callable[[], Any]) -> Dict[str, Any]:
    data = get_denoise_methods()
    _require_internal_collection(
        data,
        key="methods",
        operation="get_denoise_methods",
        error_code="denoise_methods_payload_invalid",
        label="denoise methods",
    )
    return data


def get_dimred_methods_response(*, list_dimred_methods: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    base = list_dimred_methods()
    return {
        "methods": [
            {
                "method": name,
                "available": bool(info.get("available")),
                "description": info.get("description"),
                "params": list(info.get("params") or []),
            }
            for name, info in base.items()
        ]
    }


def get_wavelets_response() -> Dict[str, Any]:
    try:
        import pywt  # type: ignore
    except Exception:
        return {"available": False, "families": [], "wavelets": [], "by_family": {}}
    try:
        families = list(pywt.families())  # type: ignore[attr-defined]
    except Exception:
        families = []
    # PyWavelets ignores kind= when a family is specified. Intersect family
    # listings with the global discrete catalog used by both denoisers.
    try:
        discrete = list(pywt.wavelist(kind="discrete"))
    except Exception:
        discrete = None
    by_family: Dict[str, List[str]] = {}
    for family in families:
        try:
            names = list(pywt.wavelist(family))
        except Exception:
            try:
                names = list(pywt.wavelist(family, kind="discrete"))
            except Exception:
                continue
        if discrete is not None:
            names = [name for name in names if name in discrete]
        else:
            verified = []
            for name in names:
                try:
                    pywt.Wavelet(name)
                except (TypeError, ValueError):
                    continue
                verified.append(name)
            names = verified
        if names:
            by_family[family] = names
    flat = discrete if discrete is not None else list(dict.fromkeys(name for names in by_family.values() for name in names))
    return {"available": bool(flat), "families": list(by_family), "wavelets": flat, "by_family": by_family}


def get_history_response(  # noqa: C901
    *,
    symbol: str,
    timeframe: str,
    limit: Optional[int],
    start: Optional[str],
    end: Optional[str],
    ohlcv: Optional[str],
    include_spread: bool,
    include_incomplete: bool,
    allow_stale: bool,
    indicators: Optional[str],
    timestamp_format: str,
    detail: str,
    denoise_method: Optional[str],
    denoise_params: Optional[str],
    fetch_candles_impl: Callable[..., Any],
    get_denoise_methods: Callable[[], Any],
    normalize_denoise_spec: Callable[..., Any],
    gateway: Any,
    mt5_config: Any,
) -> Dict[str, Any]:
    denoise_method_val = denoise_method.strip().lower() if isinstance(denoise_method, str) else None
    denoise_params_val = denoise_params if isinstance(denoise_params, str) else None

    denoise_spec: Optional[Dict[str, Any]] = None
    if denoise_method_val:
        meta = get_denoise_methods()
        if isinstance(meta, dict):
            methods = {method.get("method"): method for method in (meta.get("methods") or [])}
            method_meta = methods.get(denoise_method_val)
            if not method_meta or not bool(method_meta.get("available", True)):
                req = method_meta.get("requires") if method_meta else ""
                suffix = f"Requires {req}" if req else ""
                raise http_error(
                    f"Denoise method '{denoise_method_val}' is not available. {suffix}".strip(),
                    code="denoise_method_unavailable",
                    operation="get_history",
                )
        try:
            denoise_spec = _history_denoise_spec(denoise_method_val, denoise_params_val, normalize_denoise_spec)
        except DenoiseCausalityError as exc:
            raise http_error(
                (
                    f"Denoise method '{exc.method}' requires explicit zero-phase "
                    "opt-in because it uses future bars."
                ),
                code="denoise_non_causal_requires_opt_in",
                operation="get_history",
                details={
                    "method": exc.method,
                    "required_causality": "zero_phase",
                    "uses_future_bars": True,
                    "remediation": (
                        "Pass denoise_params causality=zero_phase for retrospective "
                        "chart analysis, or choose a causal denoise method."
                    ),
                },
            ) from exc
        except ValueError as exc:
            raise http_error(exc, code="denoise_params_invalid", operation="get_history") from exc

    request_values: Dict[str, Any] = {
        "symbol": symbol,
        "timeframe": timeframe,
        "start": start,
        "end": end,
        "ohlcv": ohlcv,
        "include_spread": include_spread,
        "indicators": indicators,
        "denoise": denoise_spec,
        "include_incomplete": include_incomplete,
        "allow_stale": allow_stale,
        "timestamp_format": timestamp_format,
        "detail": detail,
    }
    # The Web API deliberately keeps a small default page for every history
    # query. Passing it explicitly prevents the core tool's omitted-limit
    # bounded-range contract from expanding an HTTP request to its safety cap.
    request_values["limit"] = (
        DATA_FETCH_CANDLES_DEFAULT_LIMIT if limit is None else limit
    )
    request = DataFetchCandlesRequest(**request_values)
    _require_mt5_connection()
    result = require_success(
        run_data_fetch_candles(
            request,
            gateway=gateway,
            fetch_candles_impl=fetch_candles_impl,
        ),
        operation="get_history",
    )

    payload = ensure_common_meta(
        result,
        tool_name="data_fetch_candles",
        mt5_config=mt5_config,
    )
    shape_detail = detail
    if shape_detail != "full":
        meta = payload.get("meta")
        if isinstance(meta, dict):
            runtime = meta.get("runtime")
            timezone_meta = runtime.get("timezone") if isinstance(runtime, dict) else None
            server_meta = timezone_meta.get("server") if isinstance(timezone_meta, dict) else None
            if isinstance(server_meta, dict) and server_meta.get("offset_seconds") is not None:
                payload["server_utc_offset_seconds"] = server_meta["offset_seconds"]
            if isinstance(server_meta, dict) and server_meta.get("tz"):
                payload["server_timezone"] = server_meta["tz"]
    shaped = shape_public_tool_output(
        payload,
        detail=shape_detail,
        tool_name="data_fetch_candles",
    )
    if shape_detail != "full" and isinstance(shaped, dict):
        # The chart endpoint has a small, stable DTO of its own.  These fields
        # drive rendering and paging in the Web UI; they are not restored to
        # generic MCP/CLI candle output.
        rows = shaped.get("data")
        if isinstance(rows, list):
            shaped["count"] = len(rows)
        for key in (
            "data_as_of",
            "data_as_of_basis",
            "indicator_columns",
            "indicators_spec",
            "timestamp_format",
        ):
            value = payload.get(key)
            if value not in (None, "", [], {}):
                shaped[key] = value
        forming_status = payload.get("forming_candle_status")
        if forming_status not in (None, ""):
            shaped["forming_candle_status"] = forming_status
    return shaped


def get_pivots_response(
    *,
    symbol: str,
    timeframe: str,
    method: str,
    detail: str,
    pivot_tool: Any,
    call_tool_raw: Callable[[Any], Any],
) -> Dict[str, Any]:
    tool = call_tool_raw(pivot_tool)
    method_key = str(method).lower().strip()
    result = require_success(
        resolve_sync_tool_result(
            tool(
                symbol=symbol,
                timeframe=timeframe,
                method=method_key,
                detail=detail,
            )
        ),
        operation="get_pivots",
    )

    levels = []
    for row in result.get("levels") or []:
        # Compact rows hold one price, the table of the other detail levels one per method.
        value = row.get("price", row.get(method_key))
        if value is not None:
            levels.append({"level": str(row.get("level")), "value": float(value)})
    if not levels:
        raise http_error(
            f"No pivot levels for method {method}",
            code="pivot_levels_missing",
            operation="get_pivots",
        )
    payload = dict(result)
    payload.update({
        "levels": levels,
        "period": result.get("period"),
        "symbol": result.get("symbol", symbol),
        "timeframe": result.get("timeframe", timeframe),
        "method": method_key,
    })
    return shape_public_tool_output(
        payload,
        detail=detail,
        tool_name="pivot_compute_points",
    )


def get_support_resistance_response(
    *,
    symbol: str,
    timeframe: str,
    lookback: int,
    tolerance_pct: Optional[float],
    min_touches: int,
    max_levels: int,
    max_distance_pct: Optional[float],
    detail: str,
    support_resistance_tool: Any,
    call_tool_raw: Callable[[Any], Any],
) -> Dict[str, Any]:
    tool = call_tool_raw(support_resistance_tool)
    result = require_success(
        resolve_sync_tool_result(tool(
            symbol=symbol,
            timeframe=timeframe,
            lookback=lookback,
            tolerance_pct=tolerance_pct,
            min_touches=min_touches,
            max_levels=max_levels,
            max_distance_pct=max_distance_pct,
            detail=detail,
        )),
        operation="get_support_resistance",
    )
    if not any(result.get(key) for key in ("supports", "resistances", "ranges")):
        raise http_error(
            "No support/resistance levels detected",
            code="support_resistance_levels_missing",
            operation="get_support_resistance",
        )
    return result


def get_tick_response(
    *,
    symbol: str,
    detail: str,
    market_ticker_tool: Any,
    call_tool_raw: Callable[[Any], Any],
) -> Dict[str, Any]:
    tool = call_tool_raw(market_ticker_tool)
    result = require_success(resolve_sync_tool_result(tool(symbol=symbol, detail=detail)), operation="get_tick")
    shaped = shape_public_tool_output(
        result,
        detail=detail,
        tool_name="market_ticker",
    )
    if detail != "full" and isinstance(shaped, dict):
        # The tick endpoint feeds chart cursors, so retain its single display
        # timestamp without restoring generic quote telemetry.
        for key in ("time", "time_epoch"):
            if result.get(key) not in (None, ""):
                shaped[key] = result[key]
    return shaped
