"""Shared FastMCP tool wrapping and registry helpers."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from functools import wraps as _wraps
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Union,
    get_args,
    get_origin,
)

import anyio
from mcp.server.fastmcp import Context
from mcp.server.lowlevel.server import request_ctx
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from mtdata.shared.error_envelope import (
    build_error_payload,
    log_transport_exception,
    normalize_error_payload,
)
from mtdata.shared.execution_logging import infer_result_success
from mtdata.shared.output_contract import (
    OutputContractState,
    apply_output_verbosity,
    attach_success_guidance,
    resolve_output_contract,
)
from mtdata.shared.request_context import (
    CallAbandoned,
    begin_client_call,
    ensure_request_id_scope,
)
from mtdata.shared.validators import validation_problems

from ..shared.annotations import get_runtime_annotations, get_runtime_signature
from ..shared.feature_flags import (
    MARKET_DEPTH_FETCH_ENV,
    MARKET_DEPTH_FETCH_FEATURE,
    feature_enabled,
)
from ..shared.tool_categories import tool_catalog_category
from ..shared.tool_policy import MUTATING_TOOLS, WAITING_TOOLS
from ..utils.coercion import UNPARSED_BOOL, coerce_scalar, parse_bool_like
from ..utils.minimal_output import format_result_minimal
from .output_profiles import apply_public_output_profile
from .output_serialization import dumps_json, sanitize_json
from .tool_texts import as_arguments

_ORIG_TOOL_DECORATOR: Any = None
_REGISTRY_UNSET = object()
_TOOL_CATALOG_SCHEMA_VERSION = "1.0"
_PROGRESS_SECONDS = 10.0
# Not every client says that it has given up on a wait. Threads of their own keep such waits from holding up the other
# tools, trade_close among them.
_MOST_WAITS = 16
_WAIT_THREADS = ThreadPoolExecutor(_MOST_WAITS, thread_name_prefix="mtdata-wait")
_running_waits: set[asyncio.Future] = set()
TOOLS_SETTING = "MTDATA_MCP_TOOLS"
# Tools that the running MCP server does not offer, each with the setting that adds it.
TOOLS_LEFT_OUT: Dict[str, str] = {}
logger = logging.getLogger(__name__)


@dataclass
class _ToolRegistration:
    function: Any = _REGISTRY_UNSET
    tool_object: Any = _REGISTRY_UNSET


_TOOL_METADATA_REGISTRY: Dict[str, _ToolRegistration] = {}


def get_mcp_registry(mcp: Any) -> Optional[Dict[str, Any]]:
    """Return the MCP tool registry if available."""
    for attr in ("tools", "_tools", "registry", "tool_registry", "_tool_registry"):
        reg = getattr(mcp, attr, None)
        if reg and hasattr(reg, "items"):
            return reg
    return None


def _project_tool_registry(field: str) -> Dict[str, Any]:
    projected: Dict[str, Any] = {}
    for name, entry in _TOOL_METADATA_REGISTRY.items():
        if not _is_public_tool_name(name):
            continue
        value = getattr(entry, field, _REGISTRY_UNSET)
        if value is not _REGISTRY_UNSET:
            projected[name] = value
    return projected


def _replace_dict_contents(target: Dict[str, Any], data: Dict[str, Any]) -> None:
    dict.clear(target)
    dict.update(target, data)


def _sync_tool_registry_views() -> None:
    _replace_dict_contents(_TOOL_REGISTRY, _project_tool_registry("function"))
    _replace_dict_contents(_TOOL_OBJECT_REGISTRY, _project_tool_registry("tool_object"))


def _is_public_tool_name(name: Any) -> bool:
    key = str(name or "").strip()
    return bool(key) and not key.startswith("_")


def _upsert_tool_registration(
    name: Any,
    *,
    function: Any = _REGISTRY_UNSET,
    tool_object: Any = _REGISTRY_UNSET,
) -> None:
    key = str(name)
    if not _is_public_tool_name(key):
        return
    entry = _TOOL_METADATA_REGISTRY.get(key)
    if entry is None:
        entry = _ToolRegistration()
        _TOOL_METADATA_REGISTRY[key] = entry
    if function is not _REGISTRY_UNSET:
        entry.function = function
    if tool_object is not _REGISTRY_UNSET:
        entry.tool_object = tool_object
    _sync_tool_registry_views()


def _remove_tool_registration_field(name: Any, field: str, default: Any = _REGISTRY_UNSET) -> Any:
    key = str(name)
    entry = _TOOL_METADATA_REGISTRY.get(key)
    if entry is None:
        if default is _REGISTRY_UNSET:
            raise KeyError(key)
        return default

    value = getattr(entry, field, _REGISTRY_UNSET)
    if value is _REGISTRY_UNSET:
        if default is _REGISTRY_UNSET:
            raise KeyError(key)
        return default

    setattr(entry, field, _REGISTRY_UNSET)
    if entry.function is _REGISTRY_UNSET and entry.tool_object is _REGISTRY_UNSET:
        _TOOL_METADATA_REGISTRY.pop(key, None)
    _sync_tool_registry_views()
    return value


def _clear_tool_registration_field(field: str) -> None:
    if not _TOOL_METADATA_REGISTRY:
        _sync_tool_registry_views()
        return

    for key, entry in list(_TOOL_METADATA_REGISTRY.items()):
        setattr(entry, field, _REGISTRY_UNSET)
        if entry.function is _REGISTRY_UNSET and entry.tool_object is _REGISTRY_UNSET:
            _TOOL_METADATA_REGISTRY.pop(key, None)
    _sync_tool_registry_views()


class _ToolRegistryView(dict):
    def __init__(self, field: str) -> None:
        super().__init__()
        self._field = field

    def __setitem__(self, key: Any, value: Any) -> None:
        _upsert_tool_registration(key, **{self._field: value})

    def __delitem__(self, key: Any) -> None:
        _remove_tool_registration_field(key, self._field)

    def pop(self, key: Any, default: Any = _REGISTRY_UNSET) -> Any:
        return _remove_tool_registration_field(key, self._field, default)

    def clear(self) -> None:
        _clear_tool_registration_field(self._field)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        existing = dict.get(self, key, _REGISTRY_UNSET)
        if existing is not _REGISTRY_UNSET:
            return existing
        _upsert_tool_registration(key, **{self._field: default})
        return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        merged = dict(*args, **kwargs)
        if not merged:
            return
        for key, value in merged.items():
            entry = _TOOL_METADATA_REGISTRY.get(str(key))
            if entry is None:
                entry = _ToolRegistration()
                _TOOL_METADATA_REGISTRY[str(key)] = entry
            setattr(entry, self._field, value)
        _sync_tool_registry_views()

    def popitem(self) -> tuple[Any, Any]:
        key, value = dict.popitem(self)
        entry = _TOOL_METADATA_REGISTRY.get(str(key))
        if entry is not None:
            setattr(entry, self._field, _REGISTRY_UNSET)
            if entry.function is _REGISTRY_UNSET and entry.tool_object is _REGISTRY_UNSET:
                _TOOL_METADATA_REGISTRY.pop(str(key), None)
        _sync_tool_registry_views()
        return key, value


_TOOL_REGISTRY: Dict[str, Any] = _ToolRegistryView("function")
_TOOL_OBJECT_REGISTRY: Dict[str, Any] = _ToolRegistryView("tool_object")


def _tool_catalog_description(func: Any) -> str:
    target = getattr(func, "__wrapped__", func)
    doc = inspect.getdoc(target) or inspect.getdoc(func) or ""
    for line in doc.splitlines():
        text = line.strip()
        if text:
            return text
    return ""


def _tool_catalog_parameters(func: Any) -> Dict[str, str]:
    target = getattr(func, "__wrapped__", func)
    try:
        signature = get_runtime_signature(target)
    except Exception:
        return {}
    params = list(signature.parameters.values())
    if len(params) == 1:
        annotation = params[0].annotation
        try:
            if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
                return {
                    name: "required" if field.is_required() else "optional"
                    for name, field in annotation.model_fields.items()
                }
        except Exception as exc:
            logger.exception(
                "Failed to attach MCP signature for tool %s: %s",
                getattr(func, "__name__", "tool"),
                exc,
            )
    out: Dict[str, str] = {}
    for param in params:
        if param.name.startswith("__"):
            continue
        out[param.name] = "required" if param.default is inspect._empty else "optional"
    return out


def _market_depth_fetch_catalog_state() -> Dict[str, Any]:
    enabled = feature_enabled(MARKET_DEPTH_FETCH_FEATURE)
    out: Dict[str, Any] = {
        "enabled": enabled,
        "enable_env": MARKET_DEPTH_FETCH_ENV,
    }
    if not enabled:
        out.update(
            {
                "status": "disabled",
                "why_disabled": "Requires broker Level 2/DOM support and is off by default.",
                "recommended_alternative": "market_ticker",
            }
        )
    return out


TOOL_CATALOG_DETAIL_MODES = frozenset({"compact", "standard", "full"})


def _normalize_catalog_detail(detail: str, *, default: str = "compact") -> str:
    requested = str(detail or default).strip().lower()
    return requested if requested in TOOL_CATALOG_DETAIL_MODES else default


def _build_registered_catalog_row(name: str, func: Any, *, detail_mode: str) -> Dict[str, Any]:
    from mtdata.shared.output_contract import related_tools_for

    from .schema_attach import get_public_tool_schema

    row: Dict[str, Any] = {
        "name": name,
        "category": tool_catalog_category(name),
        "description": _tool_catalog_description(func),
    }
    related = related_tools_for(name)
    if related:
        row["related_tools"] = related
    if name == "market_depth_fetch":
        row.update(_market_depth_fetch_catalog_state())
    if detail_mode == "standard":
        row["parameters"] = _tool_catalog_parameters(func)
    if detail_mode == "full":
        row["schema_version"] = _TOOL_CATALOG_SCHEMA_VERSION
        row["input_schema"] = get_public_tool_schema(name)
        row["module"] = str(getattr(func, "__module__", "") or "")
    return row


def registered_tool_catalog_entry(name: str, *, detail: str = "compact") -> Optional[Dict[str, Any]]:
    """Return one generated catalog row, or None when the tool is unknown."""
    key = str(name or "").strip()
    if not key or not _is_public_tool_name(key):
        return None
    detail_mode = _normalize_catalog_detail(detail)
    entry = _TOOL_METADATA_REGISTRY.get(key)
    if entry is not None and entry.function is not _REGISTRY_UNSET:
        return _build_registered_catalog_row(key, entry.function, detail_mode=detail_mode)
    return None


def registered_tool_catalog(*, detail: str = "compact") -> Dict[str, Any]:
    """Return a generated catalog of registered mtdata tools."""
    detail_mode = _normalize_catalog_detail(detail)
    tools = []
    categories: Dict[str, List[str]] = {}
    for name in sorted(_TOOL_METADATA_REGISTRY):
        if not _is_public_tool_name(name):
            continue
        entry = _TOOL_METADATA_REGISTRY[name]
        func = entry.function
        if func is _REGISTRY_UNSET:
            continue
        row = _build_registered_catalog_row(name, func, detail_mode=detail_mode)
        categories.setdefault(str(row.get("category") or "other"), []).append(name)
        tools.append(row)
    return {
        "success": True,
        "schema_version": _TOOL_CATALOG_SCHEMA_VERSION,
        "parameter_schema": {
            "available_in_detail": "full",
            "format": "JSON Schema Draft 2020-12",
        },
        "detail": detail_mode,
        "count": len(tools),
        "categories": categories,
        "tools": tools,
    }


def _unwrap_optional_annotation(annotation: Any) -> tuple[Any, bool]:
    if isinstance(annotation, str):
        cleaned = annotation.strip()
        scalar_map: dict[str, type] = {
            "bool": bool,
            "builtins.bool": bool,
            "int": int,
            "builtins.int": int,
            "float": float,
            "builtins.float": float,
        }

        if "|" in cleaned:
            parts = [p.strip() for p in cleaned.split("|") if p.strip()]
            if any(p in ("None", "NoneType") for p in parts):
                non_none = [p for p in parts if p not in ("None", "NoneType")]
                if len(non_none) == 1:
                    mapped = scalar_map.get(non_none[0])
                    if mapped is not None:
                        return mapped, True

        for prefix in ("Optional[", "typing.Optional["):
            if cleaned.startswith(prefix) and cleaned.endswith("]"):
                inner = cleaned[len(prefix) : -1].strip()
                mapped = scalar_map.get(inner)
                if mapped is not None:
                    return mapped, True

        for prefix in ("Union[", "typing.Union["):
            if cleaned.startswith(prefix) and cleaned.endswith("]"):
                inner = cleaned[len(prefix) : -1]
                parts = [p.strip() for p in inner.split(",") if p.strip()]
                if any(p in ("None", "NoneType") for p in parts):
                    non_none = [p for p in parts if p not in ("None", "NoneType")]
                    if len(non_none) == 1:
                        mapped = scalar_map.get(non_none[0])
                        if mapped is not None:
                            return mapped, True

        mapped = scalar_map.get(cleaned)
        if mapped is not None:
            return mapped, False
        return annotation, False

    origin = get_origin(annotation)
    if origin in (Union, getattr(types, "UnionType", None)):
        args = get_args(annotation)
        if len(args) == 2 and type(None) in args:
            other = args[0] if args[1] is type(None) else args[1]
            return other, True
    return annotation, False


def _coerce_bool(value: Any, *, allow_none: bool, name: str) -> Any:
    parsed = parse_bool_like(value, allow_none=allow_none)
    if parsed is UNPARSED_BOOL:
        raise ValueError(f"Invalid value for '{name}': expected boolean, got {value!r}")
    return parsed


def _coerce_int(value: Any, *, allow_none: bool, name: str) -> Any:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"Invalid value for '{name}': expected integer, got {value!r}")
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Invalid value for '{name}': expected integer, got {value!r}")
        if value.is_integer():
            return int(value)
        raise ValueError(f"Invalid value for '{name}': expected integer, got {value!r}")
    if isinstance(value, str):
        s = value.strip()
        if s.lower() in ("none", "null"):
            if allow_none:
                return None
            raise ValueError(f"Invalid value for '{name}': expected integer, got {value!r}")
        coerced = coerce_scalar(s)
        if isinstance(coerced, int) and not isinstance(coerced, bool):
            return coerced
        if isinstance(coerced, float) and math.isfinite(coerced) and coerced.is_integer():
            return int(coerced)
    raise ValueError(f"Invalid value for '{name}': expected integer, got {value!r}")


def _coerce_float(value: Any, *, allow_none: bool, name: str) -> Any:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"Invalid value for '{name}': expected number, got {value!r}")
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        out = float(value)
        if not math.isfinite(out):
            raise ValueError(f"Invalid value for '{name}': expected number, got {value!r}")
        return out
    if isinstance(value, str):
        s = value.strip()
        if s.lower() in ("none", "null"):
            if allow_none:
                return None
            raise ValueError(f"Invalid value for '{name}': expected number, got {value!r}")
        coerced = coerce_scalar(s)
        if isinstance(coerced, (int, float)) and not isinstance(coerced, bool):
            out = float(coerced)
            if not math.isfinite(out):
                raise ValueError(f"Invalid value for '{name}': expected number, got {value!r}")
            return out
    raise ValueError(f"Invalid value for '{name}': expected number, got {value!r}")


def _get_pydantic_model_fields(model_type: Any) -> Dict[str, Any]:
    if not isinstance(model_type, type):
        return {}
    try:
        if not issubclass(model_type, BaseModel):
            return {}
    except TypeError:
        return {}

    model_fields = getattr(model_type, "model_fields", None)
    if isinstance(model_fields, dict):
        return model_fields
    return {}


def _coerce_kwargs_for_callable(func: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce common scalar string inputs (from MCP clients) based on annotations."""
    try:
        sig = get_runtime_signature(func)
    except Exception:
        return kwargs
    for param_name, param in sig.parameters.items():
        ann = param.annotation
        if ann is inspect._empty or param_name in kwargs:
            continue
        base_ann, allow_none = _unwrap_optional_annotation(ann)
        if not (isinstance(base_ann, type) and issubclass(base_ann, BaseModel)):
            continue
        try:
            model_fields = _get_pydantic_model_fields(base_ann)
            field_names = set(model_fields.keys())
        except Exception:
            field_names = set()
        if not field_names:
            continue
        payload = {key: kwargs.pop(key) for key in list(kwargs.keys()) if key in field_names}
        if not payload and allow_none:
            continue
        if not payload and param.default is not inspect._empty:
            continue
        kwargs[param_name] = base_ann.model_validate(payload)
    for param_name, param in sig.parameters.items():
        if param_name not in kwargs:
            continue
        ann = param.annotation
        if ann is inspect._empty:
            continue
        base_ann, allow_none = _unwrap_optional_annotation(ann)
        if base_ann is bool:
            kwargs[param_name] = _coerce_bool(kwargs.get(param_name), allow_none=allow_none, name=param_name)
        elif base_ann is int:
            kwargs[param_name] = _coerce_int(kwargs.get(param_name), allow_none=allow_none, name=param_name)
        elif base_ann is float:
            kwargs[param_name] = _coerce_float(kwargs.get(param_name), allow_none=allow_none, name=param_name)
        elif isinstance(base_ann, type) and issubclass(base_ann, BaseModel):
            value = kwargs.get(param_name)
            if value is None and allow_none:
                continue
            if isinstance(value, base_ann):
                continue
            if isinstance(value, dict):
                kwargs[param_name] = base_ann.model_validate(value)
    return kwargs


def request_model_of(func: Any) -> Optional[type[BaseModel]]:
    """Return the model that is the only parameter of a tool, if it has one."""
    try:
        params = list(get_runtime_signature(func).parameters.values())
    except Exception:
        return None
    if len(params) != 1:
        return None
    base_ann, _ = _unwrap_optional_annotation(params[0].annotation)
    return base_ann if isinstance(base_ann, type) and issubclass(base_ann, BaseModel) else None


def _request_model_signature_fields(func: Any) -> List[inspect.Parameter]:
    """Flatten a single request-model parameter into top-level keyword params."""
    model_fields = _get_pydantic_model_fields(request_model_of(func))
    if model_fields:
        flattened: List[inspect.Parameter] = []
        for field_name, field in model_fields.items():
            annotation = inspect._empty
            rebuild_annotation = getattr(field, "rebuild_annotation", None)
            if callable(rebuild_annotation):
                try:
                    annotation = rebuild_annotation()
                except Exception:
                    annotation = inspect._empty
            if annotation is inspect._empty:
                annotation = getattr(field, "annotation", inspect._empty)
            # rebuild_annotation retains validators and constraints, but omits
            # field documentation needed by the flattened FastMCP schema.
            if field.description is not None or field.examples is not None:
                annotation = Annotated[
                    annotation,
                    Field(description=field.description, examples=field.examples),
                ]
            is_required = bool(getattr(field, "is_required", lambda: False)())
            default = inspect._empty if is_required else _signature_default_for_model_field(field)
            flattened.append(
                inspect.Parameter(
                    field_name,
                    kind=inspect.Parameter.KEYWORD_ONLY,
                    default=default,
                    annotation=annotation,
                )
            )
        return flattened

    return []


def _signature_default_for_model_field(field: Any) -> Any:
    factory = getattr(field, "default_factory", None)
    if callable(factory):
        try:
            return factory()
        except Exception:
            return None
    default = getattr(field, "default", inspect._empty)
    if default is inspect._empty:
        return None
    if type(default).__name__ == "PydanticUndefinedType":
        return None
    return default


def _normalize_exposed_annotation(annotation: Any) -> Any:
    """Keep rich typing metadata for FastMCP schema generation when possible."""
    if annotation is inspect._empty:
        return object
    # Unresolved string annotations are safer to downcast than to expose
    # directly to FastMCP/Pydantic.
    if isinstance(annotation, str):
        return object
    return annotation


def _append_public_output_params(params: List[inspect.Parameter]) -> List[inspect.Parameter]:
    names = {param.name for param in params}
    out = list(params)
    if "json" not in names:
        out.append(
            inspect.Parameter(
                "json",
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=False,
                annotation=bool,
            )
        )
    if "output_fields" not in names:
        out.append(
            inspect.Parameter(
                "output_fields",
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=None,
                annotation=Union[str, List[str], None],
            )
        )
    return out


_FIELD_SELECTION_META_KEYS = frozenset(
    {
        "success",
        "error",
        "error_code",
        "request_id",
        "symbol",
        "symbols",
        "timeframe",
        "detail",
        "count",
        "total",
        "truncated",
        "pagination",
        "warnings",
        "partial_failure",
        "failed_sections",
        "section_errors",
        "history_window_truncated",
        "history_window_limit_days",
        "history_window_floor",
        "effective_start",
        "as_of",
        "quote_as_of",
        "time",
        "data_as_of",
        "data_stale",
        "freshness",
        "freshness_state",
        "usable_for_live_trading",
        "dry_run",
        "no_action",
        "no_action_reason",
        "would_send_order",
        "would_send_orders",
        "would_cancel_pending_order",
        "order_sent",
        "preview_ok",
        "validation_passed",
        "actionability",
        "source",
    }
)

_ERROR_FIELD_SELECTION_META_KEYS = frozenset(
    {
        "operation",
        "remediation",
        "related_tools",
        "valid_values",
        "example",
        "documentation",
        "details",
    }
)

# Empty collections cannot reveal their row shape at runtime. Keep the stable
# public row paths here so projection can distinguish an empty result from a
# misspelled path. Nonempty pages still resolve against the actual payload.
_DECLARED_OUTPUT_PATHS = {
    "data_fetch_candles": frozenset(
        f"data.{field}" for field in (
            "time", "open", "high", "low", "close", "tick_volume", "real_volume",
            "volume", "spread", "spread_points", "spread_available", "broker_session_date", "bar_state",
        )
    ),
    "data_fetch_ticks": frozenset(
        f"data.{field}" for field in (
            "time", "time_epoch", "bid", "ask", "last", "volume", "volume_real",
            "flags", "flags_decoded", "spread", "spread_points", "spread_pips", "spread_pct",
            "mid", "quote_type", "quote_update_type", "bid_changed", "ask_changed",
            "spread_valid", "spread_basis", "spread_sample_eligible", "tick_gap_ms",
        )
    ),
    "symbols_list": frozenset(
        f"data.{field}" for field in (
            "symbol", "description", "group", "category", "match_reason", "currency_base",
            "currency_base_reported", "currency_base_inferred", "currency_base_source",
            "currency_base_inference_source", "currency_base_warning", "currency_match_basis",
            "currency_profit", "digits", "spread_is_floating", "session_type", "in_marketwatch",
        )
    ),
    "symbols_list.groups": frozenset(
        f"data.{field}" for field in ("group", "symbol_count", "visible_count", "sample_symbols")
    ),
    "market_scan": frozenset(
        f"data.{field}" for field in (
            "symbol", "group", "description", "asset_class", "time", "timeframe", "bar_close",
            "bar_stale", "bar_age_seconds", "bar_age_hours", "bar_freshness", "bar_market_status",
            "bid", "ask", "mid", "close", "previous_close", "price_basis", "price_currency",
            "rsi", "tick_volume", "gap_pct", "price_change_pct", "live_price_change_pct",
            "sma_value", "sma_distance_pct", "spread_pips", "spread_pct", "spread_quality",
            "spread_valid", "quote_as_of", "quote_usable_for_live_trading", "quote_stale",
            "quote_age_seconds", "quote_time", "quote_freshness_reason", "quote_source_state",
            "quote_timestamp_in_future", "quote_timestamp_skew_seconds", "quote_timestamp_warning",
            "quote_timestamp_ahead_of_wall_clock", "direction_divergence",
        )
    ),
    "trade_get_open": frozenset(
        f"items.{field}"
        for field in (
            "ticket",
            "symbol",
            "time",
            "side",
            "volume",
            "entry_price",
            "sl",
            "tp",
            "price_current",
            "swap",
            "profit",
            "comment",
            "magic",
            "usable_for_live_trading",
        )
    ),
    "trade_get_pending": frozenset(
        f"items.{field}"
        for field in (
            "ticket",
            "symbol",
            "time",
            "expiration",
            "side",
            "order_type",
            "volume",
            "trigger_price",
            "stop_limit_price",
            "sl",
            "tp",
            "price_current",
            "comment",
            "magic",
        )
    ),
    "trade_history": frozenset(
        f"items.{field}"
        for field in (
            "fill_time",
            "placed_time",
            "done_time",
            "ticket",
            "deal_ticket",
            "order_ticket",
            "position_ticket",
            "symbol",
            "magic",
            "fill_side",
            "deal_effect",
            "position_side",
            "position_action",
            "order_type",
            "state",
            "volume",
            "volume_initial",
            "volume_current",
            "price",
            "price_open",
            "price_stoplimit",
            "price_current",
            "sl",
            "tp",
            "profit",
            "commission",
            "swap",
            "fee",
            "comment",
            "comment_truncated",
            "exit_trigger",
            "exit_trigger_price",
            "timestamp_anomaly",
            "original_fill_time",
            "fill_time_future_seconds",
        )
    ),
}


def _normalize_output_fields(value: Any) -> tuple[str, ...]:
    """Split a selection into names. Blank ones count as not given, as clients send them for what they leave out."""
    if value in (None, False, ""):
        return ()
    if isinstance(value, str):
        raw_items = value.replace(";", ",").split(",")
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_items = list(value)
    else:
        raw_items = [value]
    fields: list[str] = []
    for item in raw_items:
        field = str(item or "").strip()
        if field and field not in fields:
            fields.append(field)
    return tuple(fields)


_QUOTE_PRICE_KEYS = frozenset({
    "bid", "ask", "last", "mid", "spread", "spread_pct", "spread_points", "spread_pips", "price",
})
_QUOTE_CONTEXT_KEYS = frozenset({
    "symbol", "time", "as_of", "quote_as_of", "quote_age_seconds", "quote_freshness_reason",
    "quote_source_state", "quote_usable_for_live_trading", "usable_for_live_trading",
    "data_stale", "freshness", "freshness_state", "spread_quality", "quote_stale",
    "tick_age_seconds", "tick_time", "quote_time", "quote_freshness", "trade_mode",
    "quote_timestamp_warning", "quote_timestamp_skew_seconds", "quote_timestamp_in_future",
    "quote_timestamp_ahead_of_wall_clock", "quote_warning", "spread_valid", "warnings",
    "quote_usable_for_live_trading_basis", "usable_for_live_trading_basis",
})


def _projected_member(value: dict, key: str, filtered: Any) -> dict:
    out = {key: filtered}
    if f"{key}_exact" in value:
        out.update((k, value[k]) for k in (f"{key}_exact", "identifier_encoding") if k in value)
    if key in _QUOTE_PRICE_KEYS and (
        key in {"bid", "ask", "mid"} or "bid" in value or "ask" in value or "quote_as_of" in value
    ):
        out.update((k, v) for k, v in value.items() if k in _QUOTE_CONTEXT_KEYS)
    return out


def _filter_output_path(
    value: Any,
    path: tuple[str, ...],
    *,
    declared_paths: frozenset[str] = frozenset(),
    prefix: tuple[str, ...] = (),
) -> tuple[Any, bool]:
    if not path:
        return value, True
    if isinstance(value, dict):
        if (whole := ".".join(path)) in value:  # Some names have a dot of their own.
            return _projected_member(value, whole, value[whole]), True
        key = path[0]
        if key not in value:
            return {}, False
        filtered, matched = _filter_output_path(
            value[key],
            path[1:],
            declared_paths=declared_paths,
            prefix=(*prefix, key),
        )
        return (_projected_member(value, key, filtered), True) if matched else ({}, False)
    if isinstance(value, list):
        if not value and ".".join((*prefix, *path)) in declared_paths:
            return [], True
        items = []
        matched_any = False
        for item in value:
            filtered, matched = _filter_output_path(
                item,
                path,
                declared_paths=declared_paths,
                prefix=prefix,
            )
            if matched:
                items.append(filtered)
                matched_any = True
            else:
                items.append({} if isinstance(item, dict) else item)
        return items, matched_any
    return value, False


def _merge_output_field_selection(left: Any, right: Any) -> Any:
    if isinstance(left, dict) and isinstance(right, dict):
        out = dict(left)
        for key, value in right.items():
            out[key] = (
                _merge_output_field_selection(out[key], value)
                if key in out
                else value
            )
        return out
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [
            _merge_output_field_selection(a, b)
            for a, b in zip(left, right)
        ]
    return right


def _row_collection_names(value: Dict[str, Any]) -> list[str]:
    names: list[str] = []
    row_key = value.get("row_key")
    if isinstance(row_key, str) and isinstance(value.get(row_key), list):
        names.append(row_key)
    for name in ("row_keys",):
        extra = value.get(name)
        if isinstance(extra, list):
            for item in extra:
                if isinstance(item, str) and item not in names and isinstance(
                    value.get(item), list
                ):
                    names.append(item)
    for name in ("data", "items", "deals", "orders"):
        if name not in names and isinstance(value.get(name), list):
            names.append(name)
    return names


def _project_row_collection_field(
    value: Dict[str, Any],
    field: str,
    *,
    declared_paths: frozenset[str] = frozenset(),
) -> tuple[Dict[str, Any], bool]:
    for name in _row_collection_names(value):
        rows = value.get(name)
        if not isinstance(rows, list):
            continue
        if not rows and f"{name}.{field}" in declared_paths:
            return {name: []}, True
        if not any(isinstance(row, dict) and field in row for row in rows):
            continue
        projected = []
        for row in rows:
            if isinstance(row, dict) and field in row:
                projected.append(_projected_member(row, field, row[field]))
            elif isinstance(row, dict):
                projected.append({})
            else:
                projected.append(row)
        return {name: projected}, True
    return {}, False


def _project_forecast_alias_field(
    value: Dict[str, Any],
    field: str,
) -> tuple[Dict[str, Any], bool]:
    """Resolve canonical forecast arrays from compact forecast rows."""
    rows = value.get("forecast")
    if not isinstance(rows, list) or not rows:
        return {}, False
    aliases = {
        "forecast_time": ("time",),
        "forecast_return": ("return",),
        "lower_price": ("lower_price",),
        "upper_price": ("upper_price",),
        "lower_return": ("lower_return",),
        "upper_return": ("upper_return",),
    }
    candidates = aliases.get(field)
    if field == "forecast_price":
        quantity = str(value.get("quantity") or "").strip().lower()
        if quantity == "volatility":
            return {}, False
        candidates = ("price",) if quantity == "return" else ("price", "value")
    if candidates is None:
        return {}, False
    projected: list[Any] = []
    matched = False
    for row in rows:
        if not isinstance(row, dict):
            projected.append(None)
            continue
        row_value = None
        for candidate in candidates:
            if candidate in row:
                row_value = row[candidate]
                matched = True
                break
        projected.append(row_value)
    return ({field: projected}, True) if matched else ({}, False)


def _projection_safety_fields(value: dict) -> dict:
    """Capture outcome flags before selecting payload fields."""
    out = {}
    if any(value.get(k) for k in ("partial_failure", "failed_count", "failed_items", "missing_symbols")):
        for key in ("partial_failure", "failed_items", "failed_symbols", "evaluation_failures",
                    "missing_symbols", "requested_count", "succeeded_count", "failed_count",
                    "ranking_complete"):
            if key in value:
                out[key] = value[key]
    for parent in (value, value.get("idea")):
        if not isinstance(parent, dict):
            continue
        flags = {}
        if "preview_ok" in parent:
            flags["preview_ok"] = parent["preview_ok"]
        preview = parent.get("preview")
        if isinstance(preview, dict) and "preview_ok" in preview:
            flags["preview"] = {"preview_ok": preview["preview_ok"]}
        if parent is value:
            out.update(flags)
        elif flags:
            out["idea"] = flags
    return out


def _resolve_output_field(
    value: Dict[str, Any],
    field: str,
    declared_paths: frozenset[str],
) -> tuple[Any, bool]:
    if "." in field:
        return _filter_output_path(value, tuple(field.split(".")), declared_paths=declared_paths)
    if field in value:
        return _projected_member(value, field, value[field]), True
    filtered, matched = _project_forecast_alias_field(value, field)
    if matched:
        return filtered, True
    return _project_row_collection_field(value, field, declared_paths=declared_paths)


def _select_output_fields(
    value: Any,
    fields: Any,
    *,
    tool_name: str = "",
    fuller_forms: Optional[Callable[[], List[Dict[str, Any]]]] = None,
) -> Any:
    """Keep the requested fields, and what is needed to judge them.

    A field that ``value`` lacks comes from the first of the ``fuller_forms`` of the answer that has it.
    """
    requested = _normalize_output_fields(fields)
    if not requested or not isinstance(value, dict):
        return value
    has_changed_something = tool_name in MUTATING_TOOLS and value.get("dry_run") is not True
    preserved_keys = _FIELD_SELECTION_META_KEYS
    if isinstance(value.get("data"), list) and not value["data"]:
        preserved_keys = preserved_keys | {"empty", "empty_reason"}
    if value.get("success") is False or bool(value.get("error")):
        preserved_keys = preserved_keys | _ERROR_FIELD_SELECTION_META_KEYS
    requested_projection_roots = {
        field.split(".", 1)[0]
        for field in requested
        if "." in field
    }
    selected = {
        key: subvalue
        for key, subvalue in value.items()
        if key in preserved_keys and key not in requested_projection_roots
    }
    selected.update(_projection_safety_fields(value))
    contract = str(tool_name or "").strip().lower()
    if contract == "symbols_list" and value.get("list_mode") == "groups":
        contract = "symbols_list.groups"
    declared_paths = _DECLARED_OUTPUT_PATHS.get(contract, frozenset())
    if contract == "data_fetch_candles" and not value.get("data"):
        columns = value.get("indicator_columns")
        if isinstance(columns, list):
            declared_paths = declared_paths.union(f"data.{col}" for col in columns if isinstance(col, str))
    forms = [value]
    unresolved: list[str] = []
    resolved_count = 0
    for requested_field in requested:
        filtered, matched = _resolve_output_field(value, requested_field, declared_paths)
        # These are missing from an answer without an error.
        if not matched and requested_field not in {"error", "error_code", "remediation", "documentation"}:
            if fuller_forms and len(forms) == 1:
                forms += fuller_forms()
            for form in forms[1:]:
                filtered, matched = _resolve_output_field(form, requested_field, declared_paths)
                if matched:
                    # The answer itself says already whether its quote can be used.
                    if requested_field in _QUOTE_PRICE_KEYS and requested_field in form:
                        filtered = {requested_field: form[requested_field]}
                    break
            else:
                unresolved.append(requested_field)
                continue
        resolved_count += 1
        selected = _merge_output_field_selection(selected, filtered)
    # Optional error-envelope fields may be absent on success. Other missing
    # paths are surfaced so projection typos cannot silently discard data.
    existing = value.get("warnings")
    warnings_out = list(existing) if isinstance(existing, list) else [existing] if existing else []
    if unresolved and has_changed_something and not resolved_count:
        # Who reads a wrong name as a failure would send an executed order again.
        warnings_out.append({
            "code": "output_fields_unresolved",
            "scope": "output_fields",
            "message": "The answer has none of the requested output fields, so it is shown as a whole.",
        })
        return {
            **value,
            "warnings": warnings_out,
            "unresolved_output_fields": unresolved,
            "output_fields_status": "failed",
        }
    if unresolved:
        selected["unresolved_output_fields"] = unresolved
        selected["valid_output_fields"] = _available_output_fields(
            forms, declared_paths=declared_paths, preserved_keys=preserved_keys,
        )
        projection_remediation = (
            "Choose names from valid_output_fields. Those of the full answer can be selected without detail=full."
        )
        if (
            not selected["valid_output_fields"]
            and (value.get("error") or value.get("success") is False)
        ):
            selected["valid_output_fields"] = _available_output_fields(
                forms, declared_paths=declared_paths, preserved_keys=frozenset(),
            )
        if resolved_count:
            selected["output_fields_status"] = "partial"
            original_failed = bool(value.get("error")) or value.get("success") is False
            if original_failed:
                selected["output_fields_remediation"] = projection_remediation
            else:
                selected["success"] = True
                warning = {
                    "code": "output_fields_partial",
                    "scope": "output_fields",
                    "message": "Some requested output fields are not available in this response contract.",
                    "details": {"unresolved_output_fields": unresolved},
                }
                if warning not in warnings_out:
                    warnings_out.append(warning)
                selected["warnings"] = warnings_out
        elif value.get("success") is not False and not bool(value.get("error")):
            selected.update(
                build_error_payload(
                    "None of the requested output fields are available in "
                    "this response contract.",
                    code="output_fields_unresolved",
                    operation=tool_name or None,
                    remediation=projection_remediation,
                )
            )
            selected["output_fields_status"] = "failed"
    return selected


def _check_output_fields(value: Any) -> None:
    """Find a path that cannot be right before the tool runs."""
    for path in _normalize_output_fields(value):
        if not all(part.strip() for part in path.split(".")):
            raise ValueError(f"output_fields: {path!r} has an empty name. Write paths such as data.close.")


def _available_output_fields(
    forms: List[Dict[str, Any]],
    *,
    declared_paths: frozenset[str],
    preserved_keys: frozenset[str],
) -> list[str]:
    return sorted(set().union(*(
        _paths_of(form, declared_paths=declared_paths, preserved_keys=preserved_keys) for form in forms
    )))


def _paths_of(
    value: Dict[str, Any],
    *,
    declared_paths: frozenset[str],
    preserved_keys: frozenset[str],
) -> set[str]:
    available = {
        str(key) for key in value if key not in preserved_keys
    }
    def _add_nested_paths(prefix: str, nested: Any) -> None:
        if not isinstance(nested, dict) or not nested:
            return
        available.add(prefix)
        for nested_key, nested_value in nested.items():
            path = f"{prefix}.{nested_key}"
            available.add(path)
            _add_nested_paths(path, nested_value)

    for key in preserved_keys:
        _add_nested_paths(str(key), value.get(key))
    _add_nested_paths("meta", value.get("meta"))
    for name, rows in value.items():
        if not isinstance(rows, list):
            continue
        nested_keys = {
            str(key)
            for row in rows
            if isinstance(row, dict)
            for key in row
        }
        for key in nested_keys:
            available.add(f"{name}.{key}")
    for path in declared_paths:
        parts = tuple(part for part in path.split(".") if part)
        if not parts:
            continue
        _filtered, matched = _filter_output_path(
            value,
            parts,
            declared_paths=declared_paths,
        )
        if matched:
            available.add(path)
    return available


def _callable_accepts_kwarg(func: Any, name: str) -> bool:
    try:
        sig = get_runtime_signature(func)
    except Exception:
        return False

    if name in sig.parameters:
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())


def _callable_exposes_kwarg(func: Any, name: str) -> bool:
    if _callable_accepts_kwarg(func, name):
        return True
    return any(param.name == name for param in _request_model_signature_fields(func))


def _update_supplied_request_model_field(
    func: Any,
    kwargs: Dict[str, Any],
    name: str,
    value: Any,
) -> bool:
    """Update a flattened field when the caller supplied its request model."""
    try:
        sig = get_runtime_signature(func)
    except Exception:
        return False
    for param_name, param in sig.parameters.items():
        if param_name not in kwargs:
            continue
        base_ann, _ = _unwrap_optional_annotation(param.annotation)
        model_fields = _get_pydantic_model_fields(base_ann)
        if name not in model_fields:
            continue
        request = kwargs[param_name]
        if isinstance(request, BaseModel):
            kwargs[param_name] = request.model_copy(update={name: value})
            return True
        if isinstance(request, dict):
            kwargs[param_name] = {**request, name: value}
            return True
    return False


def _prepare_public_tool_call(
    func: Any,
    kwargs: Dict[str, Any],
    *,
    json_output: Any = False,
) -> OutputContractState:
    """Apply shared public output arguments before invoking a raw tool callable."""
    explicit_detail = kwargs.get("detail", _REGISTRY_UNSET)
    if (
        explicit_detail is not _REGISTRY_UNSET
        and not _callable_accepts_kwarg(func, "detail")
        and _callable_exposes_kwarg(func, "detail")
    ):
        detail_value = kwargs.pop("detail")
        if not _update_supplied_request_model_field(func, kwargs, "detail", detail_value):
            kwargs["detail"] = detail_value
    _coerce_kwargs_for_callable(func, kwargs)
    _normalize_public_symbol_inputs(kwargs)
    contract_source: Any = kwargs
    for value in kwargs.values():
        if isinstance(value, BaseModel) and hasattr(value, "detail"):
            contract_source = value
            break
    contract_kwargs: Dict[str, Any] = {"json": json_output}
    if explicit_detail is not _REGISTRY_UNSET:
        contract_kwargs["detail"] = explicit_detail
    return resolve_output_contract(contract_source, **contract_kwargs)


def _normalize_public_symbol_inputs(kwargs: Dict[str, Any]) -> None:
    """Apply the shared case/whitespace policy at every public tool boundary."""

    symbol = kwargs.get("symbol")
    if isinstance(symbol, str):
        kwargs["symbol"] = symbol.strip().upper()

    for name, value in list(kwargs.items()):
        if not isinstance(value, BaseModel):
            continue
        model_fields = getattr(type(value), "model_fields", {})
        if "symbol" not in model_fields:
            continue
        nested_symbol = getattr(value, "symbol", None)
        if not isinstance(nested_symbol, str):
            continue
        kwargs[name] = value.model_copy(
            update={"symbol": nested_symbol.strip().upper()}
        )


def shape_public_tool_output(
    result: Any,
    *,
    tool_name: Optional[str],
    contract_state: Optional[OutputContractState] = None,
    detail: Any = None,
    output_fields: Any = None,
) -> Any:
    """Shape one answer for every public transport, as plain JSON values."""
    if not isinstance(result, dict):
        return sanitize_json(result)
    if contract_state is None:
        contract_state = resolve_output_contract({}, detail=detail)
    try:
        return _shape_answer(result, str(tool_name or "").strip(), contract_state, output_fields)
    except Exception:
        # An executed order must not look like a failure because something is wrong with its presentation.
        logger.exception("operation=%s The answer could not be shaped and is shown as it is", tool_name)
        return sanitize_json(result)


def _shape_answer(
    result: Dict[str, Any], normalized_tool_name: str, contract_state: OutputContractState, output_fields: Any
) -> Any:
    public_out = result
    if normalized_tool_name.lower() == "news":
        from .news import normalize_news_output

        public_out = normalize_news_output(result, detail=contract_state.detail)
    public_out = apply_public_output_profile(
        public_out,
        tool_name=normalized_tool_name,
        detail=contract_state.detail,
    )
    if contract_state.detail == "full":
        public_out = attach_success_guidance(
            public_out,
            tool_name=normalized_tool_name,
        )
    public_out = apply_output_verbosity(
        public_out,
        tool_name=normalized_tool_name,
        detail=contract_state.shape_detail,
    )

    def fuller_forms() -> List[Dict[str, Any]]:
        raw = normalize_news_output(result, detail="full") if normalized_tool_name.lower() == "news" else result
        full = apply_public_output_profile(raw, tool_name=normalized_tool_name, detail="full")
        return [sanitize_json(raw), sanitize_json(full)]

    return _select_output_fields(
        sanitize_json(public_out),
        output_fields,
        tool_name=normalized_tool_name,
        fuller_forms=fuller_forms,
    )


def _error_answer(exc: BaseException, code: str, operation: str, remediation: Optional[str] = None) -> Dict[str, Any]:
    if type(exc).__name__ in {"DenoiseCausalityError", "DenoiseColumnError"} or (
        "non-causal and requires the explicit opt-in" in str(exc)
    ):
        return build_error_payload(
            exc,
            code="denoise_invalid_configuration",
            operation=operation,
            remediation=(
                "Run denoise_describe for the method and provide a supported "
                "causality; non-causal methods require causality=zero_phase."
            ),
            related_tools=["denoise_describe"],
        )
    message = validation_problems(exc) if isinstance(exc, ValidationError) else exc
    return build_error_payload(message, code=code, operation=operation, remediation=remediation)


def refusal(problem: ValueError, *, operation: str) -> Dict[str, Any]:
    """The answer to arguments that do not fit."""
    answer = _error_answer(
        problem, "invalid_input", operation, "The tool did not run. Correct the arguments and call again.",
    )
    logger.warning("operation=%s request_id=%s refused: %s", operation, answer["request_id"], answer["error"])
    return answer


def answer_text(answer: Any, *, as_json: bool) -> str:
    """Write a shaped answer as the text that people read, or as JSON without blanks."""
    if not as_json:
        try:
            return format_result_minimal(answer)
        except Exception:
            logger.exception("An answer could not be written as text and is sent as JSON")
    return dumps_json(answer, indent=None, separators=(",", ":"))


def _mcp_result(answer: Any, *, as_json: bool) -> CallToolResult:
    if TOOLS_LEFT_OUT and isinstance(answer, dict) and isinstance(answer.get("related_tools"), list):
        answer = {**answer, "related_tools": [
            f"{name} (not offered here, {TOOLS_LEFT_OUT[name]} adds it)" if name in TOOLS_LEFT_OUT else name
            for name in answer["related_tools"]
        ]}
    return CallToolResult(
        content=[TextContent(type="text", text=as_arguments(answer_text(answer, as_json=as_json)))],
        isError=not infer_result_success(answer),
    )


def _start_wait(wait: Callable[[], CallToolResult]) -> asyncio.Future:
    running = asyncio.get_running_loop().run_in_executor(_WAIT_THREADS, copy_context().run, wait)
    _running_waits.add(running)
    running.add_done_callback(_running_waits.discard)
    return running


async def _report_progress(operation: str, seconds: float) -> None:
    """Tell a client that wants to know it that the call still runs. Some then wait longer for the answer."""
    try:
        context = Context(request_context=request_ctx.get())
        await context.report_progress(round(seconds), None, f"{operation} has been running for {seconds:.0f} s")
    except Exception:  # The outcome of the call matters more than this message.
        logger.debug("operation=%s No progress message could be sent", operation, exc_info=True)


def tool_annotations(name: str) -> ToolAnnotations:
    """Tell clients which tools only read, so that they need not ask before each call."""
    if name not in MUTATING_TOOLS:
        return ToolAnnotations(readOnlyHint=True)
    return ToolAnnotations(readOnlyHint=False, destructiveHint=name != "forecast_train")


def _recording_tool_decorator(*dargs, **dkwargs):  # type: ignore[override]  # noqa: C901
    if _ORIG_TOOL_DECORATOR is None:
        def _noop(func):
            _upsert_tool_registration(getattr(func, "__name__", "tool"), function=func)
            return func

        return _noop
    kwargs = dict(dkwargs)
    structured_in_args = len(dargs) >= 5
    if not structured_in_args and "structured_output" not in kwargs:
        kwargs["structured_output"] = False
    register = _ORIG_TOOL_DECORATOR

    def _sanitize_annotations(func):
        flattened_params = _request_model_signature_fields(func)
        if flattened_params:
            cleaned = {
                param.name: (
                    _normalize_exposed_annotation(param.annotation)
                )
                for param in flattened_params
            }
            ann = get_runtime_annotations(func)
            if "return" in ann:
                cleaned["return"] = _normalize_exposed_annotation(ann["return"])
            return cleaned
        cleaned = {}
        ann = get_runtime_annotations(func)
        sig = get_runtime_signature(func)
        for name, param in sig.parameters.items():
            value = ann.get(name, param.annotation)
            cleaned[name] = _normalize_exposed_annotation(value)
        if "return" in ann:
            cleaned["return"] = _normalize_exposed_annotation(ann["return"])
        return cleaned

    def _wrap(func):  # noqa: C901
        def _invoke_wrapped(*a, **kw) -> tuple[Any, bool]:
            """Run the tool. Return its answer, and whether the caller wants it as JSON."""
            operation = getattr(func, "__name__", "tool")
            raw_output = kw.pop("__cli_raw", False)
            json_output = kw.pop("json", False)
            output_fields = kw.pop("output_fields", None)
            # Resolve the requested representation before any fallible argument
            # normalization so wrapper-generated errors keep the same contract.
            contract_state = resolve_output_contract({}, json=json_output)

            try:
                try:
                    _check_output_fields(output_fields)
                    contract_state = _prepare_public_tool_call(func, kw, json_output=json_output)
                    if "denoise" in kw:
                        from ..utils.denoise import normalize_denoise_spec

                        kw["denoise"] = normalize_denoise_spec(kw["denoise"])
                except ValueError as exc:
                    out = refusal(exc, operation=operation)
                    output_fields = None
                else:
                    out = func(*a, **kw)
            except CallAbandoned as exc:
                out = _error_answer(
                    exc, "cancelled_before_send", operation,
                    "Check the price, and call again if you still want it. An idempotency_key of this call can be used "
                    "again.",
                )
                out["order_sent"] = False
            except Exception as exc:
                out = _error_answer(exc, "tool_execution_error", operation)
                log_transport_exception(
                    logger, transport="mcp", operation=operation, request_id=out["request_id"], exc=exc,
                )

            if isinstance(out, dict):
                out = normalize_error_payload(
                    out,
                    default_code="tool_error",
                    operation=operation,
                )

            if raw_output and isinstance(out, dict) and contract_state.detail == "full":
                out = attach_success_guidance(out, tool_name=operation)
            if raw_output:
                return out, True

            public_out = shape_public_tool_output(
                out,
                tool_name=operation,
                contract_state=contract_state,
                output_fields=output_fields,
            )

            return public_out, contract_state.json

        @_wraps(func)
        def _wrapped(*a, **kw):
            with ensure_request_id_scope():
                answer, as_json = _invoke_wrapped(*a, **kw)
            return answer if as_json else answer_text(answer, as_json=False)

        def _run_for_client(*a, **kw) -> CallToolResult:
            answer, as_json = _invoke_wrapped(*a, **kw)
            return _mcp_result(answer, as_json=as_json)

        try:
            cleaned = _sanitize_annotations(func)
            _wrapped.__annotations__ = cleaned
            params = _request_model_signature_fields(func)
            if not params:
                sig = get_runtime_signature(func)
                for name, param in sig.parameters.items():
                    if param.kind in (
                        inspect.Parameter.VAR_POSITIONAL,
                        inspect.Parameter.VAR_KEYWORD,
                    ):
                        continue
                    params.append(param.replace(annotation=cleaned.get(name)))
            params = _append_public_output_params(params)
            _wrapped.__annotations__ = cleaned
            return_ann = cleaned.get("return", inspect._empty)
            _wrapped.__signature__ = inspect.Signature(parameters=params, return_annotation=return_ann)
        except Exception as exc:
            logger.exception(
                "Failed to attach async MCP signature for tool %s: %s",
                getattr(func, "__name__", "tool"),
                exc,
            )

        @_wraps(func)
        async def _async_wrapped(*a, **kw):
            """Run the tool in a thread, so that the server can answer other requests meanwhile."""
            name = func.__name__
            call = begin_client_call()
            with ensure_request_id_scope() as request_id:
                if name not in WAITING_TOOLS:
                    worker = asyncio.create_task(asyncio.to_thread(_run_for_client, *a, **kw))
                elif len(_running_waits) < _MOST_WAITS:
                    worker = _start_wait(partial(_run_for_client, *a, **kw))
                else:
                    full = _error_answer(
                        RuntimeError(f"The server is busy with {_MOST_WAITS} waits and takes no more of them."),
                        "too_many_waits", name,
                        "Cancel a wait or let one end. Tools for quotes, positions and tasks answer at any time.",
                    )
                    return _mcp_result(full, as_json=parse_bool_like(kw.get("json")) is True)
                try:
                    while not (await asyncio.wait({worker}, timeout=_PROGRESS_SECONDS))[0]:
                        await _report_progress(name, time.monotonic() - call.arrived)
                    return worker.result()
                except asyncio.CancelledError:
                    # The library has told the client already that the request was cancelled, or the client is gone.
                    # The thread goes on: an order that was not sent yet stays unsent, and a wait ends.
                    call.cancelled.set()
                    with anyio.CancelScope(shield=True):
                        await asyncio.wait({worker})
                    if call.reached_broker:
                        outcome = " ".join(str(worker.exception() or worker.result().content[0].text).split())
                        logger.warning(
                            "operation=%s request_id=%s The client gave up on this call after its request had gone to "
                            "the broker, and does not know the outcome: %.500s",
                            name, request_id, outcome,
                        )
                    raise

        try:
            _async_wrapped.__annotations__ = getattr(_wrapped, "__annotations__", {})
            _sig = getattr(_wrapped, "__signature__", None)
            if _sig is not None:
                _async_wrapped.__signature__ = _sig
        except Exception as exc:
            logger.exception(
                "Failed to attach MCP metadata for tool %s: %s",
                getattr(func, "__name__", "tool"),
                exc,
            )

        name = getattr(func, "__name__", None)
        res = register(*dargs, **{"annotations": tool_annotations(name), **kwargs})(_async_wrapped)
        try:
            _wrapped._mcp_async_wrapper = _async_wrapped
            _wrapped._mcp_tool_object = res
        except Exception:
            pass
        if name:
            _upsert_tool_registration(name, function=_wrapped, tool_object=res)
        return _wrapped

    return _wrap


def install_tool_registry(mcp_obj: Any) -> None:
    """Install the wrapped tool decorator and registry attributes on an MCP instance."""
    global _ORIG_TOOL_DECORATOR
    if _ORIG_TOOL_DECORATOR is None:
        try:
            _ORIG_TOOL_DECORATOR = mcp_obj.tool  # type: ignore[attr-defined]
        except Exception:
            _ORIG_TOOL_DECORATOR = None
    try:
        mcp_obj.tool = _recording_tool_decorator
        mcp_obj.tools = _TOOL_REGISTRY
        mcp_obj.registry = _TOOL_REGISTRY
        mcp_obj._tools = _TOOL_REGISTRY
        mcp_obj._tool_registry = _TOOL_REGISTRY
    except Exception:
        pass


def unregister_tool(name: str, *, mcp_obj: Any = None) -> None:
    """Remove a tool from mtdata and FastMCP registries when a feature gate is off."""
    _remove_tool_registration_field(name, "function", default=None)
    _remove_tool_registration_field(name, "tool_object", default=None)
    if mcp_obj is None:
        return
    try:
        remove_tool = getattr(mcp_obj, "remove_tool", None)
        if callable(remove_tool):
            remove_tool(name)
            return
    except Exception:
        pass
    try:
        manager = getattr(mcp_obj, "_tool_manager", None)
        remove_tool = getattr(manager, "remove_tool", None)
        if callable(remove_tool):
            remove_tool(name)
    except Exception:
        pass


def get_tool_registry() -> Dict[str, Any]:
    tool_objects = _project_tool_registry("tool_object")
    if tool_objects:
        return tool_objects
    return _project_tool_registry("function")


def get_tool_functions() -> Dict[str, Any]:
    return _project_tool_registry("function")
