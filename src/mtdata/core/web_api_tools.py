"""Web API bridge for MCP tool catalog listing and safe generic invoke."""

from __future__ import annotations

import copy
import difflib
import inspect
import logging
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    get_args,
    get_origin,
    get_type_hints,
)

from fastapi import HTTPException
from mcp.server.fastmcp.utilities.func_metadata import func_metadata
from pydantic import BaseModel, ValidationError
from typing_extensions import is_typeddict

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import infer_result_success
from mtdata.shared.output_contract import build_pagination_meta

from ..shared.feature_flags import MARKET_DEPTH_FETCH_ENV
from ..shared.tool_categories import TOOL_CATEGORY_IDS
from ..shared.tool_policy import LIVE_TRADE_MUTATION_TOOLS, LIVE_TRADE_MUTATION_WARNING
from ..utils.coercion import UNPARSED_BOOL, parse_strict_bool
from ._mcp_tools import (
    TOOL_CATALOG_DETAIL_MODES,
    _callable_exposes_kwarg,
    _coerce_kwargs_for_callable,
    _prepare_public_tool_call,
    _request_model_signature_fields,
    get_tool_functions,
    query_tool_catalog,
    registered_tool_catalog,
    registered_tool_catalog_entry,
    shape_public_tool_output,
)
from .schema_attach import get_public_tool_schema
from .tool_calling import resolve_sync_tool_result, unwrap_tool_callable
from .trading.gateway import watch_sent_requests
from .web_api_errors import (
    error_for_exception,
    http_error,
    invalid_request,
    refuse_unknown,
    require_success,
)

logger = logging.getLogger(__name__)

ToolCatalogCategory = Literal[*TOOL_CATEGORY_IDS]
ToolCatalogDetail = Literal["compact", "standard", "full"]
TOOL_CATALOG_CATEGORIES = TOOL_CATEGORY_IDS
TOOL_CATALOG_DETAILS = get_args(ToolCatalogDetail)
TOOLS_CATALOG_DEFAULT_LIMIT = 20
TOOLS_CATALOG_MAX_LIMIT = 1000

# Account / store mutations that must never be one-click unguarded from the SPA.
MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        *LIVE_TRADE_MUTATION_TOOLS,
        "forecast_train",
        "forecast_models_delete",
        "forecast_models_cleanup",
        "forecast_task_cancel",
        "forecast_task_cancel_all",
    }
)

# High-traffic research tools with dedicated chart-workspace UX.
DEDICATED_UI_TOOLS: dict[str, str] = {
    "data_fetch_candles": "chart-workspace/history",
    "market_ticker": "chart-workspace/live-quotes",
    "pivot_compute_points": "chart-workspace/pivot-overlay",
    "support_resistance_levels": "chart-workspace/sr-overlay",
    "denoise_list_methods": "chart-workspace/denoise-modal",
    "denoise_describe": "chart-workspace/denoise-modal",
    "forecast_generate": "forecast-panel/price",
    "forecast_volatility_estimate": "forecast-panel/volatility",
    "forecast_backtest_run": "forecast-panel/backtest",
    "forecast_list_methods": "forecast-panel/methods",
    "forecast_models_list": "forecast-panel/models-browser",
    "tools_list": "tools-runner/catalog",
    "trade_idea_compose": "idea-panel/compose",
    "market_radar": "radar-panel/watchlist",
    "confluence_levels": "chart-workspace/confluence-overlay",
    "volume_profile_levels": "chart-workspace/volume-profile-overlay",
    "trade_get_open": "chart-workspace/exposure-overlay",
    "trade_get_pending": "chart-workspace/exposure-overlay",
}

_TUNING_IS_LONG = (
    "This search can run longer than an HTTP request and cannot be cancelled. Use forecast_optimize_hints with one "
    "timeframe, which looks for the same settings and stops in time, or run this tool through CLI or MCP."
)
# Product rationale for tools that stay out of the synchronous generic invoke path.
INTENTIONAL_OMIT_TOOLS: dict[str, str] = {
    "forecast_tune_genetic": _TUNING_IS_LONG,
    "forecast_tune_optuna": _TUNING_IS_LONG,
    "wait_event": (
        "Blocking waits have no HTTP progress or cancellation contract. "
        "Run wait_event through CLI or MCP instead."
    ),
}


def ensure_tools_bootstrapped() -> None:
    """Load the full MCP tool surface once for catalog/invoke endpoints."""
    from ..bootstrap.tools import bootstrap_tools

    bootstrap_tools()


def classify_tool_surface(name: str) -> str:
    """Return dedicated_ui | generic_runner | intentional_omit."""
    key = str(name or "").strip()
    if key in INTENTIONAL_OMIT_TOOLS:
        return "intentional_omit"
    if key in DEDICATED_UI_TOOLS:
        return "dedicated_ui"
    return "generic_runner"


def tool_requires_confirmation(name: str) -> bool:
    """Catalog flag: this tool can mutate and may require confirm=true."""
    return str(name or "").strip() in MUTATING_TOOLS


def _coerce_dry_run_flag(value: Any) -> Optional[bool]:
    parsed = parse_strict_bool(value, allow_none=True)
    if parsed is UNPARSED_BOOL or parsed is None:
        return None
    return bool(parsed)


def _dry_run_from_value(value: Any) -> Optional[bool]:
    if isinstance(value, BaseModel):
        fields = getattr(type(value), "model_fields", {})
        if "dry_run" in fields:
            return bool(value.dry_run)
        return None
    if isinstance(value, dict) and "dry_run" in value:
        return _coerce_dry_run_flag(value.get("dry_run"))
    return None


def _effective_dry_run(
    prepared_args: Dict[str, Any],
    *,
    target: Any = None,
) -> Optional[bool]:
    """Return the prepared dry_run flag, or None if the call has no preview mode."""
    if "dry_run" in prepared_args:
        flag = _coerce_dry_run_flag(prepared_args.get("dry_run"))
        if flag is not None:
            return flag
    for value in prepared_args.values():
        flag = _dry_run_from_value(value)
        if flag is not None:
            return flag
    if target is None:
        return None
    try:
        bound = inspect.signature(target).bind_partial(**prepared_args)
        bound.apply_defaults()
    except (TypeError, ValueError):
        return None
    if "dry_run" in bound.arguments:
        flag = _coerce_dry_run_flag(bound.arguments.get("dry_run"))
        if flag is not None:
            return flag
    for value in bound.arguments.values():
        flag = _dry_run_from_value(value)
        if flag is not None:
            return flag
    return None


def _invocation_requires_confirmation(
    name: str,
    prepared_args: Dict[str, Any],
    *,
    target: Any = None,
) -> bool:
    """Confirm only when the prepared call can mutate state."""
    if not tool_requires_confirmation(name):
        return False
    return _effective_dry_run(prepared_args, target=target) is not True


def tool_safety_meta(name: str) -> Dict[str, Any]:
    key = str(name or "").strip()
    meta: Dict[str, Any] = {
        "requires_confirmation": tool_requires_confirmation(key),
        "requires_bearer_auth": key in MUTATING_TOOLS,
        "is_live_trade_mutation": key in LIVE_TRADE_MUTATION_TOOLS,
        "surface": classify_tool_surface(key),
    }
    if key in DEDICATED_UI_TOOLS:
        meta["dedicated_path"] = DEDICATED_UI_TOOLS[key]
    if key in INTENTIONAL_OMIT_TOOLS:
        meta["omit_rationale"] = INTENTIONAL_OMIT_TOOLS[key]
    if key in LIVE_TRADE_MUTATION_TOOLS:
        meta["warning"] = LIVE_TRADE_MUTATION_WARNING
    elif key in MUTATING_TOOLS:
        meta["warning"] = (
            "This tool mutates stored state (models/tasks). "
            "Confirm explicitly before running."
        )
    return meta


def _invalid_catalog_query_error(
    *,
    parameter: str,
    value: str,
    valid: Sequence[str],
    operation: str,
) -> HTTPException:
    valid_values = [str(item) for item in valid]
    requested = str(value or "").strip()
    matches = difflib.get_close_matches(requested, valid_values, n=1, cutoff=0.5)
    suggestion = matches[0] if matches else None
    message = (
        f"Invalid {parameter} '{requested}'. "
        f"Valid values: {', '.join(valid_values)}."
    )
    if suggestion:
        message += f" Did you mean '{suggestion}'?"
    details: Dict[str, Any] = {
        "parameter": parameter,
        "value": requested,
        "valid_values": valid_values,
    }
    if suggestion:
        details["suggestion"] = suggestion
    return http_error(
        message,
        code="tool_param_error",
        operation=operation,
        details=details,
    )


def _catalog_detail_mode(detail: str, *, default: str, operation: str) -> str:
    requested = str(detail or default).strip().lower()
    if requested in TOOL_CATALOG_DETAIL_MODES:
        return requested
    raise _invalid_catalog_query_error(
        parameter="detail",
        value=str(detail or ""),
        valid=TOOL_CATALOG_DETAILS,
        operation=operation,
    )


def _catalog_category_filter(category: Optional[str], *, operation: str) -> Optional[str]:
    requested = str(category or "").strip().lower()
    if not requested:
        return None
    if requested in TOOL_CATALOG_CATEGORIES:
        return requested
    raise _invalid_catalog_query_error(
        parameter="category",
        value=str(category or ""),
        valid=TOOL_CATALOG_CATEGORIES,
        operation=operation,
    )


def _catalog_limit_value(limit: Any) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError) as exc:
        raise http_error(
            "limit must be a positive integer.",
            code="tool_param_error",
            operation="tools_list",
            details={"parameter": "limit", "value": limit},
        ) from exc
    if value < 1 or value > TOOLS_CATALOG_MAX_LIMIT:
        raise http_error(
            (
                "limit must be between 1 and "
                f"{TOOLS_CATALOG_MAX_LIMIT}."
            ),
            code="tool_param_error",
            operation="tools_list",
            details={
                "parameter": "limit",
                "value": value,
                "valid_values": {"min": 1, "max": TOOLS_CATALOG_MAX_LIMIT},
            },
        )
    return value


def _catalog_offset_value(offset: Any) -> int:
    try:
        value = int(offset or 0)
    except (TypeError, ValueError) as exc:
        raise http_error(
            "offset must be a non-negative integer.",
            code="tool_param_error",
            operation="tools_list",
            details={"parameter": "offset", "value": offset},
        ) from exc
    if value < 0:
        raise http_error(
            "offset must be a non-negative integer.",
            code="tool_param_error",
            operation="tools_list",
            details={"parameter": "offset", "value": value},
        )
    return value


def _enrich_catalog_row(row: Dict[str, Any], *, include_fields: bool = False) -> Dict[str, Any]:
    name = str(row.get("name") or "")
    out = dict(row)
    out["surface"] = classify_tool_surface(name)
    out["safety"] = tool_safety_meta(name)
    if include_fields:
        schema = copy.deepcopy(get_public_tool_schema(name))
        properties = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(properties, dict):
            properties.pop("json", None)
        required = schema.get("required") if isinstance(schema, dict) else None
        if isinstance(required, list):
            schema["required"] = [item for item in required if item != "json"]
        out["input_schema"] = schema
    return out


def list_tools_for_webapi(
    *,
    category: Optional[str] = None,
    search: Optional[str] = None,
    detail: str = "compact",
    include_fields: bool = False,
    limit: int = TOOLS_CATALOG_DEFAULT_LIMIT,
    offset: int = 0,
) -> Dict[str, Any]:
    ensure_tools_bootstrapped()
    detail_mode = _catalog_detail_mode(detail, default="compact", operation="tools_list")
    category_filter = _catalog_category_filter(category, operation="tools_list")
    limit_value = _catalog_limit_value(limit)
    offset_value = _catalog_offset_value(offset)
    queried = query_tool_catalog(
        category=category_filter,
        search=search,
        detail=detail_mode,
        limit=limit_value,
        offset=offset_value,
    )
    catalog = queried["catalog"] if isinstance(queried["catalog"], dict) else {}
    filtered = queried["filtered"]
    enriched = [
        _enrich_catalog_row(row, include_fields=include_fields)
        for row in queried["paged"]
    ]

    surfaces = {"dedicated_ui": 0, "generic_runner": 0, "intentional_omit": 0}
    for row in filtered:
        surface = classify_tool_surface(str(row.get("name") or ""))
        surfaces[surface] = surfaces.get(surface, 0) + 1

    return {
        "success": True,
        "detail_level": catalog.get("detail") if catalog else detail_mode,
        "count": len(enriched),
        "categories": queried["categories"],
        "surfaces": surfaces,
        "pagination": queried["pagination"]
        or build_pagination_meta(
            total=0,
            returned=0,
            offset=offset_value,
            limit=limit_value,
        ),
        "tools": enriched,
    }


def get_tool_for_webapi(
    tool_name: str,
    *,
    detail: str = "compact",
    include_fields: bool = True,
) -> Dict[str, Any]:
    ensure_tools_bootstrapped()
    name = str(tool_name or "").strip()
    if not name:
        raise http_error("tool_name is required", code="tool_param_error", operation="tools_get")

    detail_mode = _catalog_detail_mode(detail, default="compact", operation="tools_get")
    match = registered_tool_catalog_entry(name, detail=detail_mode)
    if match is None:
        raise http_error(
            f"Unknown tool: {name}",
            code="tool_not_found",
            operation=name,
        )

    enriched = _enrich_catalog_row(match, include_fields=include_fields)
    return {"success": True, "detail_level": detail_mode, "tool": enriched}


def invoke_tool_for_webapi(
    tool_name: str,
    *,
    arguments: Optional[Dict[str, Any]] = None,
    confirm: bool = False,
    idempotency_key: Optional[str] = None,
) -> Dict[str, Any]:
    ensure_tools_bootstrapped()
    name = str(tool_name or "").strip()
    if not name:
        raise http_error("tool_name is required", code="tool_param_error", operation="tools_invoke")

    if name in INTENTIONAL_OMIT_TOOLS:
        raise http_error(
            f"Tool {name} is not available from the Web UI.",
            status=403,
            code="tool_not_available",
            operation=name,
            details={
                "rationale": INTENTIONAL_OMIT_TOOLS[name],
                "safety": tool_safety_meta(name),
            },
        )

    funcs = get_tool_functions()
    fn = funcs.get(name)
    if fn is None:
        # market_depth_fetch may be registered only when env-enabled
        raise http_error(
            f"Tool {name} is not registered or is disabled.",
            code="tool_not_found",
            operation=name,
            details={"safety": tool_safety_meta(name)},
        )

    args = dict(arguments or {})
    args.pop("confirm", None)
    args.pop("__confirm", None)
    # The HTTP surface is always structured JSON; consume presentation-only
    # parameters here instead of leaking them into the raw domain callable.
    args.pop("json", None)
    output_fields = args.pop("output_fields", None)

    target = unwrap_tool_callable(fn)
    if not args.get("idempotency_key") and _callable_exposes_kwarg(target, "idempotency_key"):
        args["idempotency_key"] = idempotency_key
    try:
        args = _checked_arguments(name, target, args)
        contract_state = _prepare_public_tool_call(target, args, json_output=True)
        _limit_duration(name, args)
    except ValidationError as exc:
        raise invalid_request(exc.errors(), operation=name, code="tool_param_error") from None
    except ValueError as exc:
        raise http_error(exc, operation=name, code="tool_param_error") from None
    if _invocation_requires_confirmation(name, args, target=target) and not confirm:
        raise http_error(
            f"Tool {name} requires explicit confirmation.",
            code="confirmation_required",
            operation=name,
            details={
                "requires_confirmation": True,
                "safety": tool_safety_meta(name),
                "hint": (
                    "Re-submit with confirm=true after reviewing parameters. "
                    "Preview calls with dry_run=true do not need confirm."
                ),
            },
        )
    result = _run_tool(name, lambda: shape_public_tool_output(
        resolve_sync_tool_result(target(**args)),
        tool_name=name,
        contract_state=contract_state,
        output_fields=output_fields,
    ))
    return {
        "success": infer_result_success(result),
        "tool": name,
        "surface": classify_tool_surface(name),
        "result": result,
    }


def _checked_arguments(name: str, target: Any, args: Dict[str, Any]) -> Dict[str, Any]:
    """Check arguments against the declaration of the tool, as the MCP server does, and convert them.

    Tools with a request model check the values themselves.
    """
    fields = _request_model_signature_fields(target)
    known = [field.name for field in fields] if fields else inspect.signature(target).parameters
    refuse_unknown(args, known, operation=name, code="tool_param_error")
    if fields:
        return args
    declared = func_metadata(target)
    annotations = {field.alias or key: field.annotation for key, field in declared.arg_model.model_fields.items()}
    args = _coerce_kwargs_for_callable(target, declared.pre_parse_json(args))
    args = {key: _respelled(value, annotations[key]) for key, value in args.items()}
    checked = declared.arg_model.model_validate(args).model_dump_one_level()
    # Of an object, pydantic drops the keys that it does not know. The tool reads or refuses them.
    return {key: value if isinstance(value, dict) else checked[key] for key, value in args.items()}


def _respelled(value: Any, annotation: Any) -> Any:
    """Spell a text like the choice that it means, so that 'h1' or 'FULL' is no mistake."""
    if isinstance(value, list):
        return [_respelled(item, annotation) for item in value]
    if isinstance(value, dict) and is_typeddict(annotation):
        hints = get_type_hints(annotation)
        return {key: _respelled(item, hints.get(key)) for key, item in value.items()}
    if isinstance(value, str) and get_origin(annotation) is Literal:
        meant = value.strip().casefold()
        return next((choice for choice in get_args(annotation) if str(choice).casefold() == meant), value)
    for part in get_args(annotation):
        value = _respelled(value, part)
    return value


def _limit_duration(name: str, args: Dict[str, Any]) -> None:
    """Keep a call from occupying one of the 40 worker threads of the server for long."""
    request = args.get("request")
    if name == "forecast_task_wait":
        args["request"] = request.model_copy(update={"timeout_seconds": min(request.timeout_seconds, 60.0)})
    elif name == "forecast_optimize_hints" and request.max_search_time_seconds is None:
        args["request"] = request.model_copy(update={"max_search_time_seconds": 45.0})


def _run_tool(name: str, call: Callable[[], Any]) -> Dict[str, Any]:
    """Return the answer of a tool, or raise the HTTP error for a failure.

    Programs repeat a request after 502, 503 and 504 by themselves, and people correct and repeat it after any other
    error. So a request that the broker accepted, or may have accepted, never ends with an error status.
    """
    result: Dict[str, Any] = {}
    with watch_sent_requests() as sent:
        try:
            result = call()
            if not any(sent) and not result.get("duplicate"):
                return require_success(_task_goes_on(result), operation=name)
        except Exception as exc:
            if not any(sent):
                error = error_for_exception(exc, operation=name)
                if sent:
                    error.status_code = min(error.status_code, 500)
                raise error from None
            logger.exception("transport=web_api operation=%s failed after a request was sent to the broker", name)
    if any(sent) and (not result or result.get("order_sent") is False):
        return {
            **build_error_payload(
                "The request went to the broker, but its answer could not be processed. It may have been carried out.",
                code="order_send_ambiguous",
                operation=name,
                remediation="Look at trade_get_open, trade_get_pending and trade_history before you send it again.",
                details={"problem": result["error"]} if result.get("error") else None,
            ),
            "order_sent": True,
            "ambiguous": True,
            "execution_status": "unverified",
        }
    return result


def _task_goes_on(result: Any) -> Any:
    """Answer a wait that ended before its task with the state of that task. Nothing has failed."""
    if not isinstance(result, dict) or result.get("error_code") != "forecast_task_wait_timeout":
        return result
    kept = {key: value for key, value in result.items() if key not in {"error", "error_code", "timeout", "task_status"}}
    return {**kept, "success": True, "status": result["task_status"]}


def coverage_inventory_rows() -> List[Dict[str, Any]]:
    """Build complete inventory rows for docs/tests (includes gated tools)."""
    ensure_tools_bootstrapped()
    catalog = registered_tool_catalog(detail="compact")
    tools = catalog.get("tools") if isinstance(catalog, dict) else []
    rows: List[Dict[str, Any]] = []
    if isinstance(tools, list):
        for row in tools:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "")
            if not name:
                continue
            surface = classify_tool_surface(name)
            entry: Dict[str, Any] = {
                "name": name,
                "category": row.get("category"),
                "description": row.get("description"),
                "surface": surface,
                "frontend": (
                    DEDICATED_UI_TOOLS.get(name)
                    if surface == "dedicated_ui"
                    else (
                        INTENTIONAL_OMIT_TOOLS.get(name)
                        if surface == "intentional_omit"
                        else "tools-runner/generic"
                    )
                ),
                "requires_confirmation": tool_requires_confirmation(name),
                "requires_bearer_auth": name in MUTATING_TOOLS,
            }
            if name == "market_depth_fetch":
                entry["gated"] = True
                entry["enable_env"] = row.get("enable_env") or MARKET_DEPTH_FETCH_ENV
                entry["enabled"] = row.get("enabled")
            rows.append(entry)
    rows.sort(key=lambda r: str(r.get("name") or ""))
    return rows
