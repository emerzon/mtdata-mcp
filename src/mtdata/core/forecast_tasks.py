"""MCP tools for forecast training task management and model management.

Provides tools for:
- Starting explicit training jobs (``forecast_train``)
- Polling task progress (``forecast_task_status``)
- Waiting on task completion (``forecast_task_wait``)
- Cancelling running tasks (``forecast_task_cancel``)
- Listing active tasks (``forecast_task_list``)
- Listing stored trained models (``forecast_models_list``)
- Deleting stored models (``forecast_models_delete``)
- Cleaning up stale stored models (``forecast_models_cleanup``)
"""

import logging
import math
import re
import time
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import build_pagination_meta

from ..forecast.requests import MAX_FORECAST_HORIZON
from ..shared.schema import (
    DetailLiteral,
    TimeframeLiteral,
    normalize_optional_symbol,
    validate_as_of_time_window,
)
from ..utils.coercion import exact_integer
from ..utils.time import format_epoch_utc
from ..utils.utils import validate_historical_range
from ._mcp_instance import mcp

logger = logging.getLogger(__name__)

DetailLevel = DetailLiteral
_PUBLIC_TASK_ERROR_LIMIT = 1_000
_FINAL = frozenset({"completed", "failed", "cancelled"})
# Longest wait for trainings to stop after they were cancelled.
_CANCEL_WAIT_SECONDS = 3.0


def _days(value: Any) -> Optional[float]:
    try:
        seconds = float(value)
    except Exception:
        return None
    return round(max(0.0, seconds) / 86400.0, 3)


def _duration(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Duration must be numeric.")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Duration must be numeric.") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError("Duration must be finite and nonnegative.")
    return number


def _inventory_page(limit: Any, offset: Any, *, operation: str) -> tuple[int, int] | Dict[str, Any]:
    try:
        count = exact_integer(limit)
        if not 1 <= count <= 500:
            raise ValueError
    except ValueError:
        return build_error_payload(
            "limit must be an integer between 1 and 500.",
            code=f"{operation}_invalid_limit", operation=operation,
        )
    try:
        start = exact_integer(offset)
        if start < 0:
            raise ValueError
    except ValueError:
        return build_error_payload(
            "offset must be a nonnegative integer.",
            code=f"{operation}_invalid_offset", operation=operation,
        )
    return count, start


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ForecastTrainRequest(BaseModel):
    """Request to start an explicit training job."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)

    symbol: str
    timeframe: TimeframeLiteral = "H1"
    method: str = Field(..., description="Forecast method name (e.g. nhits, tft, mlf_rf).")
    horizon: int = Field(12, ge=1, le=MAX_FORECAST_HORIZON)
    lookback: Optional[int] = Field(
        None,
        ge=1,
        description=(
            "Maximum historical bars to use for training after applying the "
            "requested time window."
        ),
    )
    as_of: Optional[str] = Field(
        None,
        description=(
            "Train on closed bars available at this historical reference time. "
            "Cannot be combined with start/end."
        ),
    )
    start: Optional[str] = Field(
        None,
        description=(
            "Optional start of the historical training range. Cannot be combined "
            "with as_of."
        ),
    )
    end: Optional[str] = Field(
        None,
        description=(
            "Optional end of the historical training range. Cannot be combined "
            "with as_of."
        ),
    )
    params: Optional[Dict[str, Any]] = None
    quantity: Literal["price", "return"] = Field(
        "price",
        description=(
            "Train a price-level or return target. Volatility uses the dedicated "
            "forecast_volatility_estimate tool and is not separately trainable."
        ),
    )
    wait: bool = Field(
        False,
        description=(
            "Wait for training to reach a terminal state and return the stored model. "
            "One-shot CLI execution enables this automatically; persistent MCP, Web "
            "API, and interactive CLI sessions default to background submission."
        ),
    )

    @field_validator("horizon", "lookback", mode="before")
    @classmethod
    def _whole_bars(cls, value: Any) -> Optional[int]:
        return None if value is None else exact_integer(value)

    @field_validator("params")
    @classmethod
    def _validate_seasonality(cls, params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if params is not None and params.get("seasonality") is not None:
            seasonality = exact_integer(params["seasonality"])
            if seasonality < 0:
                raise ValueError("seasonality must be a nonnegative integer.")
            return {**params, "seasonality": seasonality}
        return params

    @model_validator(mode="after")
    def _validate_time_window(self) -> "ForecastTrainRequest":
        validate_as_of_time_window(self.as_of, self.start, self.end)
        issue = validate_historical_range(self.start, self.end)
        if issue:
            raise ValueError(issue["error"])
        if self.as_of is not None:
            from ..forecast.common import future_as_of_error

            if error := future_as_of_error(self.as_of):
                raise ValueError(error)
        return self


class ForecastTaskStatusRequest(BaseModel):
    task_id: str = Field(..., description="Task ID returned by forecast_train or auto-training.")
    detail: DetailLevel = Field(
        "compact",
        description="Response detail level: 'compact' for summary fields or 'full' for expanded task details.",
    )


class ForecastTaskCancelRequest(BaseModel):
    task_id: str = Field(..., description="Task ID to cancel.")


_TaskDuration = Annotated[float, Field(ge=0.0, allow_inf_nan=False), BeforeValidator(_duration)]


class ForecastTaskCancelAllRequest(BaseModel):
    status_filter: Literal["all", "pending", "running"] = Field(
        "all",
        description="Active task status to cancel. Defaults to all pending and running tasks.",
    )
    method: Optional[str] = Field(None, description="Optional method filter.")
    data_scope: Optional[str] = Field(None, description="Optional data_scope filter such as EURUSD_H1.")
    since_minutes: Optional[_TaskDuration] = Field(
        None, description="Only cancel tasks created within this many minutes.",
    )
    dry_run: bool = Field(True, description="Preview matching tasks without cancelling them.")


class ForecastTaskWaitRequest(BaseModel):
    task_id: str = Field(..., description="Task ID returned by forecast_train or forecast_generate async mode.")
    timeout_seconds: _TaskDuration = Field(
        30.0,
        le=86_400.0,
        description=(
            "Seconds to wait for a terminal task state. Default 30 is a short "
            "poll, not a training budget; the maximum is 86400 (24 hours)."
        ),
    )
    detail: DetailLevel = Field(
        "compact",
        description="Response detail level: 'compact' for summary fields or 'full' for expanded task details.",
    )


class ForecastModelsDeleteRequest(BaseModel):
    model_id: str = Field(..., description="Model ID in format method/data_scope/params_hash.")
    dry_run: bool = Field(
        True,
        description=(
            "Preview the exact model without deleting it. Set false only after "
            "reviewing the preview."
        ),
    )
    confirm_model_id: Optional[str] = Field(
        None,
        description=(
            "Exact model ID confirmation required together with dry_run=false."
        ),
    )


class ForecastModelsCleanupRequest(BaseModel):
    older_than_days: Optional[_TaskDuration] = Field(
        None,
        description="Delete models idle for at least this many days. Omit to use the store TTL.",
    )
    method: Optional[str] = Field(None, description="Optional method filter.")
    adapter: Optional[str] = Field(
        None,
        description="Optional adapter-family filter such as statsforecast or sktime.",
    )
    dry_run: bool = Field(True, description="Preview matching models without deleting them.")
    detail: DetailLevel = Field(
        "compact",
        description="Response detail level: compact returns model IDs; full includes age and size fields.",
    )
    limit: Annotated[int, BeforeValidator(exact_integer)] = Field(
        10,
        ge=1,
        le=500,
        description=(
            "Maximum matching models targeted by this cleanup page. Preview and "
            "apply use the same deterministic model IDs."
        ),
    )
    offset: Annotated[int, BeforeValidator(exact_integer)] = Field(
        0,
        ge=0,
        description="Zero-based offset into deterministic model-id order.",
    )


# ---------------------------------------------------------------------------
# Payload shaping helpers
# ---------------------------------------------------------------------------

def _detail_mode(value: Any) -> DetailLevel:
    return "full" if str(value or "compact").strip().lower() == "full" else "compact"


def _adapter_method(method: Any) -> str:
    """Return the execution adapter without replacing the public method identity."""
    method_name = str(method or "").strip()
    if not method_name:
        return method_name
    try:
        method_class = _get_registry().get_class(method_name)
    except Exception:
        return method_name
    explicit = str(
        getattr(method_class, "CAPABILITY_ADAPTER_METHOD", "") or ""
    ).strip()
    if explicit:
        return explicit
    selector_key = str(
        getattr(method_class, "CAPABILITY_SELECTOR_KEY", "") or ""
    ).strip()
    execution_library = str(
        getattr(method_class, "CAPABILITY_EXECUTION_LIBRARY", "") or ""
    ).strip()
    if selector_key and execution_library:
        return execution_library
    return method_name


def _split_model_data_scope(scope: Any) -> tuple[str, str]:
    text = str(scope or "").strip()
    if "_" not in text:
        return text, ""
    symbol, timeframe = text.rsplit("_", 1)
    return symbol, timeframe


def _model_matches_inventory_filters(
    handle: Any,
    *,
    adapter: Optional[str] = None,
    data_scope: Optional[str] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
) -> bool:
    if adapter and _adapter_method(getattr(handle, "method", "")) != str(adapter):
        return False
    scope = str(getattr(handle, "data_scope", "") or "")
    if data_scope and scope != str(data_scope).strip():
        return False
    scope_symbol, scope_timeframe = _split_model_data_scope(scope)
    if symbol:
        wanted = str(symbol).strip().upper()
        if scope_symbol.upper() != wanted:
            return False
    if timeframe:
        wanted_tf = str(timeframe).strip().upper()
        if scope_timeframe.upper() != wanted_tf:
            return False
    return True


def _task_matches_filters(
    task: Any,
    *,
    method: Optional[str] = None,
    adapter: Optional[str] = None,
    data_scope: Optional[str] = None,
    since_minutes: Optional[float] = None,
    as_of: Optional[float] = None,
) -> bool:
    if method and str(getattr(task, "method", "")) != str(method):
        return False
    if adapter and _adapter_method(getattr(task, "method", "")) != str(adapter):
        return False
    if data_scope and str(getattr(task, "data_scope", "")) != str(data_scope):
        return False
    if since_minutes is not None:
        created_at = getattr(task, "created_at", None)
        if isinstance(created_at, bool):
            return False
        try:
            age = (time.time() if as_of is None else as_of) - float(created_at)
            return 0 <= age <= float(since_minutes) * 60.0
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _load_problem(handle: Any, store: Any) -> Optional[str]:
    """Why a stored model cannot be used at all, or None."""
    try:
        return _get_registry().get(handle.method).artifact_problem(store.model_path(handle))
    except ValueError:
        return f"The method '{handle.method}' does not exist any more."
    except OSError as exc:
        return f"The file of the model cannot be read: {exc}"


def _model_payload(handle: Any, *, detail: DetailLevel) -> Dict[str, Any]:
    """What the tools say about a stored model."""
    from ..forecast.training import training_end, usable_until

    store = _get_model_store()
    metadata = dict(handle.metadata)
    request = metadata.pop("reuse_request", None) or {}
    fingerprint = metadata.pop("compatibility_fingerprint", None) or {}
    context = metadata.get("training_context") or {}
    problem = _load_problem(handle, store)
    payload: Dict[str, Any] = {
        "model_id": handle.model_id,
        "method": handle.method,
        "adapter_method": _adapter_method(handle.method),
        "data_scope": handle.data_scope,
        "training_end": training_end(handle),
        "training_bars": context.get("target_points"),
        "training_window_mode": context.get("training_window_mode"),
        "usable_until": usable_until(handle) if problem is None else None,
        "problem": problem,
        "horizon": request.get("horizon"),
        "lookback": request.get("lookback"),
        "seasonality": fingerprint.get("seasonality"),
        "created_at": format_epoch_utc(handle.created_at),
        "source_task_id": metadata.get("source_task_id"),
    }
    try:
        info = store.describe_model(handle, include_size=detail == "full")
    except (OSError, ValueError) as exc:
        logger.warning("Model store describe failed for %s: %s", handle.model_id, exc, exc_info=True)
        payload["problem"] = str(exc)
    else:
        payload.update({
            "last_used": format_epoch_utc(info["last_used"]),
            "age_days": _days(info["age_seconds"]),
            "idle_days": _days(info["idle_seconds"]),
            "expires_in_days": _days(info["expires_in_seconds"]),
            "expired": info["expired"],
        })
        if detail == "full":
            payload.update({key: info[key] for key in ("size_bytes", "file_count", "model_dir")})
    if detail == "full":
        payload.update({
            "params_hash": handle.params_hash,
            "metadata": metadata,
            "compatibility_fingerprint": fingerprint,
            "reuse_request": {**request, "model_id": handle.model_id, "model_cache": "require_existing"},
        })
    return {key: value for key, value in payload.items() if value is not None}


def _model_store_status(handle: Any) -> str:
    """Whether a model is still there: present, expired, missing, or unknown if the store cannot tell."""
    try:
        info = _get_model_store().describe_model(handle, include_size=False)
    except FileNotFoundError:
        return "missing"
    except Exception as exc:
        logger.warning("Model store state lookup failed for %s: %s", handle.model_id, exc, exc_info=True)
        return "unknown"
    return "expired" if info["expired"] else "present"


def _model_deletion_preview(handle: Any, store: Any) -> Dict[str, Any]:
    info = store.describe_model(handle)
    created_at = info.get("created_at", getattr(handle, "created_at", None))
    last_used = info.get("last_used")
    return {
        "model_id": handle.model_id,
        "method": handle.method,
        "adapter_method": _adapter_method(handle.method),
        "data_scope": handle.data_scope,
        "params_hash": handle.params_hash,
        "created_at": format_epoch_utc(created_at) or created_at,
        "last_used": format_epoch_utc(last_used) or last_used,
        "age_days": _days(info.get("age_seconds")),
        "idle_days": _days(info.get("idle_seconds")),
        "size_bytes": int(info.get("size_bytes") or 0),
        "file_count": int(info.get("file_count") or 0),
        "expired": bool(info.get("expired")),
    }


def _recent_completed_model_tasks(
    *,
    method: Optional[str] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    try:
        tasks = _get_task_manager().list_tasks(status="completed")
    except Exception as exc:
        logger.error("Forecast task manager list_tasks failed: %s", exc, exc_info=True)
        return [
            {
                "error": "forecast_task_manager_unavailable",
                "message": str(exc),
            }
        ]

    rows: List[Dict[str, Any]] = []
    for task in tasks:
        handle = getattr(task, "result", None)
        if handle is None:
            continue
        if method and getattr(handle, "method", None) != method:
            continue
        row = {
            "task_id": task.task_id,
            "model_id": handle.model_id,
            "completed_at": format_epoch_utc(task.completed_at),
            "model_store_status": _model_store_status(handle),
        }
        rows.append(row)
        if len(rows) >= max(1, int(limit)):
            break
    return rows


def _public_task_error(value: Any) -> str:
    """Project current and legacy task diagnostics to a concise public summary."""
    from ..forecast.task_manager import scrub_local_paths

    text = str(value or "Forecast training failed.").strip()
    for marker in ("\nWorker traceback:", "\nTraceback", "\nWorker diagnostic tail:"):
        text = text.split(marker, 1)[0]
    text = " ".join(text.split())
    text = scrub_local_paths(text)
    if len(text) > _PUBLIC_TASK_ERROR_LIMIT:
        text = text[: _PUBLIC_TASK_ERROR_LIMIT - 3].rstrip() + "..."
    return text


def _task_error_type(value: Any) -> Optional[str]:
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*):\s", str(value or ""))
    return match.group(1) if match else None


def _failure_guidance(error: str) -> Dict[str, Any]:
    """What to do about a training that failed."""
    from ..forecast.job_store import ABANDONED

    if error == ABANDONED:
        return {
            "error_code": "forecast_task_orphaned",
            "remediation": (
                "Submit the training again from a program that stays open until it has finished: an interactive "
                "mtdata-cli shell, an MCP server, or the Web API."
            ),
            "related_tools": ["forecast_train", "forecast_task_wait"],
        }
    return {"remediation": "Correct the reported training parameters or dependency issue, then resubmit the task."}


def _mark_terminal_task_failure(payload: Dict[str, Any], task: Any) -> None:
    if task.status == "failed":
        payload.update(
            {
                "success": False,
                "error_code": "forecast_training_failed",
                "error": _public_task_error(getattr(task, "error", None)),
            }
        )
    elif task.status == "cancelled":
        payload.update(
            {
                "success": False,
                "error_code": "forecast_training_cancelled",
                "error": task.error or "Forecast training was cancelled.",
            }
        )


def _task_payload(task: Any, *, detail: DetailLevel, runtime: Dict[str, Any]) -> Dict[str, Any]:
    """What every task tool says about a job."""
    running_since = task.started_at or task.created_at
    payload = {
        "task_id": task.task_id,
        "method": task.method,
        "adapter_method": _adapter_method(task.method),
        "data_scope": task.data_scope,
        "status": task.status,
        "stage": task.stage if task.status == "running" else None,
        "queue_position": runtime.get("queue_positions", {}).get(task.task_id),
        "elapsed_seconds": round((task.completed_at or time.time()) - running_since, 1),
        "cancel_requested": task.cancel_requested,
        "timezone": "UTC",
        "created_at": format_epoch_utc(task.created_at),
        "started_at": format_epoch_utc(task.started_at),
        "completed_at": format_epoch_utc(task.completed_at),
        "pid": task.pid,
        "training_category": _training_category(task.method),
        "params_hash": task.params_hash if detail == "full" else None,
    }
    if task.result is not None:
        payload["model_id"] = task.result.model_id
        payload["model_store_status"] = _model_store_status(task.result)
        if detail == "full":
            payload["result"] = _model_payload(task.result, detail="full")
    return {key: value for key, value in payload.items() if value is not None}


def _training_category(method: Any) -> Optional[str]:
    try:
        return str(_get_registry().get_method_info(str(method))["training_category"])
    except Exception:
        return None


def _task_not_found(task_id: str, *, operation: str) -> Dict[str, Any]:
    return {
        **build_error_payload(f"Task '{task_id}' not found.", code="forecast_task_not_found", operation=operation),
        "task_id": task_id,
    }


def _use_of_new_model(model: Any, store_status: str) -> Dict[str, Any]:
    """What a training was good for."""
    from ..forecast.training import usable_until

    if store_status != "present":
        return {"message": {
            "missing": "Training completed, but the stored model is gone. Train it again.",
            "expired": "Training completed, but the stored model has expired. Train it again.",
        }.get(store_status, "Training completed, but the model store could not be read. Ask forecast_task_status again.")}
    until = usable_until(model)
    use = "Training complete. forecast_generate uses this model for the same settings"
    if until is None:
        return {"message": f"{use} and the same part of the history."}
    return {"usable_until": until, "message": f"{use}, at least until {until}. Newer bars can outdate it then."}


def _task_status_payload(task: Any, *, detail: DetailLevel, runtime: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"success": True, "detail": detail, "status": task.status}
    if task.forecast:
        payload["forecast_answer"] = task.forecast
    payload.update(_task_payload(task, detail=detail, runtime=runtime))
    if task.status == "completed" and task.result is not None:
        payload.update(_use_of_new_model(task.result, payload["model_store_status"]))
    if task.status == "failed" and task.error:
        public_error = _public_task_error(task.error)
        payload["task_error"] = public_error
        payload["task_error_code"] = "forecast_training_failed"
        error_type = _task_error_type(public_error)
        if error_type:
            payload["task_error_type"] = error_type
        payload.update(_failure_guidance(public_error))
    if detail == "full":
        payload["runtime"] = {key: runtime.get(key) for key in ("workers", "queue")}
    return payload


def _task_list_item_payload(task: Any, *, detail: DetailLevel, runtime: Dict[str, Any]) -> Dict[str, Any]:
    payload = _task_payload(task, detail=detail, runtime=runtime)
    if task.error:
        payload["error"] = _public_task_error(task.error)
        if task.status == "failed":
            payload.update(_failure_guidance(payload["error"]))
    return payload


# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------

def _get_task_manager():
    from ..forecast.task_manager import get_task_manager
    return get_task_manager()


def _get_model_store():
    from ..forecast.model_store import model_store
    return model_store


def _get_registry():
    from ..forecast.forecast_registry import ForecastRegistry
    return ForecastRegistry


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def forecast_train(request: ForecastTrainRequest) -> Dict[str, Any]:
    """Start training, optionally waiting for the stored model artifact."""
    def _execute() -> Dict[str, Any]:
        from ..forecast.capabilities import resolve_capability_request
        from ..forecast.forecast_engine import build_training_spec
        from ..forecast.forecast_validation import (
            find_forecast_method_row,
            forecast_method_resolution_error,
        )
        from ..utils.mt5 import ensure_mt5_connection_or_raise

        method_error = forecast_method_resolution_error(request.method)
        if method_error is not None:
            details = {"method": request.method}
            if method_error.get("unavailable_reason") not in (None, ""):
                details["unavailable_reason"] = method_error["unavailable_reason"]
            if method_error.get("required_packages"):
                details["required_packages"] = list(method_error["required_packages"])
            return build_error_payload(
                method_error["error"],
                code=str(method_error.get("error_code") or "invalid_method"),
                operation="forecast_train",
                details=details,
                related_tools=["forecast_list_methods"],
            )

        catalog_row = find_forecast_method_row(request.method) or {}
        resolved_method = str(catalog_row.get("method") or request.method)
        training_params = request.params
        registry = _get_registry()
        try:
            registered_info = registry.get_method_info(resolved_method)
        except (ImportError, ValueError):
            _, resolved_method, resolved_params = resolve_capability_request(
                library="native",
                method=resolved_method,
                params=request.params,
            )
            training_params = resolved_params or request.params
            registered_info = registry.get_method_info(resolved_method)
        if registered_info.get("supports_training") is not True:
            return build_error_payload(
                f"Method '{resolved_method}' does not support separate training.",
                code="forecast_training_unsupported", operation="forecast_train",
                details={"method": resolved_method}, related_tools=["forecast_list_methods"],
            )

        ensure_mt5_connection_or_raise()
        tm = _get_task_manager()
        spec = build_training_spec(
            symbol=request.symbol,
            timeframe=request.timeframe,
            method=resolved_method,
            horizon=request.horizon,
            lookback=request.lookback,
            as_of=request.as_of,
            start=request.start,
            end=request.end,
            params=training_params,
            quantity=request.quantity,
        )
        task_id, submitted = tm.submit(spec)
        task = tm.get_status(task_id)
        while request.wait and (task is None or task.status not in _FINAL):
            task = tm.wait_for_status(task_id, timeout_seconds=30.0)
            if task is None:
                break
        if task is None:
            return build_error_payload(
                f"Training task '{task_id}' was not found after submission.",
                code="forecast_task_not_found", operation="forecast_train",
                details={"task_id": task_id},
            )
        payload = _task_status_payload(
            task,
            detail="compact",
            runtime=tm.runtime_snapshot(),
        )
        payload["training_window"] = spec.window
        if resolved_method != request.method:
            payload["requested_method"] = request.method
        if spec.data_scope != f"{request.symbol}_{request.timeframe}":
            payload["symbol_requested"] = request.symbol
        if request.wait:
            payload["foreground_wait"] = True
        if task.status in _FINAL:
            _mark_terminal_task_failure(payload, task)
            return payload
        state = "running" if task.status == "running" else "queued"
        prefix = "Training task" if submitted else "Existing training task"
        payload["message"] = (
            f"{prefix} {state}. Poll forecast_task_status or use forecast_task_wait "
            "to observe completion from the same long-lived process."
        )
        payload["process_lifetime_warning"] = (
            "Tasks run in the submitting process. For CLI use, submit and poll from "
            "an interactive mtdata-cli shell; MCP and Web API servers remain active "
            "while running. Set wait=true when the caller must remain attached until "
            "the model is stored."
        )
        return payload

    return run_logged_operation(
        logger,
        operation="forecast_train",
        func=_execute,
        symbol=request.symbol,
        timeframe=request.timeframe,
        method=request.method,
    )


@mcp.tool()
def forecast_task_status(request: ForecastTaskStatusRequest) -> Dict[str, Any]:
    """Get the current status and progress of a forecast training task.

    Returns task status, progress, and completion info.
    Use ``detail='full'`` for expanded task/result metadata.
    """
    def _execute() -> Dict[str, Any]:
        detail_mode = _detail_mode(request.detail)
        tm = _get_task_manager()
        task = tm.get_status(request.task_id)
        if task is None:
            return _task_not_found(request.task_id, operation="forecast_task_status")
        return _task_status_payload(
            task,
            detail=detail_mode,
            runtime=tm.runtime_snapshot(),
        )

    return run_logged_operation(
        logger,
        operation="forecast_task_status",
        func=_execute,
        task_id=request.task_id,
        detail=request.detail,
    )


@mcp.tool()
def forecast_task_cancel(request: ForecastTaskCancelRequest) -> Dict[str, Any]:
    """Cancel a forecast training task that waits or runs, also one of another program."""
    def _execute() -> Dict[str, Any]:
        tm = _get_task_manager()
        task = tm.get_status(request.task_id)
        if task is None:
            return _task_not_found(request.task_id, operation="forecast_task_cancel")
        if task.status in _FINAL:
            return build_error_payload(
                f"The training has already ended: {task.status}.",
                code="forecast_task_cancel_failed",
                operation="forecast_task_cancel",
                details={"task_id": request.task_id, "status": task.status},
            )
        tm.cancel(request.task_id)
        task = tm.wait_for_status(request.task_id, timeout_seconds=_CANCEL_WAIT_SECONDS, poll_interval=0.05)
        status = task.status if task is not None else "not_found"
        if status in ("pending", "running"):
            status, message = "cancelling", (
                "The program that runs this training has been asked to stop it. forecast_task_wait tells when it has."
            )
        elif status == "cancelled":
            message = "The training was cancelled."
        else:
            message = f"The training ended before it could be cancelled: {status}."
        return {"success": True, "task_id": request.task_id, "status": status, "message": message}

    return run_logged_operation(
        logger,
        operation="forecast_task_cancel",
        func=_execute,
        task_id=request.task_id,
    )


@mcp.tool()
def forecast_task_cancel_all(request: ForecastTaskCancelAllRequest) -> Dict[str, Any]:
    """Preview or cancel matching forecast training tasks that wait or run.

    ``cancelled`` counts tasks that have ended by it, ``active_remaining`` those
    that are still stopping.
    """
    def _execute() -> Dict[str, Any]:
        status_value = str(request.status_filter or "all").strip().lower()
        if status_value not in {"all", "pending", "running"}:
            return build_error_payload(
                "forecast_task_cancel_all supports status_filter=all, pending, or running.",
                code="forecast_task_cancel_all_invalid_status",
                operation="forecast_task_cancel_all",
            )
        tm = _get_task_manager()
        as_of = time.time()
        tasks = [
            task
            for task in tm.list_tasks(status=None if status_value == "all" else status_value)
            if task.status in {"pending", "running"}
            if _task_matches_filters(
                task,
                method=request.method,
                data_scope=request.data_scope,
                since_minutes=request.since_minutes,
                as_of=as_of,
            )
        ]
        matches = [
            {
                "task_id": task.task_id,
                "method": task.method,
                "data_scope": task.data_scope,
                "status": task.status,
                "created_at": format_epoch_utc(getattr(task, "created_at", None))
                or getattr(task, "created_at", None),
                "timezone": "UTC",
            }
            for task in tasks
        ]
        if not request.dry_run:
            for task in tasks:
                tm.cancel(task.task_id)
            deadline = time.monotonic() + _CANCEL_WAIT_SECONDS
            for match in matches:
                latest = tm.wait_for_status(
                    match["task_id"], timeout_seconds=max(0.0, deadline - time.monotonic()), poll_interval=0.05,
                )
                match["status"] = latest.status if latest is not None else "not_found"
        out = {
            "success": True,
            "dry_run": bool(request.dry_run),
            "status_filter": status_value,
            "method": request.method,
            "data_scope": request.data_scope,
            "since_minutes": request.since_minutes,
            "matched": len(matches),
            "cancelled": sum(match["status"] == "cancelled" for match in matches),
            "tasks": matches,
        }
        if not request.dry_run:
            out["active_remaining"] = sum(match["status"] in ("pending", "running") for match in matches)
            if out["active_remaining"]:
                out["remediation"] = (
                    "Some trainings are still stopping. forecast_task_wait tells when they have ended."
                )
        return out

    return run_logged_operation(
        logger,
        operation="forecast_task_cancel_all",
        func=_execute,
        status_filter=request.status_filter,
        method=request.method,
        dry_run=request.dry_run,
    )


@mcp.tool()
def forecast_task_wait(request: ForecastTaskWaitRequest) -> Dict[str, Any]:
    """Wait for a forecast training task to complete or timeout."""
    def _execute() -> Dict[str, Any]:
        detail_mode = _detail_mode(request.detail)
        tm = _get_task_manager()
        task = tm.wait_for_status(request.task_id, timeout_seconds=request.timeout_seconds)
        if task is None:
            return _task_not_found(request.task_id, operation="forecast_task_wait")
        payload = _task_status_payload(
            task,
            detail=detail_mode,
            runtime=tm.runtime_snapshot(),
        )
        payload["wait_timeout_seconds"] = request.timeout_seconds
        if task.status not in _FINAL:
            payload["task_status"] = task.status
            payload["status"] = "timeout"
            payload["success"] = False
            payload["timeout"] = True
            payload["error_code"] = "forecast_task_wait_timeout"
            payload["error"] = (
                f"Wait timed out after {request.timeout_seconds} seconds while task "
                f"remains {task.status}."
            )
        else:
            _mark_terminal_task_failure(payload, task)
        return payload

    return run_logged_operation(
        logger,
        operation="forecast_task_wait",
        func=_execute,
        task_id=request.task_id,
        timeout_seconds=request.timeout_seconds,
        detail=request.detail,
    )


@mcp.tool()
def forecast_task_list(
    status_filter: Literal["all", "pending", "running", "completed", "failed", "cancelled"] = "all",
    since_minutes: Annotated[Optional[float], Field(ge=0.0)] = None,
    method: Optional[str] = None,
    adapter: Optional[str] = None,
    data_scope: Optional[str] = None,
    detail: DetailLevel = "compact",
    limit: Annotated[int, Field(ge=1, le=500)] = 50,
    offset: Annotated[int, Field(ge=0)] = 0,
) -> Dict[str, Any]:
    """List active and recent forecast training tasks.

    Optionally filter by status, public method, adapter family, data_scope, or
    recent creation window.
    Results are ordered newest first and paged with ``limit``/``offset``.
    Use ``detail='full'`` for expanded progress and result payloads.
    """
    def _execute() -> Dict[str, Any]:
        detail_mode = _detail_mode(detail)
        try:
            since = _duration(since_minutes) if since_minutes is not None else None
        except ValueError:
            return build_error_payload(
                "since_minutes must be finite and >= 0.",
                code="forecast_task_list_invalid_since",
                operation="forecast_task_list",
            )
        page = _inventory_page(limit, offset, operation="forecast_task_list")
        if isinstance(page, dict):
            return page
        count, start = page
        tm = _get_task_manager()
        runtime = tm.runtime_snapshot()
        as_of = time.time()
        matching_tasks = [
            task
            for task in tm.list_tasks(status=None if status_filter == "all" else status_filter)
            if _task_matches_filters(
                task,
                method=method,
                adapter=adapter,
                data_scope=data_scope,
                since_minutes=since,
                as_of=as_of,
            )
        ]
        total_count = len(matching_tasks)
        tasks = matching_tasks[start : start + count]
        items = [
            _task_list_item_payload(task, detail=detail_mode, runtime=runtime)
            for task in tasks
        ]
        summary: Dict[str, int] = {}
        for item in items:
            status = str(item.get("status") or "unknown")
            summary[status] = summary.get(status, 0) + 1
        out = {
            "success": True,
            "detail": detail_mode,
            "count": len(items),
            "pagination": build_pagination_meta(
                total=total_count,
                returned=len(items),
                limit=count,
                offset=start,
            ),
            "summary": summary,
            "tasks": items,
            "row_key": "tasks",
        }
        filters = {
            key: value
            for key, value in {
                "status_filter": None if status_filter == "all" else status_filter,
                "since_minutes": since,
                "method": method,
                "adapter": adapter,
                "data_scope": data_scope,
            }.items()
            if value is not None
        }
        if filters or detail_mode == "full":
            out["filters"] = filters
        queue = dict(runtime.get("queue") or {})
        if detail_mode != "full":
            queue.pop("status_counts", None)
        out["runtime"] = {"workers": runtime.get("workers"), "queue": queue}
        if not items:
            if status_filter != "all":
                out["message"] = f"No forecast tasks matched status_filter={status_filter!r}."
            else:
                out["message"] = "No forecast tasks found."
            out["hint"] = (
                "Create tasks with forecast_train (interactive shell, MCP, or "
                "Web API can submit without waiting). status_filter values: "
                "pending,running,completed,failed,cancelled."
            )
        return out

    return run_logged_operation(
        logger,
        operation="forecast_task_list",
        func=_execute,
        status_filter=status_filter,
        since_minutes=since_minutes,
        method=method,
        adapter=adapter,
        data_scope=data_scope,
        detail=detail,
        limit=limit,
        offset=offset,
    )


@mcp.tool()
def forecast_models_list(
    method: Optional[str] = None,
    adapter: Optional[str] = None,
    data_scope: Optional[str] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[TimeframeLiteral] = None,
    detail: DetailLevel = "compact",
    limit: Annotated[int, Field(ge=1, le=500)] = 10,
    offset: Annotated[int, Field(ge=0)] = 0,
) -> Dict[str, Any]:
    """List usable stored trained forecast models.

    Optionally filter by public method name (for example sf_naive), adapter
    family (for example statsforecast), data_scope, symbol, or timeframe.
    Expired models are left out; a dry run of ``forecast_models_cleanup`` shows
    them. ``usable_until`` is the first time at which newer bars can make a model
    useless, and ``problem`` says why one cannot be loaded.
    ``detail='standard'`` adds method, data_scope, creation time, and the history
    that the model learned from.
    Use ``detail='full'`` for stored model metadata.
    Results use deterministic model-id ordering and are paged with
    ``limit``/``offset``. The default returns at most ten rows; pass
    ``limit=50`` (or another explicit cap) for a larger page.
    """
    def _execute() -> Dict[str, Any]:
        detail_mode = _detail_mode(detail)
        controls = _inventory_page(limit, offset, operation="forecast_models_list")
        if isinstance(controls, dict):
            return controls
        count, start = controls
        store = _get_model_store()
        wanted_symbol = normalize_optional_symbol(symbol)
        handles = store.list_models(method=method)
        all_handles = store.list_models(method=method, include_expired=True)
        handles = [
            handle
            for handle in handles
            if _model_matches_inventory_filters(
                handle,
                adapter=adapter,
                data_scope=data_scope,
                symbol=wanted_symbol,
                timeframe=timeframe,
            )
        ]
        all_handles = [
            handle
            for handle in all_handles
            if _model_matches_inventory_filters(
                handle,
                adapter=adapter,
                data_scope=data_scope,
                symbol=wanted_symbol,
                timeframe=timeframe,
            )
        ]
        handles = sorted(handles, key=lambda handle: str(handle.model_id))
        total_count = len(handles)
        page = handles[start : start + count]
        items = [_model_payload(handle, detail=detail_mode) for handle in page]
        out = {
            "success": True,
            "detail": detail_mode,
            "count": len(items),
            "pagination": build_pagination_meta(
                total=total_count,
                returned=len(items),
                limit=count,
                offset=start,
            ),
            "models": items,
            "row_key": "models",
            "expired_models_hidden": max(0, len(all_handles) - len(handles)),
        }
        count_by_method: Dict[str, int] = {}
        for handle in handles:
            method_name = str(getattr(handle, "method", "") or "unknown")
            count_by_method[method_name] = count_by_method.get(method_name, 0) + 1
        out["count_by_method"] = dict(sorted(count_by_method.items()))
        filters = {
            key: value
            for key, value in {
                "method": method,
                "adapter": adapter,
                "data_scope": data_scope,
                "symbol": wanted_symbol,
                "timeframe": timeframe,
            }.items()
            if value is not None
        }
        if filters or detail_mode == "full":
            out["filters"] = filters
        if out["expired_models_hidden"]:
            out["expired_models_hint"] = (
                "Use forecast_models_cleanup with dry_run=true to inspect expired artifacts."
            )
        if not items:
            out["model_store"] = {
                "path": str(getattr(store, "root", "")),
                "ttl_days": _days(getattr(store, "ttl_seconds", 0.0)),
                "models_cached": total_count,
            }
            if total_count > 0:
                last_offset = int(out["pagination"]["suggested_offset"])
                out["message"] = (
                    f"No models are present on the requested page at offset={start}; "
                    f"{total_count} model(s) match the current filters."
                )
                out["hint"] = (
                    f"Use offset={last_offset} for the last populated page, or offset=0 "
                    "to restart pagination."
                )
            elif method:
                out["message"] = f"No stored forecast models matched method={method!r}."
            elif adapter:
                out["message"] = (
                    f"No stored forecast models matched adapter={adapter!r}."
                )
            elif data_scope:
                out["message"] = (
                    f"No stored forecast models matched data_scope={data_scope!r}."
                )
            elif wanted_symbol or timeframe:
                out["message"] = (
                    "No stored forecast models matched "
                    + ", ".join(
                        part
                        for part in (
                            None if wanted_symbol is None else f"symbol={wanted_symbol!r}",
                            None if timeframe is None else f"timeframe={timeframe!r}",
                        )
                        if part
                    )
                    + "."
                )
            else:
                out["message"] = (
                    "No stored forecast models found. Trainable methods persist "
                    "artifacts here after forecast_train or async forecast_generate."
                )
            if total_count == 0:
                out["hint"] = (
                    "Use forecast_train to create a model, or run forecast_list_methods "
                    "with profile=all and supports_training=true to inspect trainable methods."
                )
                out["actions"] = [
                    "mtdata-cli forecast_list_methods --profile all --supports_training true",
                    "mtdata-cli forecast_train --help",
                ]
                out["related_tools"] = [
                    "forecast_train",
                    "forecast_list_methods",
                    "forecast_models_cleanup",
                ]
                recent_tasks = _recent_completed_model_tasks(method=method)
                if recent_tasks:
                    out["recent_completed_tasks"] = recent_tasks
        return out

    return run_logged_operation(
        logger,
        operation="forecast_models_list",
        func=_execute,
        method=method,
        adapter=adapter,
        data_scope=data_scope,
        symbol=symbol,
        timeframe=timeframe,
        detail=detail,
        limit=limit,
        offset=offset,
    )


@mcp.tool()
def forecast_models_delete(request: ForecastModelsDeleteRequest) -> Dict[str, Any]:
    """Preview or permanently delete one stored trained forecast model."""
    def _execute() -> Dict[str, Any]:
        store = _get_model_store()
        handle = next(
            (
                candidate
                for candidate in store.list_models(include_expired=True)
                if str(getattr(candidate, "model_id", "")) == request.model_id
            ),
            None,
        )
        if handle is None:
            out = build_error_payload(
                f"Model '{request.model_id}' not found.",
                code="forecast_model_not_found",
                operation="forecast_models_delete",
            )
            out["model_id"] = request.model_id
            out["dry_run"] = bool(request.dry_run)
            out["deleted"] = False
            return out

        preview = _model_deletion_preview(handle, store)
        if request.dry_run:
            return {
                "success": True,
                "model_id": request.model_id,
                "dry_run": True,
                "deleted": False,
                "model": preview,
                "confirmation_required": True,
                "confirmation_field": "confirm_model_id",
                "irreversible": True,
                "message": (
                    "Preview only; no model was deleted. Re-run with dry_run=false "
                    "and confirm_model_id set to this exact model_id."
                ),
            }

        confirmed_id = str(request.confirm_model_id or "")
        if confirmed_id != request.model_id:
            code = (
                "forecast_model_confirmation_required"
                if not confirmed_id
                else "forecast_model_confirmation_mismatch"
            )
            out = build_error_payload(
                (
                    "Permanent model deletion requires confirm_model_id to match "
                    "model_id exactly."
                ),
                code=code,
                operation="forecast_models_delete",
                details={
                    "model_id": request.model_id,
                    "confirm_model_id": request.confirm_model_id,
                },
                remediation=(
                    "Review the model preview, then set dry_run=false and pass the "
                    "same full model ID in confirm_model_id."
                ),
            )
            out["model_id"] = request.model_id
            out["dry_run"] = False
            out["deleted"] = False
            out["model"] = preview
            return out

        deleted = store.delete(request.model_id)
        if deleted:
            return {
                "success": True,
                "model_id": request.model_id,
                "dry_run": False,
                "deleted": True,
                "model": preview,
                "irreversible": True,
                "message": f"Model '{request.model_id}' deleted.",
            }
        out = build_error_payload(
            f"Model '{request.model_id}' not found.",
            code="forecast_model_not_found",
            operation="forecast_models_delete",
        )
        out["model_id"] = request.model_id
        out["dry_run"] = False
        out["deleted"] = False
        return out

    return run_logged_operation(
        logger,
        operation="forecast_models_delete",
        func=_execute,
        model_id=request.model_id,
        dry_run=request.dry_run,
    )


@mcp.tool()
def forecast_models_cleanup(request: ForecastModelsCleanupRequest) -> Dict[str, Any]:
    """Preview or delete stale stored forecast models.

    Candidate output is deterministically paged with ``limit`` and ``offset``;
    a non-dry-run cleanup targets only the IDs returned by that page.
    Unverified ages are skipped and reported separately.
    """
    def _execute() -> Dict[str, Any]:
        detail_mode = _detail_mode(request.detail)
        store = _get_model_store()
        handles = store.list_models(method=request.method, include_expired=True)
        if request.adapter:
            handles = [
                handle for handle in handles
                if _adapter_method(handle.method) == str(request.adapter)
            ]
        generated_at = time.time()
        matches = []
        unverified = []
        usage_at_selection = {}
        for handle in handles:
            try:
                info = store.describe_model(handle, include_size=detail_mode == "full")
                if not isinstance(info, dict):
                    raise ValueError("Missing model description")
                if request.older_than_days is None:
                    matched = info.get("expired")
                    if not isinstance(matched, bool):
                        raise ValueError("Unknown TTL status")
                    reason = "expired_by_ttl"
                else:
                    idle = info.get("idle_seconds")
                    if isinstance(idle, bool) or not 0 <= float(idle) < math.inf:
                        raise ValueError("Invalid model idle age")
                    matched = float(idle) >= request.older_than_days * 86400.0
                    reason = "idle_age"
            except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
                unverified.append(handle.model_id)
                continue
            if not matched:
                continue
            usage_at_selection[handle.model_id] = (info.get("created_at"), info.get("last_used"))
            row: Dict[str, Any] = {
                "model_id": handle.model_id,
                "method": handle.method,
                "adapter_method": _adapter_method(handle.method),
                "reason": reason,
            }
            if detail_mode == "full":
                row.update(
                    {
                        "data_scope": handle.data_scope,
                        "created_at": format_epoch_utc(info.get("created_at")),
                        "last_used": format_epoch_utc(info.get("last_used")),
                        "age_days": _days(info.get("age_seconds")),
                        "idle_days": _days(info.get("idle_seconds")),
                        "expires_in_days": _days(info.get("expires_in_seconds")),
                        "size_bytes": int(info.get("size_bytes") or 0),
                    }
                )
            matches.append(row)

        matches = sorted(matches, key=lambda row: str(row.get("model_id") or ""))
        total_matches = len(matches)
        preview = matches[int(request.offset) : int(request.offset) + int(request.limit)]
        deleted = 0
        failed = []
        if not request.dry_run:
            for row in preview:
                model_id = row["model_id"]
                try:
                    row["deleted"] = bool(store.delete(model_id, expected_usage=usage_at_selection[model_id]))
                except (OSError, RuntimeError):
                    logger.warning("Model cleanup failed for %s", model_id, exc_info=True)
                    row["deleted"] = False
                if row["deleted"]:
                    deleted += 1
                else:
                    failed.append(model_id)

        result = {
            "success": True,
            "detail": detail_mode,
            "dry_run": bool(request.dry_run),
            "method": request.method,
            "adapter": request.adapter,
            "older_than_days": request.older_than_days,
            "ttl_days": _days(getattr(store, "ttl_seconds", 0.0)),
            "matched": total_matches,
            "deleted": deleted,
            "count": len(preview),
            "models": preview,
            "row_key": "models",
            "pagination": build_pagination_meta(
                total=total_matches,
                returned=len(preview),
                limit=int(request.limit),
                offset=int(request.offset),
            ),
            "generated_at": format_epoch_utc(generated_at),
        }
        if unverified:
            result["unverified_count"] = len(unverified)
            result["unverified_examples"] = sorted(unverified)[:10]
        if failed or unverified:
            issues = []
            if unverified:
                issues.append(f"Could not verify cleanup eligibility for {len(unverified)} models.")
            if failed:
                issues.append(f"Could not delete {len(failed)} of {len(preview)} selected models.")
            result.update(build_error_payload(
                " ".join(issues),
                code="forecast_models_cleanup_incomplete",
                operation="forecast_models_cleanup",
                details={"not_deleted": failed},
            ))
            result["partial_failure"] = bool(preview) if request.dry_run else deleted > 0
        return result

    return run_logged_operation(
        logger,
        operation="forecast_models_cleanup",
        func=_execute,
        method=request.method,
        adapter=request.adapter,
        dry_run=request.dry_run,
        limit=request.limit,
        offset=request.offset,
    )
