"""Shared error-envelope and transport logging helpers."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional
from uuid import uuid4

from mtdata.shared.request_context import current_request_id

# The branch main, as long as no release has a tag (docs/PUBLISHING.md).
_REPOSITORY = "https://github.com/emerzon/mt-data-mcp/blob/main/"


def canonical_documentation_url(path: str) -> str:
    """The web address of a page such as ``docs/CLI.md#exit-codes``. An installed package has no guides."""
    return path if path.startswith("https://") else _REPOSITORY + path


_ERROR_GUIDANCE: Dict[str, Dict[str, Any]] = {
    "mt5_connection_error": {
        "remediation": "Ensure MetaTrader 5 is running, logged in, and reachable.",
        "related_tools": ["symbols_list"],
    },
    "mt5_clock_error": {
        "remediation": "Correct the clock that the error names. Restart mtdata if you have changed .env.",
    },
    "symbol_not_found": {
        "remediation": (
            "Use symbols_list with a search term, then retry with a broker-listed "
            "symbol."
        ),
        "related_tools": ["symbols_list"],
    },
    "finviz_unsupported_symbol": {
        "remediation": (
            "Equity-profile tools require a US equity ticker. Use news or MT5 "
            "market-data tools for broker, FX, and crypto symbols; use "
            "asset_performance for delayed forex/crypto/futures context."
        ),
        "related_tools": [
            "news",
            "data_fetch_candles",
            "asset_performance",
        ],
    },
    "news_symbol_unavailable": {
        "remediation": (
            "Use symbols_list to verify a broker FX or crypto symbol, or verify "
            "the standard US equity ticker used by the news provider. Use "
            "screener to discover supported equity tickers."
        ),
        "related_tools": ["symbols_list", "screener", "news"],
    },
    "research_source_unavailable": {
        "remediation": (
            "Pass source=auto to use every available adapter, or pick a name "
            "from valid_values.source."
        ),
        "related_tools": ["news", "calendar"],
    },
    "research_capability_unsupported": {
        "remediation": (
            "Use source=auto, or pin a source listed in valid_values.source."
        ),
        "related_tools": ["news", "calendar"],
    },
    "calendar_invalid_view": {
        "remediation": "Use view=period only with kind=earnings, or switch to view=range.",
        "related_tools": ["calendar", "news"],
    },
    "dependency_missing": {
        "remediation": (
            "Install the optional dependency group required by this method, then retry."
        ),
    },
    "method_dependency_missing": {
        "remediation": (
            "Follow the advice in the error, or choose a method that "
            "forecast_list_methods shows as available."
        ),
        "related_tools": ["forecast_list_methods"],
    },
    "insufficient_data": {
        "remediation": (
            "Increase the lookback, request more bars, or use a longer timeframe."
        ),
    },
    "report_end_in_future": {
        "remediation": (
            "Set end to an ISO 8601 timestamp at or before the current UTC time."
        ),
        "related_tools": ["report_generate"],
    },
    "invalid_date_range": {
        "remediation": "Set start to a timestamp earlier than or equal to end.",
    },
    "invalid_minutes_back": {
        "remediation": (
            "Use a smaller minutes_back, or pass explicit start/end within the "
            "broker's useful history range."
        ),
        "related_tools": [
            "trade_history",
            "trade_journal_analyze",
            "trade_execution_quality",
        ],
    },
    "trade_idea_as_of_in_future": {
        "remediation": (
            "Pass an as_of timestamp in UTC that is not in the future."
        ),
        "related_tools": ["trade_idea_compose", "forecast_generate"],
    },
    "invalid_datetime": {
        "remediation": (
            "Write the time as an ISO 8601 date or timestamp, such as 2026-08-12 or 2026-08-12T14:30:00Z."
        ),
    },
    "forecast_task_not_found": {
        "remediation": (
            "Use forecast_task_list to inspect active and recent forecast tasks."
        ),
        "related_tools": ["forecast_task_list"],
    },
    "forecast_task_wait_timeout": {
        "remediation": "The training goes on. Call forecast_task_wait again, or set a longer timeout_seconds.",
        "related_tools": ["forecast_task_wait", "forecast_task_cancel"],
    },
    "forecast_training_cancelled": {
        "remediation": "Submit the training again if you still need the model.",
        "related_tools": ["forecast_train"],
    },
    "forecast_task_cancel_failed": {
        "remediation": (
            "Use forecast_task_status to verify the task state, or forecast_task_list "
            "to inspect active tasks."
        ),
        "related_tools": ["forecast_task_status", "forecast_task_list"],
    },
    "forecast_model_not_found": {
        "remediation": "Use forecast_models_list to inspect stored forecast models.",
        "related_tools": ["forecast_models_list"],
    },
    "indicator_not_found": {
        "remediation": (
            "Use indicators_list to inspect canonical catalog names such as rsi, "
            "then retry indicators_describe with that exact name. Tokens like "
            "rsi_14 are fetch specs / output columns for data_fetch_candles, "
            "not catalog names."
        ),
        "related_tools": ["indicators_list"],
    },
    "unsupported_detector": {
        "remediation": (
            "Pass whitelist with one or more names from valid_values.whitelist. "
            "whitelist filters candlestick mode only; use mode to choose "
            "another detector family."
        ),
        "documentation": canonical_documentation_url(
            "docs/forecast/PATTERN_SEARCH.md#filtering-patterns"
        ),
    },
    "ticket_not_found": {
        "remediation": (
            "Use trade_get_open or trade_get_pending to find an active ticket, "
            "then retry with that exact ticket."
        ),
        "related_tools": ["trade_get_open", "trade_get_pending"],
    },
    "close_scope_required": {
        "remediation": (
            "Specify --ticket, --symbol, --side, --magic, or --close-all true, then retry "
            "trade_close."
        ),
        "related_tools": ["trade_get_open", "trade_get_pending"],
    },
}

_CANONICAL_DATE_RANGE_MESSAGE = "start must be before or equal to end."
_GUIDANCE_KEYS = {
    "remediation",
    "related_tools",
    "valid_values",
    "example",
    "documentation",
}
_GENERIC_ERROR_CODES = {
    "",
    "error",
    "internal_error",
    "tool_error",
    "unknown_error",
}
# The same mistake has one code in every tool; operation names the tool.
_WRONG_INPUT_CODES = ("invalid_input", "invalid_limit", "invalid_offset", "invalid_parameter")
_METHOD_ERROR_CODES = frozenset(
    {"invalid_method", "unsupported_method", "method_unavailable"}
)


# The text of an error says more than a code that only names the tool. Some exceptions pass many handlers.
_CODE_OF_TEXT = (
    ("mtdata loads at most", "history_request_too_large"),
    ("that MT5 keeps", "mt5_clock_error"),
    ("Invalid as_of time", "invalid_datetime"),
    ("Could not parse date", "invalid_datetime"),
)
_CODE_OF_TEXT_IF_GENERIC = (
    ("Invalid method:", "invalid_method"),
    ("Feature-bearing forecasts require", "feature_consumption_unsupported"),
    ("as_of must be a valid", "invalid_datetime"),
    ("does not support stored model", "invalid_input"),
)
# How mtdata words that an argument is wrong, such as "tests must contain ..." or "ensemble applies only to ...".
_BLAMES_AN_ARGUMENT = re.compile(
    r"(Invalid|Unknown|Unsupported|Use either) |[a-z][\w.]*( and [a-z][\w.]*)? (must|cannot|requires|applies only|is only) "
)
# Words in the codes of a request that is wrong and would fail again.
_WRONG_REQUEST = re.compile(
    "invalid|unknown|unsupported|unverified|conflicting|contradictory|incompatible|mismatch|duplicate|too_many|too_large"
    "|too_long|required|requires|forbidden|future|local_time|parameters?_missing|inputs_missing|missing_forecast_parameter"
    "|parameter_dependency|no_modification_fields|empty_symbol_selector|_infer|noncausal_denoise|candidate_limit"
    "|(indicator|column|sections|filter)_not_found|missing_stop_loss|price_not_allowed|expiration_not_allowed"
)
# These have such a word, but name what is wrong with prices, the account, the terminal or a result.
_NOT_THE_REQUEST = frozenset({
    "data_shape_invalid", "fill_volume_unverified", "invalid_account_equity", "invalid_calculated_volume",
    "invalid_forecast_history", "invalid_forecast_path", "invalid_market_quote", "invalid_pending_order_volume",
    "invalid_series", "invalid_spread", "invalid_target_tickets", "invalid_tick_configuration",
    "invalid_volatility_estimate", "invalid_volume_configuration", "margin_mode_unknown", "margin_unknown",
    "regime_invalid_fit", "regime_invalid_history", "required_quote_side_missing", "too_many_pending_orders",
    "too_many_positions", "too_many_requests", "unknown_guardrail_setting", "unknown_position_side",
    "unsupported_pending_order_type", "volatility_component_invalid",
})


def is_wrong_request(code: Any) -> bool:
    """Whether an error code blames the request. All others blame the data, the terminal or a provider.

    An unknown symbol, ticket, model or task is no wrong request: it depends on the broker or on what is stored.
    """
    text = str(code or "").strip().lower()
    return text not in _NOT_THE_REQUEST and _WRONG_REQUEST.search(text) is not None


def new_request_id() -> str:
    return current_request_id() or uuid4().hex[:12]


def _default_error_guidance(
    *,
    code: str,
    operation: Optional[str],
) -> Dict[str, Any]:
    code_text = str(code or "").strip().lower()
    operation_text = str(operation or "").strip().lower()
    if code_text in {"symbol_not_found", "finviz_symbol_not_found"} and (
        operation_text
        in {"equity_profile", "screener", "asset_performance", "news", "calendar"}
        or operation_text.startswith("finviz_")
        or code_text == "finviz_symbol_not_found"
    ):
        return {
            "remediation": (
                "Verify the standard US equity ticker used by the research "
                "provider; do not use an MT5 broker suffix. Use screener to "
                "discover provider tickers."
            ),
            "related_tools": ["screener"],
        }
    if code_text in _ERROR_GUIDANCE:
        return dict(_ERROR_GUIDANCE[code_text])
    if code_text.endswith("_connection_error"):
        return dict(_ERROR_GUIDANCE["mt5_connection_error"])
    if code_text in _METHOD_ERROR_CODES:
        return {
            "remediation": "Choose one of the method values that this operation documents."
        }
    if code_text == "cli_missing_required" and operation_text in {
        "forecast_task_cancel",
        "forecast_task_status",
        "forecast_task_wait",
    }:
        return {
            "remediation": (
                "Use forecast_task_list to find a task_id, then retry the task "
                "operation with that identifier."
            ),
            "related_tools": ["forecast_task_list"],
        }
    if operation_text.startswith("forecast_models_"):
        return {
            "remediation": (
                "Use forecast_models_list to inspect stored model IDs, then retry "
                "the model-store operation with the intended scope."
            ),
            "related_tools": ["forecast_models_list"],
        }
    if (
        operation_text in {"forecast_barrier_optimize", "forecast_barrier_prob"}
        and code_text != "cli_missing_required"
    ):
        related = (
            ["forecast_barrier_prob"]
            if operation_text == "forecast_barrier_optimize"
            else ["forecast_barrier_optimize"]
        )
        return {
            "remediation": f"Choose values that {operation_text} documents.",
            "related_tools": related,
        }
    if operation_text == "forecast_train":
        return {
            "remediation": (
                "Choose a trainable method with forecast_list_methods "
                "--supports-training true, then retry forecast_train."
            ),
            "related_tools": ["forecast_list_methods"],
        }
    if operation_text.startswith("forecast_") or code_text.startswith("forecast_"):
        return {
            "remediation": (
                "Check forecast inputs and use forecast_list_methods to inspect "
                "available methods."
            ),
            "related_tools": ["forecast_list_methods"],
        }
    if "insufficient" in code_text:
        return dict(_ERROR_GUIDANCE["insufficient_data"])
    if code_text == "invalid_input":
        return {"remediation": "Correct the arguments that the error names, and call again."}
    if code_text == "tool_error":
        if operation_text == "options_barrier_price":
            return {
                "remediation": (
                    "Provide positive numeric inputs for this local QuantLib calculator."
                ),
            }
        if operation_text.startswith("options_"):
            return {
                "remediation": (
                    "Retry, or run options_provider_status to inspect provider "
                    "configuration and fallback."
                ),
                "related_tools": ["options_provider_status"],
            }
        return {
            "remediation": (
                "Retry the request, or inspect the error details and related "
                "tools for the failing operation."
            ),
        }
    return {}


def _apply_error_guidance(
    payload: Dict[str, Any],
    *,
    code: str,
    operation: Optional[str],
    remediation: Optional[str] = None,
    related_tools: Optional[list[str]] = None,
    valid_values: Optional[Dict[str, Any]] = None,
    example: Optional[str] = None,
    documentation: Optional[str] = None,
) -> None:
    guidance = _default_error_guidance(code=code, operation=operation)
    if remediation:
        guidance["remediation"] = str(remediation)
    if related_tools:
        guidance["related_tools"] = list(related_tools)
    if valid_values:
        guidance["valid_values"] = dict(valid_values)
    if example:
        guidance["example"] = str(example)
    if documentation:
        guidance["documentation"] = canonical_documentation_url(documentation)

    for key, value in guidance.items():
        if key in payload or value in (None, "", [], {}):
            continue
        payload[key] = value


def _error_payload_text(value: Any) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_error_payload_text(item))
        return out
    if isinstance(value, (list, tuple, set)):
        out = []
        for item in value:
            out.extend(_error_payload_text(item))
        return out
    return []


def _canonical_error_code(
    payload: Dict[str, Any],
    current_code: str,
    *,
    operation: Optional[str] = None,
) -> str:
    normalized_code = str(current_code or "").strip().lower()
    normalized_operation = str(
        payload.get("operation") or operation or ""
    ).strip().lower()
    is_operation_catch_all = bool(
        normalized_operation
        and normalized_code == f"{normalized_operation}_error"
    )
    text = str(payload.get("error"))
    for words, code in _CODE_OF_TEXT:
        if words in text:
            return code
    if normalized_code == "invalid_date":
        return "invalid_datetime"
    if normalized_code.endswith(_WRONG_INPUT_CODES):
        return "invalid_input"
    if normalized_operation and normalized_code.startswith(f"{normalized_operation}_"):
        suffix = normalized_code[len(normalized_operation) + 1 :]
        if suffix == "invalid_date":
            return "invalid_datetime"
        if suffix in {"invalid_date_range", "symbol_not_found"}:
            return suffix
    if normalized_code not in _GENERIC_ERROR_CODES and not is_operation_catch_all:
        # Some tools only know that no history came back, or that something was raised. The text names the cause.
        if text.startswith("Failed to connect to MetaTrader5"):
            return "mt5_connection_error"
        return "symbol_not_found" if "was not found in MT5" in text else current_code
    for words, code in _CODE_OF_TEXT_IF_GENERIC:
        if words in text:
            return code
    evidence = " ".join(
        _error_payload_text(
            {
                "error": payload.get("error"),
                "details": payload.get("details"),
                "warnings": payload.get("warnings"),
            }
        )
    ).lower()
    if "failed to connect to metatrader5" in evidence:
        return "mt5_connection_error"
    symbol_failure = (
        "unknown symbol" in evidence
        or "failed to select symbol" in evidence
        or (
            "symbol" in evidence
            and any(
                phrase in evidence
                for phrase in (
                    "not found",
                    "was not found",
                    "could not be fetched",
                )
            )
        )
    )
    if symbol_failure:
        return "symbol_not_found"
    if any(
        phrase in evidence
        for phrase in (
            "start_datetime must be before end_datetime",
            "start must be before end",
            "start must be before or equal to end",
        )
    ):
        return "invalid_date_range"
    if (
        normalized_operation == "report_generate"
        and "in the future" in evidence
        and "end" in evidence
    ):
        return "report_end_in_future"
    return "invalid_input" if _BLAMES_AN_ARGUMENT.match(text) else current_code


def _dedupe_error_sequence(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    out: list[Any] = []
    seen: set[str] = set()
    for item in value:
        marker = repr(item)
        if marker in seen:
            continue
        seen.add(marker)
        out.append(item)
    return out


def normalize_error_payload(
    payload: Dict[str, Any],
    *,
    default_code: Optional[str] = None,
    request_id: Optional[str] = None,
    operation: Optional[str] = None,
) -> Dict[str, Any]:
    error_text = payload.get("error")
    if not isinstance(error_text, str) or not error_text.strip():
        return payload

    out = dict(payload)
    original_error_code = str(
        out.get("error_code") or out.get("code") or default_code or "tool_error"
    ).strip()
    operation_value = str(out.get("operation") or operation or "").strip()
    error_code = _canonical_error_code(
        out,
        original_error_code,
        operation=operation_value,
    )
    # Advice for a general code does not fit the exact one that was found in the message.
    outdated_guidance = error_code != original_error_code and (
        error_code == "mt5_clock_error"
        or original_error_code.lower() in {*_GENERIC_ERROR_CODES, f"{operation_value.lower()}_error"}
    )
    rid = str(out.get("request_id") or "").strip() or (request_id or new_request_id())

    normalized_error = str(error_text)
    if error_code == "invalid_date_range":
        normalized_error = _CANONICAL_DATE_RANGE_MESSAGE

    if not str(out.get("remediation") or "").strip():
        suggestion = out.get("suggestion")
        if isinstance(suggestion, str) and suggestion.strip():
            out["remediation"] = suggestion.strip()
        else:
            alternatives = out.get("alternatives")
            if isinstance(alternatives, list):
                texts = [str(item).strip() for item in alternatives if str(item).strip()]
                if texts:
                    out["remediation"] = " ".join(texts)

    normalized: Dict[str, Any] = {
        "success": False,
        "error": normalized_error,
        "error_code": error_code,
        "request_id": rid,
    }
    if operation_value:
        normalized["operation"] = operation_value
    for key, value in out.items():
        if key in normalized or key in {
            "success",
            "error",
            "error_code",
            "request_id",
            "operation",
        }:
            continue
        if outdated_guidance and key in _GUIDANCE_KEYS:
            continue
        if key in {"details", "warnings"}:
            value = _dedupe_error_sequence(value)
        normalized[key] = value
    _apply_error_guidance(
        normalized,
        code=error_code,
        operation=operation_value or None,
    )
    return normalized


def build_error_payload(
    message: Any,
    *,
    code: str,
    request_id: Optional[str] = None,
    operation: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    remediation: Optional[str] = None,
    related_tools: Optional[list[str]] = None,
    valid_values: Optional[Dict[str, Any]] = None,
    example: Optional[str] = None,
    documentation: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "success": False,
        "error": str(message),
        "error_code": str(code),
        "request_id": request_id or new_request_id(),
    }
    if operation:
        payload["operation"] = str(operation)
    _apply_error_guidance(
        payload,
        code=str(code),
        operation=operation,
        remediation=remediation,
        related_tools=related_tools,
        valid_values=valid_values,
        example=example,
        documentation=documentation,
    )
    if details:
        payload["details"] = dict(details)
    return payload


def invalid_minutes_back_payload(
    minutes_back: Any,
    *,
    operation: str,
    max_minutes_back: int,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Canonical envelope for an excessive or unusable minutes_back lookback."""
    message = reason or (
        f"minutes_back={minutes_back} exceeds the maximum supported lookback of "
        f"{max_minutes_back} minutes (~20 years)."
    )
    return build_error_payload(
        message,
        code="invalid_minutes_back",
        operation=operation,
        details={
            "minutes_back": minutes_back,
            "max_minutes_back": int(max_minutes_back),
        },
        remediation=(
            "Use a smaller minutes_back, or pass explicit start/end within the "
            "broker's useful history range."
        ),
        related_tools=[
            "trade_history",
            "trade_journal_analyze",
            "trade_execution_quality",
        ],
    )


def log_transport_exception(
    logger: logging.Logger,
    *,
    transport: str,
    operation: str,
    request_id: str,
    exc: BaseException,
) -> None:
    logger.exception(
        "transport=%s operation=%s request_id=%s failed: %s",
        transport,
        operation,
        request_id,
        exc,
    )
