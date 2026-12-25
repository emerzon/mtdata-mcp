"""One mapping from failures to HTTP answers, for all routes of the Web API."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from fastapi import HTTPException
from pydantic import ValidationError

from ..forecast.exceptions import ForecastError
from ..shared.error_envelope import normalize_error_payload
from ..shared.execution_logging import infer_result_success
from ..utils.denoise import DenoiseCausalityError, DenoiseColumnError
from ..utils.mt5 import MT5ConnectionError, MT5TimestampConfigurationError
from .tool_texts import advice_as_arguments

logger = logging.getLogger(__name__)

# The first pattern that occurs in the error code decides. All other failures are a 400.
_STATUS_OF_CODE = (
    (404, "not_found|symbol_unavailable|levels_missing|radar_empty"),
    (409, "in_progress"),
    (422, "invalid|param|validation_error|opt_in|too_many_symbols|too_large"),
    (500, "internal"),
    (501, "dependency"),
    (504, "timeout"),
    (503, "mt5.*(connection|clock|unavailable|quote)|(store|tick|quote|snapshot)_unavailable|stale_data"),
    (502, "provider|upstream|rate_limit|sources_failed|finviz_(connection|endpoint|parse|unauthorized|unavailable)"),
)
_CODE_OF_EXCEPTION = (
    (MT5ConnectionError, "mt5_connection_error"),
    (MT5TimestampConfigurationError, "mt5_clock_error"),
    ((DenoiseCausalityError, DenoiseColumnError), "denoise_invalid_configuration"),
    (ForecastError, "forecast_error"),
    (TimeoutError, "timeout"),
    (ValueError, "invalid_input"),
)


def http_status_for_error(payload: Any) -> int:
    code = str(payload.get("error_code") or "").lower() if isinstance(payload, dict) else ""
    return next((status for status, pattern in _STATUS_OF_CODE if re.search(pattern, code)), 400)


def http_error(
    failure: Any,
    *,
    operation: str,
    code: str = "tool_error",
    status: Optional[int] = None,
    details: Optional[Dict[str, Any]] = None,
    cause: Optional[BaseException] = None,
) -> HTTPException:
    """Build the answer for a failure: the failed answer of a tool, or a text with its code.

    The code of a tool counts more than ``code``. ``status`` is for the few answers that their code does not explain.
    """
    answer = failure if isinstance(failure, dict) else {"error": str(failure)}
    if details:
        answer = {**answer, "details": details}
    payload = advice_as_arguments(normalize_error_payload(answer, default_code=code, operation=operation))
    status = status or http_status_for_error(payload)
    logger.log(
        logging.ERROR if status >= 500 else logging.WARNING,
        "transport=web_api operation=%s request_id=%s status=%s error=%s",
        operation,
        payload["request_id"],
        status,
        payload["error"],
        exc_info=cause,
    )
    return HTTPException(status_code=status, detail=payload)


def invalid_request(
    errors: Sequence[Mapping[str, Any]], *, operation: str, code: str = "web_api_validation_error"
) -> HTTPException:
    """The answer for input that does not fit its declaration. ``errors`` comes from pydantic."""
    issues = [
        {
            # Where a parameter takes several kinds of values, pydantic adds the kind: "literal['M1','M5']".
            "location": [str(part) for part in error["loc"] if "[" not in str(part)],
            "type": error["type"],
            "message": error["msg"].removeprefix("Value error, "),
        }
        for error in errors
    ]
    places = (".".join(part for part in issue["location"] if part not in ("query", "body")) for issue in issues)
    problems = "; ".join(
        f"{place}: {issue['message']}" if place else issue["message"] for place, issue in zip(places, issues)
    )
    return http_error(f"Invalid request. {problems}", code=code, operation=operation, details={"issues": issues})


def refuse_unknown(names: Iterable[str], known: Iterable[str], *, operation: str, code: str) -> None:
    """Refuse names that nobody reads. A misspelt one would leave its default in force without a word."""
    if unknown := sorted(set(names) - set(known)):
        raise http_error(
            f"Unknown parameter: {', '.join(unknown)}. Valid names are: {', '.join(sorted(known))}.",
            code=code,
            operation=operation,
        )


def error_for_exception(exc: Exception, *, operation: str) -> HTTPException:
    """The answer for an exception that neither the tool nor the route has handled."""
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, ValidationError):
        return invalid_request(exc.errors(), operation=operation)
    for kinds, code in _CODE_OF_EXCEPTION:
        if isinstance(exc, kinds):
            return http_error(exc, code=code, operation=operation)
    return http_error(
        {
            "error": "The Web API request failed due to an internal error.",
            "error_code": "internal_error",
            "remediation": (
                "Retry the request. If it continues to fail, use request_id to find the cause in the server log."
            ),
        },
        operation=operation,
        cause=exc,
    )


def require_success(result: Any, *, operation: str) -> Dict[str, Any]:
    """Return the answer of a tool, or raise the HTTP error for a failed one."""
    if not isinstance(result, dict):
        raise http_error("The tool gave no structured answer.", code="internal_error", operation=operation)
    if not infer_result_success(result):
        reason = result.get("error") or result.get("message") or "The tool failed without naming a reason."
        raise http_error({**result, "error": str(reason)}, operation=operation)
    return advice_as_arguments(result)
