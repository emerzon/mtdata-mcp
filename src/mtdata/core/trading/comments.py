"""Trading comment normalization helpers."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional

from . import validation

_MT5_COMMENT_MAX_LENGTH = 31
_MT5_CLOSE_COMMENT_MAX_LENGTH = 24
_MT5_COMMENT_SANITIZE_RE = re.compile(r"[^A-Za-z0-9 _.!-]+")


def _sanitize_trade_comment_text(value: Any) -> str:
    try:
        text = "" if value is None else str(value).strip()
    except Exception:
        return ""
    if not text:
        return ""
    text = _MT5_COMMENT_SANITIZE_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_trade_comment(comment: Optional[str], *, default: str, suffix: str = "") -> str:
    """Return an MT5-safe comment string."""
    base = _sanitize_trade_comment_text(comment)
    if not base:
        base = _sanitize_trade_comment_text(default) or "mtdata"

    suffix_text = _sanitize_trade_comment_text(suffix)
    full = f"{base}{suffix_text}" if suffix_text else base
    try:
        if len(full) > _MT5_COMMENT_MAX_LENGTH:
            if suffix_text:
                suffix_kept = suffix_text[:_MT5_COMMENT_MAX_LENGTH]
                allowed_base = _MT5_COMMENT_MAX_LENGTH - len(suffix_kept)
                if allowed_base <= 0 and base:
                    allowed_base = 1
                    suffix_kept = suffix_kept[: _MT5_COMMENT_MAX_LENGTH - allowed_base]
                if allowed_base > 0:
                    full = f"{base[:allowed_base]}{suffix_kept}"
                else:
                    full = suffix_kept
            else:
                full = base[:_MT5_COMMENT_MAX_LENGTH]
    except Exception:
        full = (_sanitize_trade_comment_text(default) or "mtdata")[:_MT5_COMMENT_MAX_LENGTH]
    return full.strip()


def _normalize_close_trade_comment(comment: Optional[str], *, default: str = "mtdata close") -> str:
    """Return a close-deal-safe comment string."""
    close_comment = _normalize_trade_comment(comment, default=default)
    return close_comment[:_MT5_CLOSE_COMMENT_MAX_LENGTH].strip()


def _comment_sanitization_info(comment: Optional[str], applied_comment: str) -> Optional[Dict[str, Any]]:
    """Return metadata when a user-supplied comment is sanitized."""
    if comment is None:
        return None
    try:
        requested = str(comment).strip()
    except Exception:
        requested = ""
    if not requested:
        return None
    sanitized = _sanitize_trade_comment_text(requested)
    if not sanitized or sanitized == requested:
        return None
    return {
        "requested": requested,
        "applied": applied_comment,
    }


def _comment_truncation_info(
    comment: Optional[str],
    applied_comment: str,
    *,
    max_length: int = _MT5_COMMENT_MAX_LENGTH,
) -> Optional[Dict[str, Any]]:
    """Return metadata when a user-supplied comment is truncated."""
    if comment is None:
        return None
    try:
        requested = str(comment).strip()
    except Exception:
        requested = ""
    sanitized = _sanitize_trade_comment_text(requested)
    if not requested or len(sanitized) <= max_length:
        return None
    return {
        "requested": requested,
        "applied": applied_comment,
        "max_length": max_length,
    }


def _attach_comment_preview_metadata(
    payload: Dict[str, Any],
    comment: Optional[str],
    *,
    default: str,
    close: bool = False,
) -> Dict[str, Any]:
    """Attach the exact comment that a dry-run operation would submit."""
    max_length = (
        _MT5_CLOSE_COMMENT_MAX_LENGTH if close else _MT5_COMMENT_MAX_LENGTH
    )
    applied_comment = (
        _normalize_close_trade_comment(comment, default=default)
        if close
        else _normalize_trade_comment(comment, default=default)
    )
    try:
        requested_comment = None if comment is None else str(comment).strip()
    except Exception:
        requested_comment = ""

    out = dict(payload)
    out.update(
        {
            "comment": applied_comment,
            "requested_comment": requested_comment,
            "applied_comment": applied_comment,
            "comment_max_length": max_length,
        }
    )
    if comment is None or requested_comment == applied_comment:
        return out

    out["comment_changed"] = True
    sanitization = _comment_sanitization_info(comment, applied_comment)
    truncation = _comment_truncation_info(
        comment,
        applied_comment,
        max_length=max_length,
    )
    warnings = [
        str(item).strip()
        for item in list(out.get("warnings") or [])
        if str(item).strip()
    ]
    if sanitization is not None:
        out["comment_sanitization"] = sanitization
        warning = (
            "Comment will be sanitized for broker compatibility: "
            f"'{applied_comment}'"
        )
        if warning not in warnings:
            warnings.append(warning)
    if truncation is not None:
        out["comment_truncation"] = truncation
        warning = (
            f"Comment will be truncated to {max_length} characters: "
            f"'{applied_comment}'"
        )
        if warning not in warnings:
            warnings.append(warning)
    if sanitization is None and truncation is None:
        warning = f"Comment will be normalized before submission: '{applied_comment}'"
        if warning not in warnings:
            warnings.append(warning)
    if warnings:
        out["warnings"] = warnings
    return out


def _comment_row_metadata(comment: Any) -> Dict[str, Any]:
    """Surface broker comment limits in list views."""
    if comment is None:
        return {}
    try:
        if isinstance(comment, (int, float)) and not math.isfinite(float(comment)):
            return {}
    except Exception:
        pass
    try:
        text = str(comment).strip()
    except Exception:
        text = ""
    if not text:
        return {}
    return {
        "comment_visible_length": len(text),
        "comment_max_length": _MT5_COMMENT_MAX_LENGTH,
        "comment_may_be_truncated": len(text) >= _MT5_COMMENT_MAX_LENGTH,
    }


def _invalid_comment_error_text(result: Any, last_error: Any = None) -> Optional[str]:
    """Only an explicit invalid-request reply can authorize a comment retry."""
    # last_error is sticky across requests; keep it for diagnostics only.
    if validation._safe_int_attr(result, "retcode", -1) != 10013:
        return None
    try:
        result_comment = getattr(result, "comment", None)
    except Exception:
        return None
    if isinstance(result_comment, str) and re.search(
        r"""\binvalid\s+["']?comment\b|\bcomment["']?\s+(?:is\s+)?invalid\b""",
        result_comment,
        re.IGNORECASE,
    ):
        return result_comment.strip()
    return None


def _send_order_with_comment_fallback(mt5: Any, request: Dict[str, Any]) -> tuple[Any, Optional[Dict[str, Any]], Any]:
    result = mt5.order_send(request)
    last_error = validation._safe_last_error(mt5)
    # Ambiguous send (timeout / COM failure): never resubmit with alternate comments.
    if result is None:
        return result, None, last_error
    invalid_comment = _invalid_comment_error_text(result, last_error)
    if invalid_comment is None:
        return result, None, last_error

    fallback_requests = []
    minimal_comment = _normalize_trade_comment("mtdata", default="mtdata")
    if request.get("comment") != minimal_comment:
        req_short = dict(request)
        req_short["comment"] = minimal_comment
        fallback_requests.append(("minimal", req_short))
    if "comment" in request:
        req_nocomment = dict(request)
        req_nocomment.pop("comment", None)
        fallback_requests.append(("none", req_nocomment))

    strategies = [strategy for strategy, _req in fallback_requests]
    attempted_strategies = []
    for strategy, alt_request in fallback_requests:
        attempted_strategies.append(strategy)
        alt_result = mt5.order_send(alt_request)
        alt_last_error = validation._safe_last_error(mt5)
        fallback_info = {
            "used": False,
            "attempted": True,
            "strategies": list(attempted_strategies),
            "invalid_comment_error": invalid_comment,
        }
        if alt_result is None:
            fallback_info.update(
                {
                    "strategy": strategy,
                    "request": alt_request,
                    "error_code": "order_send_ambiguous",
                    "ambiguous": True,
                }
            )
            return alt_result, fallback_info, alt_last_error

        alt_retcode = getattr(alt_result, "retcode", None)
        if validation._retcode_is_accepted(
            mt5,
            alt_retcode,
        ):
            return (
                alt_result,
                {
                    "used": True,
                    "strategy": strategy,
                    "invalid_comment_error": invalid_comment,
                    "request": alt_request,
                },
                alt_last_error,
            )

        if alt_retcode == validation._safe_int_attr(
            mt5,
            "TRADE_RETCODE_TIMEOUT",
            10012,
        ):
            fallback_info.update(
                {
                    "strategy": strategy,
                    "request": alt_request,
                    "error_code": "order_send_ambiguous",
                    "ambiguous": True,
                }
            )
            return alt_result, fallback_info, alt_last_error

        # Another live request is safe only after the current TradeResult
        # explicitly rejects its comment. Do not trust sticky last_error text
        # from the rejection that armed fallback in the first place.
        if _invalid_comment_error_text(alt_result) is None:
            return alt_result, fallback_info, alt_last_error

    return (
        result,
        {
            "used": False,
            "attempted": bool(fallback_requests),
            "strategies": strategies,
            "invalid_comment_error": invalid_comment,
        },
        last_error,
    )
