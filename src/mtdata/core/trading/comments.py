"""Trading comment normalization helpers."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional

# The server stores 31 characters, but the MetaTrader5 package refuses requests with more than 29:
# order_send returns None then, and nothing is sent.
_MT5_COMMENT_MAX_LENGTH = 29
_STORED_COMMENT_MAX_LENGTH = 31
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


def _normalize_trade_comment(comment: Optional[str], *, default: str) -> str:
    """Return an MT5-safe comment string."""
    text = _sanitize_trade_comment_text(comment) or _sanitize_trade_comment_text(default) or "mtdata"
    return text[:_MT5_COMMENT_MAX_LENGTH].strip()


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


def _comment_truncation_info(comment: Optional[str], applied_comment: str) -> Optional[Dict[str, Any]]:
    """Return metadata when a user-supplied comment is truncated."""
    if comment is None:
        return None
    try:
        requested = str(comment).strip()
    except Exception:
        requested = ""
    sanitized = _sanitize_trade_comment_text(requested)
    if not requested or len(sanitized) <= _MT5_COMMENT_MAX_LENGTH:
        return None
    return {
        "requested": requested,
        "applied": applied_comment,
        "max_length": _MT5_COMMENT_MAX_LENGTH,
    }


def _attach_comment_preview_metadata(
    payload: Dict[str, Any],
    comment: Optional[str],
    *,
    default: str,
) -> Dict[str, Any]:
    """Attach the exact comment that a dry-run operation would submit."""
    applied_comment = _normalize_trade_comment(comment, default=default)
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
            "comment_max_length": _MT5_COMMENT_MAX_LENGTH,
        }
    )
    if comment is None or requested_comment == applied_comment:
        return out

    out["comment_changed"] = True
    sanitization = _comment_sanitization_info(comment, applied_comment)
    truncation = _comment_truncation_info(comment, applied_comment)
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
            f"Comment will be truncated to {_MT5_COMMENT_MAX_LENGTH} characters: "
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
        "comment_max_length": _STORED_COMMENT_MAX_LENGTH,
        "comment_may_be_truncated": len(text) >= _MT5_COMMENT_MAX_LENGTH,
    }
