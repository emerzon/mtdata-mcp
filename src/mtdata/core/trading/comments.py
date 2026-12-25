"""The comments that orders carry, and positions and deals after them."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

# MetaTrader stores every character as it is, but its Python package sends nothing if a comment is longer than this. It counts
# in UTF-16 units: most characters have one, an emoji has two (tried on a demo account in December 2026).
_MOST_UNITS = 29
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def fit_comment(text: str) -> str:
    """Cut a comment to what the package takes, but no character in two."""
    return text.encode("utf-16-le", "ignore")[:2 * _MOST_UNITS].decode("utf-16-le", "ignore")


def _sanitize_trade_comment_text(value: Any) -> str:
    """The text without line breaks and the like, which would break the tables that show it."""
    return "" if value is None else _CONTROL_CHARACTERS.sub(" ", str(value)).strip()


def _normalize_trade_comment(comment: Optional[str], *, default: str) -> str:
    """The comment as it goes out: as it was written if it fits, and ``default`` if it is empty."""
    return fit_comment(_sanitize_trade_comment_text(comment) or default).strip()


def comment_change(comment: Optional[str], applied: str) -> Optional[str]:
    """What to say if a comment goes out in another form than it was written, otherwise None."""
    if str(comment or "").strip() in ("", applied):
        return None
    return f"The comment goes out as '{applied}'. It can have {_MOST_UNITS} characters at most, and no line breaks."


def _attach_comment_preview_metadata(payload: Dict[str, Any], comment: Optional[str], *, default: str) -> Dict[str, Any]:
    """Add the comment that a live order would carry, and a warning if it is not the one that was asked for."""
    applied = _normalize_trade_comment(comment, default=default)
    out = {**payload, "applied_comment": applied}
    if change := comment_change(comment, applied):
        out["warnings"] = [*(payload.get("warnings") or ()), {"code": "comment_changed", "message": change}]
    return out
