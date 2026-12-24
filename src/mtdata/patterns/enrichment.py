"""Shared helpers for pattern settings and scores."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..utils.coercion import UNPARSED_BOOL, exact_integer, parse_bool_like, safe_float


def _round_value(value: Any) -> Any:
    """Round floats while preserving JSON scalar and container types."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, dict):
        return {str(key): _round_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_value(item) for item in value]
    try:
        return float(np.round(float(value), 8))
    except Exception:
        return value


def _config_value(config: Any, key: str) -> tuple[bool, Any]:
    if isinstance(config, dict):
        if key in config:
            return True, config.get(key)
        return False, None
    try:
        return True, getattr(config, key)
    except Exception:
        return False, None


def _config_bool(config: Any, key: str, default: bool) -> bool:
    found, value = _config_value(config, key)
    if not found:
        return bool(default)
    parsed = parse_bool_like(value, allow_none=True)
    if parsed is None or parsed is UNPARSED_BOOL:
        return bool(default)
    return bool(parsed)


def _config_int(config: Any, key: str, default: int, *, minimum: int = 0) -> int:
    found, value_raw = _config_value(config, key)
    if not found:
        value = int(default)
    else:
        try:
            value = int(value_raw)
        except Exception:
            value = int(default)
    return max(int(minimum), int(value))


def _config_float(
    config: Any,
    key: str,
    default: float,
    *,
    minimum: float = 0.0,
) -> float:
    found, value_raw = _config_value(config, key)
    if not found:
        value = float(default)
    else:
        try:
            value = float(value_raw)
        except Exception:
            value = float(default)
    if not np.isfinite(value):
        value = float(default)
    return float(max(float(minimum), value))


def observed_confidence(value: Any) -> Optional[float]:
    """Return a measured unit score, keeping zero distinct from absent evidence."""
    if isinstance(value, (bool, np.bool_)):
        return None
    score = safe_float(value)
    return score if score is not None and 0 <= score <= 1 else None


def _row_confidence_weight(row: Dict[str, Any]) -> Optional[float]:
    return observed_confidence(row.get("confidence", row.get("strength")))


def latest_candlestick_match(rows: list[dict[str, Any]], index_frame_bars: Any) -> Optional[bool]:
    """Check the full detection set against its warmup-inclusive source frame."""
    try:
        size = exact_integer(index_frame_bars)
    except ValueError:
        return None
    if size <= 0:
        return None
    for row in rows:
        if not isinstance(row, dict) or _row_confidence_weight(row) is None:
            continue
        try:
            if exact_integer(row.get("end_index")) == size - 1:
                return True
        except ValueError:
            continue
    return False


def ranked_pattern_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank single-mode previews by fit, latest bar, then stable detector order."""
    def rank(row: dict[str, Any]) -> tuple[float, int]:
        score = _row_confidence_weight(row)
        try:
            end = exact_integer(row.get("end_index", row.get("bar_index", row.get("index"))))
        except ValueError:
            end = -1
        return score if score is not None else -1., end

    return sorted((row for row in rows if isinstance(row, dict)), key=rank, reverse=True)
