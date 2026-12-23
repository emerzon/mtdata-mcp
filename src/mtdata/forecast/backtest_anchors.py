"""Choose the past bars from which a backtest forecasts.

An anchor is the last bar that a forecast may see. The bars after it, up to the
horizon, show how good the forecast was.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.time import format_epoch_utc, parse_iso_utc
from .common import next_times_from_last, uses_standard_weekend_projection
from .exceptions import BacktestRefused

ANCHOR_RESOLUTION = "exact_bar_open"
TARGET_RESOLUTION = "forecast_calendar_projection_exact"


def _unresolved(
    requested: List[str], resolved: List[str], issues: List[Dict[str, Any]]
) -> BacktestRefused:
    return BacktestRefused({
        "error": (
            "Explicit backtest anchors did not resolve to complete, "
            "calendar-aligned, non-overlapping validation windows; no model "
            "fits were run."
        ),
        "error_code": "forecast_backtest_anchor_resolution_failed",
        "anchor_resolution": ANCHOR_RESOLUTION,
        "requested_anchors": requested,
        "resolved_anchors": resolved,
        "anchor_resolution_issues": issues,
        "remediation": (
            "Use exact closed-candle bar-open timestamps, include enough prior "
            "history and the complete calendar-projected future horizon, and "
            "keep validation windows non-overlapping."
        ),
    })


def read_explicit_anchors(anchors: Sequence[Any]) -> Tuple[List[str], List[float]]:
    """Return the wanted anchors as UTC text with whole seconds and as epochs."""
    labels: List[str] = []
    epochs: List[float] = []
    issues: List[Dict[str, Any]] = []
    first_seen: Dict[float, int] = {}
    for position, value in enumerate(anchors):
        raw = str(value).strip()
        try:
            label = format_epoch_utc(float(parse_iso_utc(raw).timestamp()), timespec="seconds")
            epoch = float(parse_iso_utc(label).timestamp())
        except (AttributeError, OSError, OverflowError, TypeError, ValueError):
            labels.append(raw)
            issues.append({"position": position, "requested_anchor": raw, "reason": "invalid_timestamp"})
            continue
        labels.append(label)
        epochs.append(epoch)
        if epoch in first_seen:
            issues.append({
                "position": position,
                "requested_anchor": label,
                "reason": "duplicate_resolution",
                "duplicates_position": first_seen[epoch],
            })
        first_seen.setdefault(epoch, position)
    if issues:
        raise _unresolved(labels, [], issues)
    return labels, epochs


def find_explicit_anchors(
    labels: List[str],
    epochs: List[float],
    times: np.ndarray,
    *,
    horizon: int,
    timeframe: str,
    symbol: str,
    fewest_bars: int,
) -> List[int]:
    """Find the bars that opened at the wanted times, oldest first.

    Each needs enough bars before it, and all bars of the horizon after it at the
    times that a live forecast would have named.
    """
    found: List[Tuple[int, str]] = []
    issues: List[Dict[str, Any]] = []
    for position, (label, epoch) in enumerate(zip(labels, epochs, strict=True)):
        matches = np.flatnonzero(times == epoch)
        named = {"position": position, "requested_anchor": label}
        if not len(matches):
            issues.append({**named, "reason": "missing_bar_open"})
            continue
        if len(matches) > 1:
            issues.append({**named, "reason": "duplicate_resolution", "matching_bar_indices": matches.tolist()})
            continue
        index = int(matches[0])
        found.append((index, label))
        if index + 1 < fewest_bars:
            issues.append({
                **named,
                "reason": "insufficient_lookback",
                "available_history_bars": index + 1,
                "required_history_bars": fewest_bars,
            })
        following = times[index + 1:index + 1 + horizon]
        if len(following) < horizon:
            issues.append({
                **named,
                "reason": "incomplete_horizon",
                "available_target_bars": len(following),
                "required_target_bars": horizon,
            })
        elif mismatch := _target_mismatch(times[:index + 1], following, timeframe, symbol):
            issues.append({**named, **mismatch})

    found.sort()
    for (previous, before), (current, label) in zip(found, found[1:]):
        if current - previous < horizon:
            issues.append({
                "requested_anchor": label, "reason": "validation_window_overlap", "overlaps_anchor": before,
            })
    if issues:
        matched = {label for _, label in found}
        raise _unresolved(labels, [label for label in labels if label in matched], issues)
    return [index for index, _ in found]


def _target_mismatch(
    history: np.ndarray, following: np.ndarray, timeframe: str, symbol: str
) -> Optional[Dict[str, Any]]:
    """Explain where the next bars deviate from the times that a forecast names."""
    seconds = int(TIMEFRAME_SECONDS[timeframe])
    expected = next_times_from_last(
        float(history[-1]),
        seconds,
        len(following),
        skip_weekends=uses_standard_weekend_projection(symbol, seconds),
        timeframe=timeframe,
        symbol=symbol,
        observed_times=history,
    )
    step = next(
        (
            step for step, (wanted, seen) in enumerate(zip(expected, following))
            if not math.isclose(float(wanted), float(seen), rel_tol=0.0, abs_tol=1e-6)
        ),
        None if len(expected) == len(following) else len(expected),
    )
    if step is None:
        return None
    return {
        "reason": "target_timestamp_mismatch",
        "target_step": step + 1,
        "expected_target_timestamp": (
            format_epoch_utc(float(expected[step]), timespec="seconds") if step < len(expected) else None
        ),
        "observed_target_timestamp": format_epoch_utc(float(following[step]), timespec="seconds"),
        "expected_bar_seconds": seconds,
        "expected_target_bars": len(expected),
        "observed_target_bars": len(following),
    }


def rolling_anchors(
    first: int,
    last: int,
    *,
    horizon: int,
    steps: Optional[int],
    spacing: Optional[int],
    default_steps: int,
    fill: bool,
) -> Tuple[List[int], int]:
    """Choose evenly spaced anchors that end at ``last``, and return their distance.

    Without ``steps``, there are as many as fit, up to the default. Without
    ``spacing``, each test starts where the one before it ended, or with ``fill``
    the tests are spread over all bars from ``first`` on.
    """
    room = last - first
    count = steps or default_steps
    if spacing is None:
        spacing = max(horizon, room // (count - 1)) if fill and count > 1 else horizon
    fitting = room // spacing + 1 if room >= 0 else 0
    if steps is None:
        count = min(count, fitting)
    if not 0 < count <= fitting:
        missing = -room if steps is None else (count - 1) * spacing - room
        raise BacktestRefused({
            "error": (
                f"Not enough closed bars for {steps or 1} test point(s): {missing} more are needed. "
                "No forecasts were made."
            ),
            "error_code": "forecast_backtest_insufficient_history",
            "steps_requested": steps,
            "steps_possible": fitting,
            "history_shortfall_bars": missing,
            "remediation": "Move start earlier, or reduce steps, spacing, horizon or lookback.",
        })
    return list(range(last - (count - 1) * spacing, last + 1, spacing)), spacing
