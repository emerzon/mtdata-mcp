"""Choose the past bars from which a backtest forecasts.

An anchor is the last bar that a forecast may see. The bars after it, up to the
horizon, show how good the forecast was.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import chain, count
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.time import format_epoch_utc, parse_iso_utc
from .common import (
    next_times_from_last,
    observed_bars_per_session,
    trades_on_weekends,
)
from .exceptions import BacktestRefused

ANCHOR_RESOLUTION = "exact_bar_open"
TARGET_RESOLUTION = "forecast_calendar_projection_exact"
# How much further apart than the horizon automatic test points can be. The number of bars in a day has at most four
# different prime factors, and one of ten numbers in a row is divisible by none of them.
MOST_EXTRA_SPACING = 9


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
        skip_weekends=not trades_on_weekends(symbol, history),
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


def bars_of_a_day(times: Any, timeframe: str) -> int:
    """How many bars a usual day has in these times: 24 hours of a currency, and seven of a US stock."""
    seconds = TIMEFRAME_SECONDS[timeframe]
    return 1 if seconds >= 86_400 else round(observed_bars_per_session(times) or 86_400 / seconds)


def automatic_spacing(least: int, bars_per_day: int, most: int = 0) -> int:
    """Bars from one test point to the next, ``least`` or a few more, or as close to ``most`` as possible.

    If the number has a common divisor with the bars of a day, the tests begin at a few hours only: 12 hourly bars at two
    of them. Spreads are widest after the broker's midnight, so the hour of a request then decided what its tests were
    charged: 0 to 3 basis points on average for EURUSD on H4, and 0.49 to 0.55 with 13 bars.
    """
    spacings = chain(range(most, least - 1, -1), count(least))
    return next(bars for bars in spacings if math.gcd(bars, bars_per_day) == 1)


def rolling_anchors(
    first: int,
    last: int,
    *,
    horizon: int,
    steps: Optional[int],
    spacing: Optional[int],
    default_steps: int,
    fill: bool,
    bars_per_day: int = 1,
) -> Tuple[List[int], int]:
    """Choose evenly spaced anchors that end at ``last``, and return their distance.

    Without ``steps``, there are as many as fit, up to the default. Without
    ``spacing``, tests follow each other closely, or with ``fill`` they are spread
    over all bars from ``first`` on, which can take a few more than the default.
    """
    room = last - first
    wanted = steps or default_steps
    if spacing is None:
        widest = room // (wanted - 1) if fill and wanted > 1 else 0
        spacing = automatic_spacing(horizon, bars_per_day, widest) if steps is None or not fill else max(horizon, widest)
    fitting = room // spacing + 1 if room >= 0 else 0
    if steps is None:
        wanted = fitting if fill else min(wanted, fitting)
    if not 0 < wanted <= fitting:
        missing = -room if steps is None else (wanted - 1) * spacing - room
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
    return list(range(last - (wanted - 1) * spacing, last + 1, spacing)), spacing
