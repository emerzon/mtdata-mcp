"""Read aligned forecast observations from compact rows and parallel series."""

from datetime import datetime, timezone
from typing import Any

from ..utils.coercion import exact_integer
from ..utils.quote import positive_quote_value
from ..utils.time import parse_iso_utc
from .forecast_validation import finite_forecast_array, matches_forecast_horizon


def forecast_timestamp(value: Any) -> datetime | None:
    """Parse already normalized target clocks, including legacy UTC labels."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, datetime):
            return parse_iso_utc(value)
        if isinstance(value, str):
            text = value.strip()
            if text.endswith(" UTC"):
                return datetime.strptime(text, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
            try:
                return parse_iso_utc(text)
            except ValueError:
                if not text.removeprefix("-").partition(".")[0].isdigit():
                    return None
        return datetime.fromtimestamp(float(value), timezone.utc)
    except (OSError, OverflowError, TypeError, ValueError):
        return None


def aligned_forecast_steps(payload: dict[str, Any], steps: int, rows: Any = None) -> bool:
    """Require each supplied clock to identify the same increasing target instants."""
    if steps <= 0:
        return False
    clocks = [payload[key] for key in ("forecast_time", "forecast_epoch") if key in payload]
    if isinstance(rows, list) and any(isinstance(row, dict) for row in rows):
        if len(rows) != steps or not all(isinstance(row, dict) for row in rows):
            return False
        try:
            if any(exact_integer(row.get("step", i)) != i for i, row in enumerate(rows, 1)):
                return False
        except ValueError:
            return False
        for key in ("time", "time_epoch"):
            if any(key in row for row in rows):
                clocks.append([row.get(key) for row in rows])
    expected = None
    for clock in clocks:
        if not isinstance(clock, list) or len(clock) != steps:
            return False
        instants = [forecast_timestamp(t) for t in clock]
        if None in instants or any(b <= a for a, b in zip(instants, instants[1:])):
            return False
        if expected is not None and instants != expected:
            return False
        expected = instants
    return True


def forecast_price_path(payload: Any, *, horizon: int | None = None) -> list[float]:
    """Resolve one complete, chronological price path without choosing between conflicting copies."""
    if (
        not isinstance(payload, dict) or payload.get("error") or payload.get("success", True) is not True
        or payload.get("status") in ("partial", "failed", "error", "omitted")
        or payload.get("truncated") or payload.get("quantity") not in (None, "price")
    ):
        return []
    prices = []
    for key in ("forecast_price", "forecast", "forecast_series", "values", "predictions"):
        if key not in payload:
            continue
        rows = payload[key]
        if not isinstance(rows, list) or not rows:
            return []
        if horizon is None:
            horizon = len(rows)
        if len(rows) != horizon or not matches_forecast_horizon(payload, horizon):
            return []
        if not aligned_forecast_steps(payload, horizon, rows):
            return []
        series = []
        for row in rows:
            if isinstance(row, dict):
                values = [positive_quote_value(row[k]) for k in ("value", "price", "forecast_price") if k in row]
                if not values or any(v != values[0] for v in values):
                    return []
                value = values[0]
            else:
                value = positive_quote_value(row)
            if value is None:
                return []
            series.append(value)
        if prices and prices != series:
            return []
        prices = series
    return prices


def forecast_price_interval(payload: dict[str, Any], prices: list[float]) -> tuple[float, float] | None:
    """Return the terminal interval only after reconciling every price band.

    Omitted bounds are distinct from malformed evidence. Generic bounds on
    returns and transformed targets are not price intervals.
    """
    pairs = [("lower_price", "upper_price")]
    if payload.get("quantity") in (None, "price"):
        pairs.append(("lower", "upper"))
    rows = payload.get("forecast")
    reference = None
    for low, high in pairs:
        sources = []
        if low in payload or high in payload:
            sources.append((payload.get(low), payload.get(high)))
        if isinstance(rows, list) and any(isinstance(r, dict) and (low in r or high in r) for r in rows):
            if not all(isinstance(r, dict) for r in rows):
                raise ValueError("invalid forecast interval rows")
            sources.append(([r.get(low) for r in rows], [r.get(high) for r in rows]))
        for lower, upper in sources:
            if not prices or not isinstance(lower, list) or not isinstance(upper, list):
                raise ValueError("incomplete forecast price intervals")
            bounds = finite_forecast_array((lower, upper), (2, len(prices)))
            if bounds is None or not ((bounds[0] <= prices) & (prices <= bounds[1])).all():
                raise ValueError("invalid or misaligned forecast price intervals")
            if reference is not None and not (bounds == reference).all():
                raise ValueError("conflicting forecast price intervals")
            reference = bounds
    return None if reference is None else (float(reference[0, -1]), float(reference[1, -1]))
