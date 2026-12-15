"""Read aligned forecast observations from compact rows and parallel series."""

from datetime import datetime, timezone
from typing import Any

from ..utils.coercion import exact_integer, finite_real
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


def aligned_forecast_steps(payload: dict[str, Any], steps: int, rows: Any = None, *other_rows: Any) -> bool:
    """Require each supplied clock to identify the same increasing target instants."""
    if steps <= 0:
        return False
    clocks = [payload[key] for key in ("forecast_time", "forecast_epoch") if key in payload]
    for series in (rows, *other_rows):
        if not isinstance(series, list) or not any(isinstance(row, dict) for row in series):
            continue
        if len(series) != steps or not all(isinstance(row, dict) for row in series):
            return False
        try:
            if any(exact_integer(row.get("step", i)) != i for i, row in enumerate(series, 1)):
                return False
        except ValueError:
            return False
        for key in ("time", "time_epoch"):
            if any(key in row for row in series):
                clocks.append([row.get(key) for row in series])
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
    if not isinstance(payload, dict) or payload.get("quantity") not in (None, "price"):
        return []
    return forecast_observation_path(payload, quantity="price", horizon=horizon)


_PATH_FIELDS = {
    "price": ("forecast_price", "price"),
    "return": ("forecast_return", "return"),
    "custom": ("forecast_target", "target"),
    "volatility": ("forecast_volatility", "volatility"),
}


def forecast_observation_path(payload: dict[str, Any], *, quantity: str, horizon: int | None = None) -> list[float]:
    """Reconcile copies of the requested quantity; reconstructed prices are distinct from returns."""
    if (
        payload.get("error") or payload.get("success", True) is not True
        or payload.get("status") in ("partial", "failed", "error", "omitted")
        or payload.get("truncated") or quantity not in _PATH_FIELDS
    ):
        return []
    primary, field = _PATH_FIELDS[quantity]
    keys = (primary, "forecast", "forecast_series", "values", "predictions")
    copies = [payload[key] for key in keys if key in payload]
    if not copies or not all(isinstance(rows, list) and rows for rows in copies):
        return []
    steps = len(copies[0]) if horizon is None else horizon
    if any(len(rows) != steps for rows in copies) or not matches_forecast_horizon(payload, steps):
        return []
    if not aligned_forecast_steps(payload, steps, *copies):
        return []
    read = positive_quote_value if quantity == "price" else finite_real
    path = []
    for rows in copies:
        series = []
        for row in rows:
            if isinstance(row, dict):
                values = [read(row[k]) for k in ("value", field, primary) if k in row]
                if not values or any(v != values[0] for v in values):
                    return []
                value = values[0]
            else:
                value = read(row)
            if value is None or (quantity == "volatility" and value < 0):
                return []
            series.append(value)
        if path and path != series:
            return []
        path = series
    return path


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
