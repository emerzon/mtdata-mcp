"""Read aligned forecast observations from compact rows and parallel series."""

from datetime import datetime, timezone
from typing import Any

from ..utils.coercion import exact_integer, finite_real
from ..utils.quote import positive_quote_value
from ..utils.time import parse_iso_utc
from .forecast_validation import forecast_interval_paths, matches_forecast_horizon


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


FORECAST_PATH_FIELDS = {
    "price": ("forecast_price", "price"),
    "return": ("forecast_return", "return"),
    "custom": ("forecast_target", "target"),
    "volatility": ("forecast_volatility", "volatility"),
}
FORECAST_ROW_KEYS = ("forecast", "forecast_series", "series", "values", "predictions")
VOLATILITY_ESTIMATES = (
    "volatility_per_bar", "volatility_annualized", "volatility_horizon", "volatility_horizon_annualized",
)


def scalar_volatility_row(
    payload: dict[str, Any], *, horizon: int | None = None, allow_labels: bool = False,
) -> dict[str, Any] | None:
    """Reconcile a horizon estimate, its displayed copies and any supplied clocks."""
    if (
        payload.get("quantity") not in (None, "volatility")
        or payload.get("success", True) is not True or payload.get("error") or payload.get("truncated")
        or payload.get("status") in ("partial", "failed", "error", "omitted")
        or any(key in payload for key, _ in FORECAST_PATH_FIELDS.values())
    ):
        return None
    sources = [payload]
    for key in FORECAST_ROW_KEYS:
        if key not in payload:
            continue
        rows = payload[key]
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            return None
        if not any(field in rows[0] for field in VOLATILITY_ESTIMATES):
            return None
        sources.append(rows[0])
    window = payload.get("forecast_window", {})
    if not isinstance(window, dict):
        return None
    try:
        steps = exact_integer(horizon if horizon is not None else payload.get("horizon", sources[-1].get("horizon_steps", 1)))
        if (
            steps < 1 or not matches_forecast_horizon(payload, steps)
            or exact_integer(window.get("bars", steps)) != steps
            or any(exact_integer(row.get("horizon_steps", steps)) != steps for row in sources)
        ):
            return None
    except ValueError:
        return None
    result: dict[str, Any] = {"horizon_steps": steps}
    for source in sources:
        for name in VOLATILITY_ESTIMATES:
            for field in (name, f"{name}_pct"):
                if field in source:
                    value = finite_real(source[field])
                    if value is None or value < 0 or value != result.setdefault(field, value):
                        return None
    if not any(key in result for key in VOLATILITY_ESTIMATES):
        return None
    clocks = [payload[key] for key in ("forecast_time", "forecast_epoch", "times") if key in payload]
    endpoints = [(row.get("start_time"), row.get("end_time")) for row in sources[1:]
                 if "start_time" in row or "end_time" in row]
    if "start" in window or "end" in window:
        endpoints.append((window.get("start"), window.get("end")))
    if clocks:
        clock = clocks[0]
        if not isinstance(clock, list) or len(clock) != steps:
            return None
        if allow_labels and len(clocks) == 1 and "forecast_epoch" not in payload and not endpoints and all(
            isinstance(t, str) and t.strip() and forecast_timestamp(t) is None for t in clock
        ):
            if len(set(clock)) != steps:
                return None
            return {**result, "start_time": clock[0], "end_time": clock[-1]}
        for other in clocks:
            if not aligned_forecast_steps({"forecast_time": clock, "forecast_epoch": other}, steps):
                return None
        endpoints.insert(0, (clock[0], clock[-1]))
    if endpoints:
        start, end = map(forecast_timestamp, endpoints[0])
        if start is None or end is None or end < start or (start == end) != (steps == 1):
            return None
        if any((forecast_timestamp(a), forecast_timestamp(b)) != (start, end) for a, b in endpoints[1:]):
            return None
        result["start_time"], result["end_time"] = endpoints[0]
    return result


def forecast_observation_path(payload: dict[str, Any], *, quantity: str, horizon: int | None = None) -> list[float]:
    """Reconcile copies of the requested quantity; reconstructed prices are distinct from returns."""
    if (
        payload.get("error") or payload.get("success", True) is not True
        or payload.get("status") in ("partial", "failed", "error", "omitted")
        or payload.get("truncated") or quantity not in FORECAST_PATH_FIELDS
    ):
        return []
    primary, field = FORECAST_PATH_FIELDS[quantity]
    keys = (primary, *FORECAST_ROW_KEYS)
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
    bounds = forecast_observation_bounds(payload, prices, quantity="price")
    return None if bounds is None else (bounds[0][-1], bounds[1][-1])


def forecast_observation_bounds(
    payload: dict[str, Any], points: list[float], *, quantity: str,
) -> tuple[list[float], list[float]] | None:
    """Reconcile named and generic intervals without mixing target and price units."""
    _, field = FORECAST_PATH_FIELDS[quantity]
    pairs = [(f"lower_{field}", f"upper_{field}")]
    if payload.get("quantity", "price") in (None, quantity):
        pairs.append(("lower", "upper"))
    reference = None
    for low, high in pairs:
        sources = []
        if low in payload or high in payload:
            sources.append((payload.get(low), payload.get(high)))
        for key in FORECAST_ROW_KEYS:
            rows = payload.get(key)
            if not isinstance(rows, list) or not any(isinstance(r, dict) and (low in r or high in r) for r in rows):
                continue
            if not all(isinstance(r, dict) for r in rows):
                raise ValueError("invalid forecast interval rows")
            sources.append(([r.get(low) for r in rows], [r.get(high) for r in rows]))
        for lower, upper in sources:
            if not points or not isinstance(lower, list) or not isinstance(upper, list):
                raise ValueError(f"incomplete forecast {quantity} intervals")
            bounds = forecast_interval_paths((lower, upper), points)
            if bounds is None:
                raise ValueError(f"invalid or misaligned forecast {quantity} intervals")
            if reference is not None and not (bounds == reference).all():
                raise ValueError(f"conflicting forecast {quantity} intervals")
            reference = bounds
    return None if reference is None else (reference[0].tolist(), reference[1].tolist())
