"""Read aligned forecast observations from compact rows and parallel series."""

from datetime import datetime, timezone
from typing import Any

from ..utils.coercion import exact_integer
from ..utils.time import parse_iso_utc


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
