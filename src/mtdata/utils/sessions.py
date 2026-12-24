"""DST-aware geographic market-session classification."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

EQUITY_SESSION_DEFINITION = {
    "basis": "dst_aware_market_sessions",
    "calendar": "equity",
    "asia": "Tokyo open to London open",
    "london": "London open to New York open",
    "london_ny_overlap": "New York open to London close",
    "ny": "London close to New York close",
    "off_session": "New York close to next Tokyo open",
    "market_timezones": {
        "tokyo": "Asia/Tokyo",
        "london": "Europe/London",
        "new_york": "America/New_York",
    },
    "market_local_hours": {
        "tokyo_open": "09:00",
        "london_open": "08:00",
        "london_close": "16:30",
        "new_york_open": "09:30",
        "new_york_close": "16:00",
    },
}
FX_SESSION_DEFINITION = {
    **EQUITY_SESSION_DEFINITION,
    "calendar": "fx",
    "market_local_hours": {
        "tokyo_open": "09:00",
        "london_open": "08:00",
        "london_close": "17:00",
        "new_york_open": "08:00",
        "new_york_close": "17:00",
    },
}
CONTINUOUS_24_7_SESSION_DEFINITION = {
    **{key: value for key, value in FX_SESSION_DEFINITION.items() if key != "off_session"},
    "calendar": "continuous_24_7",
    "basis": "continuous_market",
    "off_hours": (
        "Hours outside the Asia/London/NY geographic windows. This is a 24/7 "
        "liquidity partition, not an exchange close."
    ),
}
_SESSION_DEFINITIONS = {
    definition["calendar"]: definition
    for definition in (EQUITY_SESSION_DEFINITION, FX_SESSION_DEFINITION, CONTINUOUS_24_7_SESSION_DEFINITION)
}


def _definition(session_calendar: str) -> Dict[str, Any]:
    return _SESSION_DEFINITIONS.get(session_calendar, EQUITY_SESSION_DEFINITION)


def session_boundaries_for_day(
    day: date,
    analysis_tz: Any,
    session_calendar: str = "equity",
) -> Dict[str, datetime]:
    definition = _definition(session_calendar)
    zones, hours = definition["market_timezones"], definition["market_local_hours"]

    def _at(market: str, event: str) -> datetime:
        local = datetime.combine(day, time.fromisoformat(hours[f"{market}_{event}"]), tzinfo=ZoneInfo(zones[market]))
        return local.astimezone(analysis_tz)

    return {
        "asia_open": _at("tokyo", "open"),
        "london_open": _at("london", "open"),
        "ny_open": _at("new_york", "open"),
        "london_close": _at("london", "close"),
        "ny_close": _at("new_york", "close"),
    }


def market_session_label(
    value: Any,
    *,
    analysis_tz: Any = timezone.utc,
    boundary_cache: Optional[Dict[date, Dict[str, datetime]]] = None,
    session_calendar: str = "equity",
) -> str:
    if not isinstance(value, datetime):
        return "unknown"
    dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    try:
        dt_analysis = dt.astimezone(analysis_tz or timezone.utc)
    except Exception:
        return "unknown"
    cache = boundary_cache if boundary_cache is not None else {}
    anchor_date = dt_analysis.date()
    for day in (
        anchor_date - timedelta(days=1),
        anchor_date,
        anchor_date + timedelta(days=1),
    ):
        boundaries = cache.get(day)
        if boundaries is None:
            boundaries = session_boundaries_for_day(
                day, analysis_tz or timezone.utc, session_calendar
            )
            cache[day] = boundaries
        if boundaries["asia_open"] <= dt_analysis < boundaries["london_open"]:
            return "asia"
        if boundaries["london_open"] <= dt_analysis < boundaries["ny_open"]:
            return "london"
        if boundaries["ny_open"] <= dt_analysis < boundaries["london_close"]:
            return "london_ny_overlap"
        if boundaries["london_close"] <= dt_analysis < boundaries["ny_close"]:
            return "ny"
    return "off_hours" if session_calendar == "continuous_24_7" else "off_session"


def session_definition_for_clock(
    clock_name: str, session_calendar: str = "equity"
) -> Dict[str, Any]:
    out = dict(_definition(session_calendar))
    out["clock"] = clock_name or "UTC"
    return out
