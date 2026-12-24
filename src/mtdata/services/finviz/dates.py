"""Date normalization utilities for Finviz service."""
import datetime
import re
from contextlib import suppress
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

FINVIZ_CALENDAR_TIMEZONE = "America/New_York"
_FINVIZ_CALENDAR_TZ = ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)
_FINVIZ_DATE_ONLY_TOKEN_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})"
    r"(?:T00:00:00(?:\.0+)?(?:Z|[+-]\d{2}:?\d{2})?)?$",
    re.IGNORECASE,
)


def finviz_now() -> datetime.datetime:
    """The time in New York, which all dates of Finviz refer to."""
    return datetime.datetime.now(_FINVIZ_CALENDAR_TZ)


def _finviz_market_date(now: Optional[datetime.datetime] = None) -> datetime.date:
    """Return the current Finviz calendar date in US Eastern time."""
    current = now or finviz_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=datetime.timezone.utc)
    return current.astimezone(_FINVIZ_CALENDAR_TZ).date()


def parse_iso_date_input(value: Any, *, field_name: str) -> datetime.date:
    text = str(value).strip()
    if not text:
        raise ValueError(f"Invalid {field_name} '{value}'. Expected YYYY-MM-DD or ISO datetime")
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        return datetime.date.fromisoformat(normalized)
    except ValueError:
        pass
    try:
        return datetime.datetime.fromisoformat(normalized).date()
    except ValueError as exc:
        raise ValueError(
            f"Invalid {field_name} '{value}'. Expected YYYY-MM-DD or ISO datetime"
        ) from exc


def normalize_finviz_date_string(value: Any) -> Any:
    """Normalize dates like `Nov 07 '25` and `Nov 12, 2026` to ISO 8601."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    text = text.replace("’", "'")
    for fmt in ("%b %d '%y", "%b %d, %Y", "%b %d %Y"):
        try:
            return datetime.datetime.strptime(text, fmt).date().isoformat()
        except Exception:
            continue
    try:
        return parse_iso_date_input(text, field_name="date").isoformat()
    except ValueError:
        pass
    return value


def parse_finviz_publication_date(
    value: Any,
    *,
    now: Optional[datetime.datetime] = None,
) -> Optional[datetime.date]:
    """Parse provider values that contain a date but no publication time.

    Yearless values resolve to their most recent occurrence in the Finviz
    market timezone. They remain dates and must not be promoted to midnight
    timestamps by callers.
    """
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            return datetime.date.fromisoformat(text)
        except ValueError:
            return None
    for fmt in ("%b %d '%y", "%b %d %Y", "%b-%d-%y", "%b-%d-%Y"):
        try:
            return datetime.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    reference = _finviz_market_date(now)
    for separator, fmt in (("-", "%b-%d-%Y"), (" ", "%b %d %Y")):
        if not re.fullmatch(rf"[a-zA-Z]{{3}}{separator}\d{{1,2}}", text):
            continue
        for year in range(reference.year, reference.year - 9, -1):
            try:
                candidate = datetime.datetime.strptime(f"{text}{separator}{year}", fmt).date()
            except ValueError:
                continue
            if candidate <= reference:
                return candidate
    return None


def parse_finviz_datetime(
    value: Any,
    *,
    allow_fuzzy: bool = False,
    now: Optional[datetime.datetime] = None,
) -> Optional[datetime.datetime]:
    """Parse a Finviz wall-clock value and return an aware UTC datetime."""
    clock_only = False
    if isinstance(value, datetime.datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
            return None
        try:
            parsed = datetime.datetime.fromisoformat(text)
        except ValueError:
            parsed = None
            for fmt in (
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M",
                "%Y-%m-%d",
                "%b %d '%y",
                "%b %d %Y",
                "%I:%M%p",
                "%I:%M %p",
            ):
                try:
                    parsed = datetime.datetime.strptime(
                        text.upper() if fmt.startswith("%I") else text,
                        fmt,
                    )
                    clock_only = fmt.startswith("%I")
                    break
                except ValueError:
                    continue
            if parsed is None and allow_fuzzy:
                try:
                    from dateutil import parser as date_parser

                    parsed = date_parser.parse(text)
                except Exception:
                    return None
            if parsed is None:
                return None
    else:
        return None
    if parsed.tzinfo is None:
        if clock_only:
            current = now or finviz_now()
            if current.tzinfo is None:
                current = current.replace(tzinfo=datetime.timezone.utc)
            reference = current.astimezone(_FINVIZ_CALENDAR_TZ)
            parsed = datetime.datetime.combine(
                reference.date(),
                parsed.time(),
                tzinfo=_FINVIZ_CALENDAR_TZ,
            )
            if parsed.astimezone(datetime.timezone.utc) > (
                reference.astimezone(datetime.timezone.utc)
                + datetime.timedelta(hours=1)
            ):
                parsed -= datetime.timedelta(days=1)
        else:
            parsed = parsed.replace(tzinfo=_FINVIZ_CALENDAR_TZ)
    return parsed.astimezone(datetime.timezone.utc)


def parse_finviz_date_only_token(value: Any) -> Optional[datetime.date]:
    """Return the provider calendar date when ``value`` is explicitly date-only."""
    if isinstance(value, datetime.datetime):
        return None
    if isinstance(value, datetime.date):
        return value
    text = str(value or "").strip()
    match = _FINVIZ_DATE_ONLY_TOKEN_RE.fullmatch(text)
    if match is None:
        return None
    try:
        return datetime.date.fromisoformat(match.group(1))
    except ValueError:
        return None


def release_reference_date(reference: Any, released: datetime.date) -> Optional[str]:
    """Add the year to the period of a release, such as 12/19: the one that puts it nearest to the day of the release."""
    match = re.fullmatch(r"\s*(\d{1,2})/(\d{1,2})\s*", str(reference or ""))
    candidates = []
    for year in (released.year - 1, released.year, released.year + 1) if match else ():
        with suppress(ValueError):  # 29 February, or no date at all
            candidates.append(datetime.date(year, int(match[1]), int(match[2])))
    nearest = min(candidates, key=lambda day: abs(day - released), default=None)
    return nearest.isoformat() if nearest else None


def normalize_finviz_dates_in_rows(
    rows: List[Dict[str, Any]], *keys: str
) -> List[Dict[str, Any]]:
    """Normalize date strings in specified columns of row dictionaries."""
    out: List[Dict[str, Any]] = []
    wanted = set(keys)
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_out = dict(row)
        for key in wanted:
            if key in row_out:
                row_out[key] = normalize_finviz_date_string(row_out.get(key))
        out.append(row_out)
    return out


def finviz_earnings_period_window(
    period_key: str,
    reference_date: datetime.date,
) -> tuple[datetime.date, datetime.date]:
    """Resolve the calendar bounds used to interpret yearless earnings dates."""
    week_start = reference_date - datetime.timedelta(days=reference_date.weekday())
    if period_key == "next-week":
        start = week_start + datetime.timedelta(days=7)
        return start, start + datetime.timedelta(days=6)
    if period_key == "previous-week":
        start = week_start - datetime.timedelta(days=7)
        return start, start + datetime.timedelta(days=6)
    if period_key == "this-month":
        start = reference_date.replace(day=1)
        next_month = (
            start.replace(year=start.year + 1, month=1)
            if start.month == 12
            else start.replace(month=start.month + 1)
        )
        return start, next_month - datetime.timedelta(days=1)
    return week_start, week_start + datetime.timedelta(days=6)


def parse_finviz_earnings_date(
    value: Any,
    *,
    reference_date: Optional[datetime.date] = None,
    period_window: Optional[tuple[datetime.date, datetime.date]] = None,
) -> Optional[datetime.date]:
    """Parse a Finviz earnings token such as ``Aug 12/a`` into a date."""
    if value in (None, ""):
        return None
    date_part = str(value).strip().split("/", 1)[0].strip()
    if not date_part:
        return None
    try:
        return datetime.date.fromisoformat(date_part)
    except ValueError:
        pass

    reference = reference_date or _finviz_market_date()
    candidates: List[datetime.date] = []
    for year in (reference.year - 1, reference.year, reference.year + 1):
        for fmt in ("%b %d %Y", "%B %d %Y"):
            try:
                parsed = datetime.datetime.strptime(
                    f"{date_part} {year}", fmt
                ).date()
            except ValueError:
                continue
            candidates.append(parsed)
            break
    if period_window is not None:
        start, end = period_window
        within = [candidate for candidate in candidates if start <= candidate <= end]
        if within:
            return min(within, key=lambda candidate: abs(candidate - reference))
        return None
    if candidates:
        return min(candidates, key=lambda candidate: abs(candidate - reference))
    return None


def resolve_date_range(
    *, date_from: Optional[str], date_to: Optional[str], default_days: int = 7, without_dates: Optional[int] = None
) -> tuple[str, str]:
    """Fill in the missing end of a date range.

    A range starts today in New York. With only a past end it covers the ``default_days`` before that end. It ends
    ``default_days`` after its start, or ``without_dates`` if neither end is given. The messages use the names of the
    tool's parameters, start and end.
    """
    today = _finviz_market_date()
    start = parse_iso_date_input(date_from, field_name="start") if date_from else None
    end = parse_iso_date_input(date_to, field_name="end") if date_to else None
    if start is None:
        start = today if end is None or end >= today else end - datetime.timedelta(days=default_days)
    if end is None:
        days = default_days if date_from or without_dates is None else without_dates
        end = start + datetime.timedelta(days=days)
    if end < start:
        raise ValueError("end must be on or after start")
    return start.isoformat(), end.isoformat()


__all__ = [
    "FINVIZ_CALENDAR_TIMEZONE",
    "parse_iso_date_input",
    "normalize_finviz_date_string",
    "normalize_finviz_dates_in_rows",
    "parse_finviz_publication_date",
    "parse_finviz_datetime",
    "parse_finviz_date_only_token",
    "release_reference_date",
    "finviz_earnings_period_window",
    "parse_finviz_earnings_date",
    "resolve_date_range",
]
