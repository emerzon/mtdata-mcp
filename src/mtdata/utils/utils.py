import math
import re
from calendar import monthrange
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from .coercion import coerce_cli_scalar
from .time import as_utc, format_datetime_utc, lies_in_the_future, present


def _positive_float_attr(obj: Any, *names: str) -> Optional[float]:
    """Return the first finite, strictly-positive float among *names* on *obj*.

    Tries each attribute name in order, accepting only real numeric values
    (``int``/``float``, excluding ``bool``) and skipping non-numeric,
    non-finite, and non-positive values.  Returns ``None`` when no attribute
    yields a positive float.
    """
    if obj is None:
        return None
    for name in names:
        value = getattr(obj, name, None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric) and numeric > 0.0:
            return numeric
    return None


def _normalize_ohlcv_arg(ohlcv: Optional[str]) -> Optional[Set[str]]:
    """Normalize user-provided OHLCV selection into a set of letters.

    Accepts forms like: 'close', 'price', 'ohlc', 'ohlcv', 'all', 'cl', 'OHLCV',
    or names 'open,high,low,close,volume'. Returns None when not specified.
    """
    if ohlcv is None:
        return None
    text = str(ohlcv).strip()
    if text == "":
        return None
    t = text.lower()
    if t in ("all", "ohlcv"):
        return {"O", "H", "L", "C", "V"}
    if t in ("ohlc",):
        return {"O", "H", "L", "C"}
    if t in ("price", "close"):
        return {"C"}
    mapping = {
        "o": "O", "open": "O",
        "h": "H", "high": "H",
        "l": "L", "low": "L",
        "c": "C", "close": "C", "price": "C",
        "v": "V", "vol": "V", "volume": "V", "tick_volume": "V",
    }
    if t in mapping:
        return {mapping[t]}
    # Compact letters like 'cl', 'oh', etc.
    if all(ch in "ohlcv" for ch in t):
        return {ch.upper() for ch in t}
    # Comma separated names
    parts = [p.strip().lower() for p in t.replace(";", ",").split(",") if p.strip() != ""]
    if not parts:
        return None
    out: Set[str] = set()
    unknown: list[str] = []
    for p in parts:
        key = mapping.get(p)
        if key:
            out.add(key)
        else:
            unknown.append(p)
    if unknown:
        valid = "open, high, low, close, volume (or o,h,l,c,v)"
        raise ValueError(
            f"Invalid ohlcv token(s): {', '.join(unknown)}. Use {valid}."
        )
    return out or None


def _normalize_limit(limit: Optional[Any]) -> Optional[int]:
    try:
        if limit is None:
            return None
        if isinstance(limit, str):
            limit = limit.strip()
            if not limit:
                return None
        value = int(float(limit))
        return value if value > 0 else None
    except Exception:
        return None


def _table_from_rows(headers: List[str], rows: List[List[Any]]) -> Dict[str, Any]:
    """Build a normalized tabular payload for results.

    Returns a dict with at least:
    - data: list[dict] rows (keys follow the provided headers order)
    - success: True
    - count: number of data rows
    """
    cols = [str(h) for h in (headers or [])]
    items: List[Dict[str, Any]] = []
    for row in rows or []:
        item: Dict[str, Any] = {}
        for idx, col in enumerate(cols):
            item[col] = row[idx] if idx < len(row) else None
        items.append(item)
    return {
        "data": items,
        "row_key": "data",
        "success": True,
        "count": len(items),
    }


def _unique_mapping(pairs: list[tuple[Any, Any]]) -> Dict[str, Any]:
    result = {}
    for raw_key, value in pairs:
        key = str(raw_key)
        if key in result:
            raise ValueError(f"Duplicate mapping key: {key!r}.")
        result[key] = value
    return result


def parse_kv_or_json(obj: Any) -> Dict[str, Any]:
    """Parse params/features provided as dict, JSON string, or k=v pairs into a dict.

    - Dict: shallow-copied and returned
    - JSON-like string: parsed via json.loads (dict or list-of-pairs)
    - Plain string: split on whitespace/commas into k=v assignments
    """
    import json

    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return {}
        if s.startswith(('{', '[')):
            try:
                parsed = json.loads(s, object_pairs_hook=_unique_mapping)
                if isinstance(parsed, dict):
                    return dict(parsed)
                # Accept list-of-pairs JSON (e.g., [["k","v"],["k2","v2"]])
                if isinstance(parsed, list) and all(isinstance(item, list) and len(item) == 2 for item in parsed):
                    return _unique_mapping(parsed)
                raise ValueError("JSON mapping input must be an object or list of pairs.")
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON mapping: {exc.msg}.") from exc
        s = " ".join(s.split())  # The pattern below needs minutes for a run of 4,000 blanks.
        # Parse k=v / k:v assignments. Commas split assignments only when a new key follows.
        import re
        if s.startswith(",") or s.endswith(",") or ",," in s:
            raise ValueError("Malformed mapping delimiter; remove stray commas.")
        out: Dict[str, Any] = {}
        key_pattern = r"(?:[A-Za-z_][\w.\-]*|\*)"
        pair_pattern = re.compile(
            rf"(?:^|[\s,])({key_pattern})\s*([=:])\s*(.*?)\s*"
            rf"(?=(?:[\s,]+{key_pattern}\s*[=:])|$)"
        )
        matches = list(pair_pattern.finditer(s))
        if not matches:
            raise ValueError("Malformed mapping; use JSON or complete key=value pairs.")

        cursor = 0
        for m in matches:
            unmatched = s[cursor:m.start()]
            if unmatched.strip(" \t\r\n,"):
                raise ValueError(
                    f"Malformed mapping fragment: {unmatched.strip()!r}; "
                    "use complete key=value pairs."
                )
            k = str(m.group(1) or '').strip()
            v = str(m.group(3) or '').strip().strip(',')
            # A path such as C:\foo.json is no mapping.
            if len(k) == 1 and v.startswith(("\\", "/")):
                raise ValueError(f"Malformed mapping fragment: {m.group(0).strip()!r}.")
            if not v or v.startswith(("=", ":")):
                raise ValueError(
                    f"Malformed value for {k!r}; use exactly one assignment operator."
                )
            if k in out:
                raise ValueError(f"Duplicate mapping key: {k!r}.")
            out[k] = coerce_cli_scalar(v)
            cursor = m.end()
        trailing = s[cursor:]
        if trailing.strip(" \t\r\n,"):
            raise ValueError(
                f"Malformed mapping fragment: {trailing.strip()!r}; "
                "use complete key=value pairs."
            )
        return out
    return {}


def to_float_np(
    values: Any,
    *,
    coerce: bool = True,
    drop_na: bool = False,
    finite_only: bool = False,
    return_mask: bool = False,
) -> "np.ndarray | Tuple[np.ndarray, 'np.ndarray']":
    """Convert a pandas Series/array-like to a float NumPy array.

    - coerce=True uses `pd.to_numeric(errors='coerce')` to convert invalids to NaN.
    - drop_na=True removes NaN entries from the returned array (mask applied).
    - finite_only=True removes non-finite entries (NaN, inf, -inf).
    - return_mask=True returns (array, mask) where mask marks kept elements.

    Notes: When both drop_na and finite_only are False, the original length is preserved.
    """
    try:
        ser = pd.Series(values)

        arr = (
            pd.to_numeric(ser, errors="coerce").astype(float).to_numpy()
            if coerce
            else ser.astype(float).to_numpy()
        )

        mask = None
        if drop_na or finite_only:
            if finite_only:
                mask = np.isfinite(arr)
            else:
                mask = ~pd.isna(arr)
            arr = arr[mask]
        if return_mask:
            if mask is None:
                mask = np.ones(arr.shape, dtype=bool)
            return arr, mask
        return arr
    except Exception:
        # Fallbacks
        try:
            arr = np.asarray(values, dtype=float)
            if drop_na or finite_only:
                m = np.isfinite(arr) if finite_only else ~pd.isna(arr)
                arr = arr[m]
                if return_mask:
                    return arr, m
            elif return_mask:
                return arr, np.ones(arr.shape, dtype=bool)
            return arr
        except Exception:
            empty = np.asarray([], dtype=float)
            if return_mask:
                return empty, np.asarray([], dtype=bool)
            return empty


def _ask_dateparser(text: str, now: datetime, **settings: Any) -> Any:
    """Let dateparser read a text. Words such as yesterday count from ``now``. If that is naive, and the text names a zone,
    dateparser takes it for UTC."""
    from dateparser.date import DateData, DateDataParser  # loads slowly

    if re.match(r"\d{4}-\d{2}-\d{2}(?:$|[T ])", text):
        try:
            date.fromisoformat(text[:10])
        except ValueError:
            return DateData()  # It would take 2026-13-01 for 13 January.
    if re.match(r"\d{1,2}\.\d{1,2}\.\d", text):
        settings["DATE_ORDER"] = "DMY"  # Whoever writes dots puts the day first.
    settings = {"PREFER_DAY_OF_MONTH": "first", "RELATIVE_BASE": now} | settings
    found = DateDataParser(settings=settings).get_date_data(text)
    if found.period in ("month", "year", "time"):
        # Since 1.5, dateparser also moves a distance such as "3 months ago" to the preferred day of the month.
        distance = DateDataParser(
            locales=[found.locale],
            settings=settings | {"PREFER_DAY_OF_MONTH": "current", "PARSERS": ["relative-time"]},
        ).get_date_data(text)
        if distance.date_obj is not None:
            return distance
    if found.period == "quarter":
        # Of the three months, dateparser takes the one that stands where the present month stands in its own quarter.
        first, last = _days_of_period(found.date_obj.date(), "quarter")
        day = last if settings["PREFER_DAY_OF_MONTH"] == "last" else first
        found.date_obj = datetime.combine(day, time.min, found.date_obj.tzinfo)
    return found


def _resolve_iana_timezone_datetime(
    value: str, now: Optional[datetime] = None,
) -> tuple[Optional[datetime], Optional[Dict[str, Any]]]:
    """Resolve an IANA-zone local time or describe its DST transition conflict."""
    try:
        local_text, timezone_name = str(value).strip().rsplit(maxsplit=1)
    except ValueError:
        return None, None
    if "/" not in timezone_name:
        return None, None
    try:
        local_zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return None, None
    local_now = as_utc(now or present()).astimezone(local_zone).replace(tzinfo=None)
    local_time = _ask_dateparser(local_text, local_now, RETURN_AS_TIMEZONE_AWARE=False).date_obj
    if local_time is None or local_time.tzinfo is not None:
        return None, None

    # A named local time at a daylight-saving transition can be nonexistent or
    # ambiguous. Do not silently select a different instant for either case.
    fold_zero = local_time.replace(tzinfo=local_zone, fold=0)
    fold_one = local_time.replace(tzinfo=local_zone, fold=1)
    roundtrip_zero = fold_zero.astimezone(timezone.utc).astimezone(local_zone)
    roundtrip_one = fold_one.astimezone(timezone.utc).astimezone(local_zone)
    zero_is_valid = roundtrip_zero.replace(tzinfo=None) == local_time
    one_is_valid = roundtrip_one.replace(tzinfo=None) == local_time
    if fold_zero.utcoffset() != fold_one.utcoffset():
        value_text = str(value).strip()
        if zero_is_valid and one_is_valid:
            choices = [fold_zero.isoformat(), fold_one.isoformat()]
            return None, {
                "success": False,
                "error": (
                    f"Local time {local_text!r} is ambiguous in {timezone_name}: "
                    "it occurs twice when daylight-saving time ends."
                ),
                "error_code": "ambiguous_local_time",
                "details": {
                    "value": value_text,
                    "timezone": timezone_name,
                    "offset_choices": choices,
                },
                "remediation": (
                    "Choose the intended instant with an explicit ISO 8601 offset, "
                    f"for example {choices[0]} or {choices[1]}."
                ),
            }
        nearby = sorted(
            {
                roundtrip_zero.replace(fold=0).isoformat(),
                roundtrip_one.replace(fold=0).isoformat(),
            }
        )
        return None, {
            "success": False,
            "error": (
                f"Local time {local_text!r} does not exist in {timezone_name}: "
                "the clock skips it when daylight-saving time starts."
            ),
            "error_code": "nonexistent_local_time",
            "details": {
                "value": value_text,
                "timezone": timezone_name,
                "nearest_valid_local_times": nearby,
            },
            "remediation": (
                "Choose an existing local time with an explicit ISO 8601 offset, "
                f"for example {nearby[-1]}."
            ),
        }
    utc_time = fold_zero.astimezone(timezone.utc)
    if not zero_is_valid:
        return None, None
    return utc_time.replace(tzinfo=None), None


def _iana_timezone_datetime_issue(value: str) -> Optional[Dict[str, Any]]:
    """Return a structured DST issue for an otherwise valid IANA local time."""
    _, issue = _resolve_iana_timezone_datetime(value)
    return issue


def _parse_iana_timezone_datetime(value: str, now: datetime) -> Optional[datetime]:
    """Parse a local datetime ending in an IANA zone name into naive UTC."""
    parsed, _ = _resolve_iana_timezone_datetime(value, now)
    return parsed


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# dateparser takes these names for moments. The number tells how many periods they are away from the present one.
_NAMED_PERIODS = {"yesterday": ("day", -1), "today": ("day", 0), "tomorrow": ("day", 1)} | {
    f"{word} {kind}": (kind, step)
    for word, step in (("last", -1), ("this", 0), ("next", 1))
    for kind in ("week", "month", "year")
}


def _days_of_period(day: date, kind: str) -> tuple[date, date]:
    """Return the first and the last day of the week, month, quarter or year that holds a day."""
    if kind == "week":
        monday = day - timedelta(days=day.weekday())
        return monday, monday + timedelta(days=6)
    if kind == "month":
        return day.replace(day=1), day.replace(day=monthrange(day.year, day.month)[1])
    if kind == "quarter":
        last_month = day.month + -day.month % 3
        return day.replace(month=last_month - 2, day=1), day.replace(month=last_month, day=monthrange(day.year, last_month)[1])
    if kind == "year":
        return day.replace(month=1, day=1), day.replace(month=12, day=31)
    return day, day


def _named_period(name: str, today: date) -> Optional[tuple[date, date, str]]:
    """Return the days and the kind of a period such as yesterday, last week and next friday."""
    if name in _NAMED_PERIODS:
        kind, step = _NAMED_PERIODS[name]
        first, last = _days_of_period(today, kind)
        if step:
            first, last = _days_of_period(first - timedelta(days=1) if step < 0 else last + timedelta(days=1), kind)
        return first, last, kind
    which, _, weekday = name.partition(" ")
    if which in ("last", "next") and weekday in _WEEKDAYS:
        days = (_WEEKDAYS.index(weekday) - today.weekday()) % 7
        day = today + timedelta(days=days - 7 if which == "last" else days or 7)
        return day, day, "day"
    return None


def _read_moment(text: str, now: datetime) -> tuple[Optional[datetime], Optional[str]]:
    """Read a text as a moment. If it only names a day, month, quarter or year, return which of them as well."""
    zoned = _parse_iana_timezone_datetime(text, now)
    if zoned is not None:
        return zoned, None
    # ISO-shaped values are an automation contract, not natural language.
    if re.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])", text):
        normalized_iso = re.sub(r"\s+UTC$", "+00:00", text, flags=re.IGNORECASE)
        if normalized_iso.endswith(("Z", "z")):
            normalized_iso = normalized_iso[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(normalized_iso)
        except ValueError:
            return None, None
        return as_utc(moment).replace(tzinfo=None), "day" if len(text) == 10 else None
    found = _ask_dateparser(
        text, now, RETURN_AS_TIMEZONE_AWARE=True, TIMEZONE="UTC", TO_TIMEZONE="UTC", RETURN_TIME_AS_PERIOD=True,
    )
    if found.date_obj is None:
        return None, None
    moment = found.date_obj.replace(tzinfo=None)
    # A distance such as "2 days ago" counts as a day, too, but keeps the time of day.
    is_whole = found.period in ("day", "month", "quarter", "year") and moment.time() == time.min
    return moment, found.period if is_whole else None


def _read_date(value: Any, now: datetime) -> Optional[tuple[datetime, datetime, Optional[str]]]:
    """Read a text as its first moment, its last one, and the kind of period that it names.

    A time of day or a distance from ``now`` is a single moment without a kind. ``now`` is the naive present time on
    the calendar whose days count.
    """
    text = " ".join(str(value or "").split())
    if not text:
        return None
    named = _named_period(text.lower(), now.date())
    if named is None:
        moment, kind = _read_moment(text, now)
        if moment is None or kind is None:
            return None if moment is None else (moment, moment, None)
        named = (*_days_of_period(moment.date(), kind), kind)
    return datetime.combine(named[0], time.min), datetime.combine(named[1], time.max), named[2]


def _calendar_period_bounds(
    value: Any,
    *,
    now: Optional[datetime] = None,
    calendar_timezone: Any = timezone.utc,
) -> Optional[tuple[datetime, datetime, str]]:
    """Return the inclusive bounds of a day, week, month, quarter or year that a text names, and which of them it is."""
    found = _read_date(value, (now or present()).astimezone(calendar_timezone or timezone.utc).replace(tzinfo=None))
    return None if found is None or found[2] is None else found


def _parse_start_datetime(value: Any, *, now: Optional[datetime] = None) -> Optional[datetime]:
    """Parse a date/time string, including IANA zone names, into naive UTC. A period stands for its first moment."""
    found = _read_date(value, as_utc(now or present()).replace(tzinfo=None))
    return None if found is None else found[0]


def _parse_end_datetime(value: Any, *, now: Optional[datetime] = None) -> Optional[datetime]:
    """Parse an inclusive range end into naive UTC. A period stands for its last moment."""
    found = _read_date(value, as_utc(now or present()).replace(tzinfo=None))
    return None if found is None else found[1]


def names_a_period(value: Any) -> bool:
    """Tell whether a text names a whole day, week, month, quarter or year, not a moment."""
    return _calendar_period_bounds(value) is not None


def _is_in_progress_calendar_day_end(
    value: Optional[str],
    end_dt: datetime,
    now_naive: datetime,
) -> bool:
    """True for an inclusive current-day bound such as YYYY-MM-DD or 'today'."""
    if end_dt.date() != now_naive.date():
        return False
    text = str(value or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return True
    if re.search(r"T\d{1,2}:\d{2}", text) or re.search(r"\s\d{1,2}:\d{2}", text):
        return False
    return bool(text)


def validate_historical_range(
    start: Optional[str],
    end: Optional[str],
    *,
    now: Optional[datetime] = None,
    until_now: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return a stable validation error for invalid or future-only history bounds.

    With ``until_now``, the caller reads a period that is not over yet until now, so its end may lie in the future.
    """
    start_dt = _parse_start_datetime(start) if start else None
    end_dt = _parse_end_datetime(end) if end else None
    invalid_fields = []
    if start and start_dt is None:
        if issue := _iana_timezone_datetime_issue(start):
            issue = dict(issue)
            issue["details"] = {
                **dict(issue.get("details") or {}),
                "field": "start",
            }
            return issue
        invalid_fields.append({"field": "start", "value": str(start)[:200]})
    if end and end_dt is None:
        if issue := _iana_timezone_datetime_issue(end):
            issue = dict(issue)
            issue["details"] = {
                **dict(issue.get("details") or {}),
                "field": "end",
            }
            return issue
        invalid_fields.append({"field": "end", "value": str(end)[:200]})
    if invalid_fields:
        invalid_text = ", ".join(
            f"{item['field']}={item['value']!r}" for item in invalid_fields
        )
        return {
            "success": False,
            "error": (
                f"Could not parse historical datetime bound(s): {invalid_text}. "
                "Accepted formats include YYYY-MM-DD, ISO 8601 timestamps such as "
                "2026-08-12T14:30:00Z, and supported natural calendar periods."
            ),
            "error_code": "invalid_datetime",
            "details": {"invalid_fields": invalid_fields},
            "remediation": (
                "Correct the listed start/end value using an ISO 8601 date or "
                "timestamp."
            ),
        }
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        return {
            "success": False,
            "error": "start must be before or equal to end.",
            "error_code": "invalid_date_range",
        }
    now_utc = (now or present()).astimezone(timezone.utc)
    now_naive = now_utc.replace(tzinfo=None)
    if start_dt is not None and lies_in_the_future(start_dt, now=now_utc):
        return {
            "success": False,
            "error": (
                f"start datetime {start_dt.isoformat()}Z is in the future; "
                "no historical data is available for future dates."
            ),
            "error_code": "future_date_range",
            "details": {
                "resolved_start": f"{start_dt.isoformat()}Z",
                "resolved_end": f"{end_dt.isoformat()}Z" if end_dt else None,
                "current_time": format_datetime_utc(now_utc),
            },
            "remediation": "Choose a start datetime at or before the current time.",
        }
    if end_dt is not None and not until_now and lies_in_the_future(end_dt, now=now_utc):
        if not _is_in_progress_calendar_day_end(end, end_dt, now_naive):
            return {
                "success": False,
                "error": (
                    f"end datetime {end_dt.isoformat()}Z is in the future; "
                    "historical ranges must have elapsed."
                ),
                "error_code": "future_date_range",
                "details": {
                    "resolved_start": f"{start_dt.isoformat()}Z" if start_dt else None,
                    "resolved_end": f"{end_dt.isoformat()}Z",
                    "current_time": format_datetime_utc(now_utc),
                },
                "remediation": "Choose an end datetime at or before the current time.",
            }
    return None


def _utc_epoch_seconds(dt: datetime) -> float:
    """Convert a datetime to UTC epoch seconds, treating naive values as UTC.

    Python's `datetime.timestamp()` interprets naive datetimes as *local time*,
    which can silently shift values when the host isn't running in UTC.
    """
    return as_utc(dt).timestamp()

