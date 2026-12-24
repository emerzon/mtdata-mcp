"""Finviz economic, earnings, and dividend calendar adapters."""

import re
from datetime import (
    date,
    datetime,
    timedelta,
    timezone,
)
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
)
from zoneinfo import ZoneInfo

from pydantic import Field

from mtdata.core.finviz.common import (
    _FINVIZ_CALENDAR_LOCAL_TIMEZONE,
    _FINVIZ_CALENDAR_LOCAL_TZ,
    _FINVIZ_NUMERIC_SUFFIX_MULTIPLIERS,
    _add_finviz_price_age,
    _append_finviz_warning,
    _apply_finviz_pagination_contract,
    _finviz_units_of_rows,
    _format_finviz_large_number,
    _normalize_finviz_output_key,
    _normalize_finviz_output_row,
    _normalize_finviz_output_rows,
    _parse_finviz_numeric_value,
    _read_finviz_screen_row,
    _run_logged_tool,
    _validate_finviz_detail,
)
from mtdata.services.finviz import dates as finviz_dates
from mtdata.services.finviz import (
    get_dividends_calendar_api,
    get_earnings_calendar,
    get_earnings_calendar_api,
    get_economic_calendar,
)
from mtdata.services.finviz.dates import (
    parse_finviz_date_only_token,
    resolve_date_range,
)
from mtdata.services.finviz.utils import (
    RELEASE_REGIONS,
    economic_release_country,
    finviz_calendar_impact,
    finviz_percent_value,
    to_float_or_none,
)
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import (
    normalize_output_detail,
    normalize_output_verbosity_detail,
)
from mtdata.shared.schema import DetailLiteral
from mtdata.utils.time import format_datetime_utc
from mtdata.utils.utils import (
    _calendar_period_bounds,
    _parse_end_datetime,
    _parse_start_datetime,
)

# Each calendar week of the economic feed costs a request.
_LONGEST_RELEASE_RANGE = timedelta(days=366)
_FINVIZ_EARNINGS_PERIODS = {
    "this-week": "This Week",
    "next-week": "Next Week",
    "previous-week": "Previous Week",
    "this-month": "This Month",
}
_FINVIZ_EARNINGS_COMPACT_FIELDS = (
    "symbol",
    "earnings_date",
    "earnings_timing",
    "report_status",
    "market_cap",
    "price",
    "price_change_pct",
    "volume",
)
_FINVIZ_EARNINGS_SESSION_TIMES = {
    (8, 30, 0): "before_market",
    (16, 30, 0): "after_market",
}
_FINVIZ_CALENDAR_TRADER_COMPACT_FIELDS = (
    "calendar_id",
    "symbol",
    "country",
    "country_code",
    "country_attribution",
    "event",
    "scheduled_at",
    "local_time",
    "local_timezone",
    "earnings_date",
    "earnings_timing",
    "event_time_precision",
    "is_earning_date_estimate",
    "ex_dividend_date",
    "exdate",
    "ex_date",
    "pay_date",
    "record_date",
    "actual_value",
    "previous_value",
    "forecast_value",
    "unit",
    "currency",
    "eps_estimate",
    "eps_actual",
    "eps_surprise",
    "eps_basis",
    "eps_reported_surprise",
    "eps_reported_basis",
    "eps_surprise_direction_conflict",
    "sales_estimate",
    "sales_actual",
    "sales_surprise",
    "one_day_price_reaction",
    "dividend",
    "amount",
    "dividend_amount",
    "ordinary_amount",
    "special_amount",
    "yield_pct",
    "impact",
    "provider_conflicts",
)
_FINVIZ_CALENDAR_STANDARD_FIELDS = (
    "calendar_id",
    "symbol",
    "country",
    "country_code",
    "country_attribution",
    "event",
    "category",
    "scheduled_at",
    "local_time",
    "local_timezone",
    "earnings_date",
    "earnings_timing",
    "event_time_precision",
    "is_earning_date_estimate",
    "ex_dividend_date",
    "exdate",
    "ex_date",
    "pay_date",
    "record_date",
    "reference",
    "reference_date",
    "actual",
    "actual_value",
    "previous",
    "previous_value",
    "forecast",
    "forecast_value",
    "unit",
    "scale",
    "currency",
    "value_parse_status",
    "eps_estimate",
    "eps_actual",
    "eps_surprise",
    "eps_basis",
    "eps_reported_surprise",
    "eps_reported_basis",
    "eps_surprise_direction_conflict",
    "sales_estimate",
    "sales_actual",
    "sales_surprise",
    "one_day_price_reaction",
    "dividend",
    "amount",
    "dividend_amount",
    "ordinary_amount",
    "special_amount",
    "yield_pct",
    "impact",
    "provider_conflicts",
)


def _calendar_input_has_clock_time(value: str) -> bool:
    text = str(value or "").strip()
    if re.search(r"T\d{1,2}:\d{2}", text):
        return True
    return bool(
        re.search(
            r"(?:^|\s)\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*(?:Z|UTC|[+-]\d{2}(?::?\d{2})?))?",
            text,
            flags=re.IGNORECASE,
        )
    )


def _parse_calendar_bound(
    value: Optional[str],
    *,
    inclusive_end: bool,
) -> Optional[Dict[str, Any]]:
    text = str(value or "").strip()
    if not text:
        return None
    ny = ZoneInfo("America/New_York")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            date_ny = datetime.strptime(text, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(
                f"Invalid calendar date {text!r}. Use a real YYYY-MM-DD date."
            ) from exc
        return {
            "date_ny": date_ny.isoformat(),
            "instant_utc": None,
            "has_time": False,
            "original": text,
        }
    period = _calendar_period_bounds(text, now=finviz_dates.finviz_now(), calendar_timezone=ny)
    if period is not None:
        return {
            "date_ny": period[int(inclusive_end)].date().isoformat(),
            "instant_utc": None,
            "has_time": False,
            "original": text,
        }
    parsed = (
        _parse_end_datetime(text) if inclusive_end else _parse_start_datetime(text)
    )
    if parsed is None:
        raise ValueError(
            f"Invalid calendar date {text!r}. Use YYYY-MM-DD, an ISO "
            "datetime, or a relative expression such as '2 days ago'."
        )
    aware_utc = parsed.replace(tzinfo=timezone.utc)
    has_time = _calendar_input_has_clock_time(text)
    return {
        "date_ny": aware_utc.astimezone(ny).date().isoformat(),
        "instant_utc": aware_utc if has_time else None,
        "has_time": has_time,
        "original": text,
    }


def _stamp_calendar_requested_bounds(
    payload: Dict[str, Any],
    *,
    start_bound: Optional[Dict[str, Any]],
    end_bound: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("success") is False:
        return payload
    out = dict(payload)
    if start_bound is not None and "supported_start" not in out:
        instant = start_bound.get("instant_utc")
        if instant is not None:
            out["start"] = format_datetime_utc(instant)
            out["start_precision"] = "timestamp"
        else:
            out["start"] = start_bound["date_ny"]
            out["start_precision"] = "date"
    if end_bound is not None:
        instant = end_bound.get("instant_utc")
        if instant is not None:
            out["end"] = format_datetime_utc(instant)
            out["end_precision"] = "timestamp"
        else:
            out["end"] = end_bound["date_ny"]
            out["end_precision"] = "date"
    return out


def _parse_finviz_calendar_time(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_FINVIZ_CALENDAR_LOCAL_TZ)
    return parsed


def _normalize_finviz_economic_calendar_time(item: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(item)
    raw_value = normalized.get("date")
    parsed = _parse_finviz_calendar_time(raw_value)
    if parsed is None:
        return normalized
    date_only = parse_finviz_date_only_token(raw_value)
    if date_only is not None:
        event_date = date_only.isoformat()
        normalized["event_time_precision"] = "date_only"
        normalized["scheduled_at"] = event_date
        normalized["date"] = event_date
        normalized.pop("local_time", None)
        normalized["local_timezone"] = _FINVIZ_CALENDAR_LOCAL_TIMEZONE
        return normalized
    local_dt = parsed.astimezone(_FINVIZ_CALENDAR_LOCAL_TZ)
    normalized["local_time"] = local_dt.replace(microsecond=0).isoformat()
    normalized["local_timezone"] = _FINVIZ_CALENDAR_LOCAL_TIMEZONE
    utc_time = parsed.astimezone(timezone.utc)
    scheduled_at = format_datetime_utc(utc_time)
    normalized["date"] = scheduled_at
    normalized["scheduled_at"] = scheduled_at
    normalized["event_time_precision"] = "exact"
    return normalized


def _normalize_finviz_reference_date(item: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve an MM/DD provider label as a calendar date, not a UTC instant."""
    normalized = dict(item)
    match = re.fullmatch(
        r"\s*(\d{1,2})/(\d{1,2})\s*",
        str(normalized.get("reference") or ""),
    )
    if match is None:
        return normalized
    try:
        month, day = (int(match.group(1)), int(match.group(2)))
        event_time = _parse_finviz_calendar_time(normalized.get("date"))
        if event_time is None:
            return normalized
        event_date = event_time.astimezone(_FINVIZ_CALENDAR_LOCAL_TZ).date()
        candidates = [
            datetime(year, month, day).date()
            for year in (event_date.year - 1, event_date.year, event_date.year + 1)
        ]
    except ValueError:
        return normalized
    reference_date = min(
        candidates,
        key=lambda candidate: abs((candidate - event_date).days),
    )
    normalized["reference_date"] = reference_date.isoformat()
    return normalized


def _normalize_finviz_earnings_calendar_time(item: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(item)
    raw_value = normalized.get("earnings_date")
    raw_text = str(raw_value or "").strip()
    if len(raw_text) <= 10:
        if raw_text:
            normalized["event_time_precision"] = "date_only"
        return normalized
    parsed = _parse_finviz_calendar_time(raw_value)
    if parsed is None:
        return normalized
    local_dt = parsed.astimezone(_FINVIZ_CALENDAR_LOCAL_TZ)
    session = _FINVIZ_EARNINGS_SESSION_TIMES.get(
        (local_dt.hour, local_dt.minute, local_dt.second)
    )
    if session is not None:
        # Finviz uses these two values as before-/after-market buckets. Publishing
        # them as second-precision release instants would invent timing precision.
        local_date = local_dt.date().isoformat()
        normalized["earnings_date"] = local_date
        normalized["date"] = local_date
        normalized["earnings_timing"] = session
        normalized["event_time_precision"] = "session_bucket"
        normalized["local_timezone"] = _FINVIZ_CALENDAR_LOCAL_TIMEZONE
        normalized.pop("local_time", None)
        return normalized
    utc_text = format_datetime_utc(parsed)
    normalized["earnings_date"] = utc_text
    normalized["date"] = utc_text
    normalized["local_time"] = local_dt.replace(microsecond=0).isoformat()
    normalized["local_timezone"] = _FINVIZ_CALENDAR_LOCAL_TIMEZONE
    normalized["event_time_precision"] = "exact"
    return normalized


def _add_finviz_calendar_impact_label(item: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(item)
    impact = finviz_calendar_impact(normalized.get("importance"))
    if impact is None and "importance" in normalized:
        normalized["importance"] = None
    if normalized.get("impact") in (None, "") and impact is not None:
        normalized["impact"] = impact
    return normalized


_ECONOMIC_RELEASE_SUFFIX_UNITS = {
    suffix: ("count", multiplier)
    for suffix, multiplier in _FINVIZ_NUMERIC_SUFFIX_MULTIPLIERS.items()
}
_ECONOMIC_RELEASE_CURRENCY_MARKERS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
}


def parse_economic_release_value(value: Any) -> Dict[str, Any]:
    """Parse a provider economic print into a numeric value plus unit/scale."""
    missing = {
        "value": None,
        "unit": None,
        "scale": None,
        "currency": None,
        "parse_status": "missing",
    }
    if value in (None, ""):
        return dict(missing)
    text = str(value).strip().replace(",", "")
    if not text or text in {"-", "N/A", "n/a", "None", "none", "null"}:
        return dict(missing)
    currency_code = None
    remainder = text
    sign = ""
    if remainder[:1] in "+-":
        sign = remainder[0]
        remainder = remainder[1:].lstrip()
    marker = remainder[:1] if remainder else ""
    if marker in _ECONOMIC_RELEASE_CURRENCY_MARKERS:
        currency_code = _ECONOMIC_RELEASE_CURRENCY_MARKERS[marker]
        remainder = remainder[1:].lstrip()
    if sign:
        remainder = f"{sign}{remainder}"
    unparseable = {
        "value": None,
        "unit": None,
        "scale": None,
        "currency": currency_code,
        "parse_status": "unparseable",
    }
    if remainder.endswith("%"):
        parsed = _parse_finviz_numeric_value(remainder)
        if parsed is None:
            return unparseable
        return {
            "value": parsed,
            "unit": "percent",
            "scale": 1.0,
            "currency": None,
            "parse_status": "ok",
        }
    parsed = _parse_finviz_numeric_value(remainder)
    if parsed is None:
        return unparseable
    suffix = remainder[-1].upper() if remainder else ""
    unit: Optional[str]
    scale: Optional[float]
    if suffix in _ECONOMIC_RELEASE_SUFFIX_UNITS:
        unit, scale = _ECONOMIC_RELEASE_SUFFIX_UNITS[suffix]
    else:
        unit, scale = None, 1.0
    if currency_code:
        unit = "currency"
    return {
        "value": parsed,
        "unit": unit,
        "scale": scale,
        "currency": currency_code,
        "parse_status": "ok",
    }


_CURRENCY_EVENT_HINTS = (
    "trade balance",
    "budget",
    "deficit",
    "surplus",
    "current account",
    "capital account",
    "account balance",
)


def _event_implies_currency_unit(item: Dict[str, Any]) -> bool:
    haystack = " ".join(
        str(item.get(field) or "")
        for field in ("event", "category")
    ).casefold()
    return any(hint in haystack for hint in _CURRENCY_EVENT_HINTS)


def _attach_economic_release_values(item: Dict[str, Any]) -> Dict[str, Any]:
    """Keep raw actual/previous/forecast strings and add parsed numerics."""
    normalized = dict(item)
    if all(
        normalized.get(field) in (None, "")
        for field in ("actual", "previous", "forecast")
    ):
        if _event_implies_currency_unit(normalized):
            normalized["unit"] = "currency"
        return normalized
    parsed_fields = {
        "actual": parse_economic_release_value(normalized.get("actual")),
        "previous": parse_economic_release_value(normalized.get("previous")),
        "forecast": parse_economic_release_value(normalized.get("forecast")),
    }
    statuses: List[str] = []
    units: List[str] = []
    scales: List[float] = []
    currencies: List[str] = []
    for field, parsed in parsed_fields.items():
        normalized[f"{field}_value"] = parsed["value"]
        status = str(parsed.get("parse_status") or "missing")
        if status != "missing":
            statuses.append(status)
        if status != "ok":
            continue
        unit = parsed.get("unit")
        scale = parsed.get("scale")
        currency = parsed.get("currency")
        if unit not in (None, ""):
            units.append(str(unit))
        if scale not in (None, ""):
            scales.append(float(scale))
        if currency not in (None, ""):
            currencies.append(str(currency))
    unique_units = list(dict.fromkeys(units))
    unique_scales = list(dict.fromkeys(scales))
    unique_currencies = list(dict.fromkeys(currencies))
    if len(unique_units) == 1:
        normalized["unit"] = unique_units[0]
    elif not unique_units and _event_implies_currency_unit(normalized):
        normalized["unit"] = "currency"
    if len(unique_scales) == 1:
        normalized["scale"] = unique_scales[0]
    if len(unique_currencies) == 1:
        normalized["currency"] = unique_currencies[0]
    if not statuses:
        normalized["value_parse_status"] = "missing"
    elif all(status == "ok" for status in statuses):
        normalized["value_parse_status"] = "ok"
    elif all(status == "unparseable" for status in statuses):
        normalized["value_parse_status"] = "unparseable"
    else:
        normalized["value_parse_status"] = "partial"
    return normalized


def _resolve_release_regions(
    country: Optional[str], currency: Optional[str]
) -> tuple[Optional[set[str]], Optional[str]]:
    """Return the country codes that both filters let through (None without a filter), or an error text."""
    if not country and not currency:
        return None, None
    names = {"USA": "US", "UK": "GB"}
    for code, (name, money) in RELEASE_REGIONS.items():
        names |= {code: code, money: code, name.replace(" ", "").upper(): code}
    wanted_code = names.get(re.sub(r"[^A-Z]", "", str(country or "").upper()))
    wanted_money = str(currency or "").strip().upper()
    if country and wanted_code is None:
        return None, f"Unsupported country filter '{country}'."
    if currency and wanted_money not in {money for _name, money in RELEASE_REGIONS.values()}:
        return None, f"Unsupported currency filter '{currency}'."
    codes = {
        code
        for code, (_name, money) in RELEASE_REGIONS.items()
        if (not country or code == wanted_code) and (not currency or money == wanted_money)
    }
    return (codes, None) if codes else (None, "country and currency filters refer to different regions.")


def _compact_finviz_calendar_item(
    item: Any,
    *,
    source_id_only: bool = True,
    mode: str = "compact",
) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    source_id = normalized.get("source_id") or normalized.get("symbol")
    if source_id_only and source_id not in (None, ""):
        normalized["source_id"] = source_id
        normalized.pop("symbol", None)
    if normalized.get("scheduled_at") in (None, "") and normalized.get("date") not in (
        None,
        "",
    ):
        normalized["scheduled_at"] = normalized["date"]
    trader_compact = str(mode or "compact") in {"compact", "summary"}
    fields = (
        _FINVIZ_CALENDAR_TRADER_COMPACT_FIELDS
        if trader_compact
        else _FINVIZ_CALENDAR_STANDARD_FIELDS
    )
    if (
        normalized.get("category") not in (None, "")
        and normalized.get("category") == normalized.get("event")
    ):
        normalized = dict(normalized)
        normalized.pop("category", None)
    omit_reported_zero = (
        normalized.get("eps_surprise_direction_conflict") is True
        and _finviz_signed_direction(normalized.get("eps_reported_surprise")) == 0
        and _finviz_signed_direction(normalized.get("eps_surprise")) not in (None, 0)
    )
    out = {
        field: normalized[field]
        for field in fields
        if field in normalized
        and normalized[field] not in (None, "")
        and not (omit_reported_zero and field == "eps_reported_surprise")
    }
    if (
        trader_compact
        and normalized.get("category") not in (None, "")
        and normalized.get("category") != normalized.get("event")
    ):
        out["category"] = normalized["category"]
    if trader_compact:
        parse_status = str(normalized.get("value_parse_status") or "").strip()
        if parse_status in {"partial", "unparseable"}:
            out["value_parse_status"] = parse_status
            out["parse_warning"] = {
                "code": "calendar_value_parse_lossy",
                "status": parse_status,
            }
            for field in ("actual", "previous", "forecast"):
                raw = normalized.get(field)
                if raw not in (None, ""):
                    out[f"raw_{field}"] = raw
    return out


def _normalize_finviz_dividend_item(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    for source, target in (
        ("amount", "dividend_amount"),
        ("ordinary", "ordinary_amount"),
        ("special", "special_amount"),
        ("yield", "yield_pct"),
    ):
        if source in normalized and target not in normalized:
            normalized[target] = normalized.pop(source)
    return normalized


def _normalize_finviz_earnings_amounts(item: Any) -> Any:
    """Convert provider million-scaled earnings amounts to base currency units."""
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    for field in ("market_cap", "sales_estimate", "sales_actual"):
        if field in normalized:
            numeric = to_float_or_none(normalized[field])
            # Without rounding, 2.01 times a million is 2009999.9999999998.
            normalized[field] = to_float_or_none(round(numeric * 1_000_000, 2)) if numeric is not None else None
    for field in ("eps_estimate", "eps_actual"):
        if field in normalized:
            normalized[field] = to_float_or_none(normalized[field])
    return normalized


def _add_release_country(item: Dict[str, Any]) -> Dict[str, Any]:
    code = economic_release_country(item.get("symbol"))
    return {
        **item,
        "country": RELEASE_REGIONS[code][0],
        "country_code": code,
        "country_attribution": "provider_coverage" if code == "US" else "inferred",
    }


def _normalize_finviz_earnings_percentages(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    for field in (
        "eps_surprise",
        "eps_reported_surprise",
        "sales_surprise",
        "one_day_price_reaction",
    ):
        if field not in normalized:
            continue
        normalized[field] = finviz_percent_value(normalized[field], fraction_input=False, decimals=None)
    return normalized


def _finviz_signed_direction(value: Any) -> Optional[int]:
    numeric = to_float_or_none(value)
    if numeric is None:
        return None
    if numeric > 0:
        return 1
    if numeric < 0:
        return -1
    return 0


def _normalize_finviz_earnings_items(
    items: List[Any],
    payload: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    normalized_items = [
        _normalize_finviz_earnings_calendar_time(item)
        if isinstance(item, dict)
        else item
        for item in items
    ]
    normalized_items = [
        _normalize_finviz_earnings_amounts(item)
        for item in normalized_items
    ]
    normalized_items = [
        _normalize_finviz_earnings_percentages(item)
        for item in normalized_items
    ]
    normalized_items = [
        _annotate_finviz_earnings_eps_bases(item)
        for item in normalized_items
    ]
    conflict_count = sum(
        1
        for item in normalized_items
        if isinstance(item, dict)
        and item.get("eps_surprise_direction_conflict") is True
    )
    if payload is not None and conflict_count:
        _append_finviz_warning(
            payload,
            (
                f"{conflict_count} earnings row(s) have conflicting EPS "
                "surprise directions across the two provider families."
            ),
        )
    return normalized_items


def _annotate_finviz_earnings_eps_bases(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    primary_present = any(
        normalized.get(field) not in (None, "")
        for field in ("eps_estimate", "eps_actual", "eps_surprise")
    )
    reported_present = normalized.get("eps_reported_surprise") not in (None, "")
    if primary_present:
        normalized["eps_basis"] = "provider_unspecified"
    if reported_present:
        normalized["eps_reported_basis"] = "provider_unspecified"
    primary_direction = _finviz_signed_direction(normalized.get("eps_surprise"))
    if primary_direction is None:
        estimate = normalized.get("eps_estimate")
        actual = normalized.get("eps_actual")
        try:
            primary_direction = _finviz_signed_direction(
                float(actual) - float(estimate)
            )
        except (TypeError, ValueError):
            primary_direction = None
    reported_direction = _finviz_signed_direction(
        normalized.get("eps_reported_surprise")
    )
    if (
        primary_direction is not None
        and reported_direction is not None
        and primary_direction != reported_direction
    ):
        normalized["eps_surprise_direction_conflict"] = True
    return normalized


def _has_economic_actual(item: Dict[str, Any]) -> bool:
    return parse_economic_release_value(item.get("actual"))["parse_status"] != "missing"


def _finviz_calendar_item_is_upcoming(
    item: Dict[str, Any],
    *,
    now: Optional[datetime] = None,
) -> bool:
    if _has_economic_actual(item):
        return False
    raw_date = item.get("scheduled_at") or item.get("date") or item.get("earnings_date")
    if raw_date in (None, ""):
        return False
    reference = now or finviz_dates.finviz_now()
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    if str(item.get("event_time_precision") or "").strip().lower() == "date_only":
        raw_text = str(raw_date).strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_text):
            try:
                event_date = datetime.strptime(raw_text, "%Y-%m-%d").date()
            except ValueError:
                return False
            today_ny = reference.astimezone(_FINVIZ_CALENDAR_LOCAL_TZ).date()
            return event_date >= today_ny
    try:
        event_time = datetime.fromisoformat(str(raw_date))
    except (TypeError, ValueError):
        return False
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)
    return event_time.astimezone(timezone.utc) >= reference.astimezone(timezone.utc)


def _upcoming_releases(items: List[Any]) -> tuple[List[Any], int]:
    now = finviz_dates.finviz_now()
    kept = []
    released = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        if _finviz_calendar_item_is_upcoming(item, now=now):
            kept.append(item)
        elif _has_economic_actual(item):
            released += 1
    return kept, released


def _finviz_calendar_row_items(
    items: List[Any],
    *,
    calendar_type: str,
    shape_detail: str,
) -> List[Any]:
    if shape_detail == "full":
        return items
    economic = str(calendar_type or "economic").strip().lower() == "economic"
    return [
        _compact_finviz_calendar_item(
            item,
            source_id_only=economic,
            mode=shape_detail,
        )
        for item in items
    ]


def _economic_calendar_numeric_unit_label(items: Any) -> str:
    row_units: list[str] = []
    has_untyped_numeric_row = False
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            unit = str(item.get("unit") or "").strip().lower()
            if unit:
                row_units.append(unit)
            elif any(
                isinstance(item.get(key), (int, float))
                for key in ("actual_value", "previous_value", "forecast_value")
            ):
                has_untyped_numeric_row = True
    unique_units = list(dict.fromkeys(row_units))
    if has_untyped_numeric_row:
        return "parsed_numeric (per-row unit; some unknown)"
    if len(unique_units) == 1:
        unit = unique_units[0]
        if unit == "percent":
            return "parsed_numeric (percent: 1.0 = 1%)"
        if unit == "count":
            return "parsed_numeric (count)"
        if unit == "currency":
            return "parsed_numeric (listing currency)"
        return f"parsed_numeric ({unit})"
    return "parsed_numeric (per-row unit)"


def _apply_finviz_calendar_units(
    out: Dict[str, Any],
    *,
    calendar_type: str,
    shape_detail: str,
) -> None:
    kind = str(calendar_type or "economic").strip().lower()
    if kind == "dividends":
        out["currency_status"] = "unavailable"
        out["units"] = {
            "dividend_amount": "unspecified_listing_currency_per_share",
            "ordinary_amount": "unspecified_listing_currency_per_share",
            "special_amount": "unspecified_listing_currency_per_share",
            "yield_pct": "percent (1.0 = 1%)",
        }
        return
    if kind == "economic":
        units = dict(out.get("units") or {})
        numeric_label = _economic_calendar_numeric_unit_label(out.get("items"))
        units.update(
            {
                "actual_value": numeric_label,
                "previous_value": numeric_label,
                "forecast_value": numeric_label,
            }
        )
        if shape_detail not in {"compact", "summary"}:
            units.update(
                {
                    "actual": "provider_text",
                    "previous": "provider_text",
                    "forecast": "provider_text",
                    "scale": "numeric_multiplier_applied_to_provider_suffix",
                }
            )
        out["units"] = units
        return
    if kind == "earnings":
        out["currency_status"] = "unavailable"
        out["amount_source_scale"] = "provider_millions_normalized_to_base_units"
        out["units"] = {
            "market_cap": "unspecified_listing_currency_base_units",
            "sales_estimate": "unspecified_listing_currency_base_units",
            "sales_actual": "unspecified_listing_currency_base_units",
            "eps_estimate": "unspecified_listing_currency_per_share",
            "eps_actual": "unspecified_listing_currency_per_share",
            "eps_surprise": "percent (1.0 = 1%)",
            "eps_reported_surprise": "percent (1.0 = 1%)",
            "sales_surprise": "percent (1.0 = 1%)",
            "one_day_price_reaction": "percent (1.0 = 1%)",
        }


def _normalize_release(event: Dict[str, Any]) -> Dict[str, Any]:
    """Name the fields of a release, and add its country, time, impact and numbers."""
    row = _normalize_finviz_output_row(event)
    for add in (
        _add_release_country,
        _normalize_finviz_economic_calendar_time,
        _add_finviz_calendar_impact_label,
        _normalize_finviz_reference_date,
        _attach_economic_release_values,
    ):
        row = add(row)
    return row


def _lies_between(row: Dict[str, Any], start: Optional[datetime], end: Optional[datetime]) -> bool:
    """Whether a release lies between two moments. One without a clock time counts with its whole New York day."""
    if start is None and end is None:
        return True
    first = _parse_finviz_calendar_time(row.get("scheduled_at"))
    if first is None:
        return False
    last = first
    if row.get("event_time_precision") == "date_only":
        last = first + timedelta(days=1) - timedelta(microseconds=1)
    return (start is None or last >= start) and (end is None or first <= end)


def _select_releases(
    events: List[Dict[str, Any]],
    *,
    regions: Optional[set[str]],
    upcoming_only: bool,
    start: Optional[datetime],
    end: Optional[datetime],
) -> tuple[List[Dict[str, Any]], int]:
    """Keep the releases that were asked for. Also counts the ones that were left out because they are out already."""
    rows = [
        row
        for row in map(_normalize_release, events)
        if (regions is None or row["country_code"] in regions) and _lies_between(row, start, end)
    ]
    return _upcoming_releases(rows) if upcoming_only else (rows, 0)


def _calendar_payload(
    result: Dict[str, Any],
    rows: List[Dict[str, Any]],
    *,
    kind: str,
    detail: str,
    limit: int,
    page: int,
    total: Optional[int],
    total_lower_bound: Optional[int] = None,
) -> Dict[str, Any]:
    """Shape the answer: keep the fields that matter in the chosen detail, and add units and pagination."""
    shape = normalize_output_detail(detail, default="compact")
    out = {_normalize_finviz_output_key(key): value for key, value in result.items() if key != "complete"}
    out |= {
        "items": _finviz_calendar_row_items(rows, calendar_type=kind, shape_detail=shape),
        "count": len(rows),
        "row_key": "items",
        "timezone": _FINVIZ_CALENDAR_LOCAL_TIMEZONE if kind == "dividends" else "UTC",
    }
    _apply_finviz_calendar_units(out, calendar_type=kind, shape_detail=shape)
    _apply_finviz_pagination_contract(
        out,
        returned=len(rows),
        limit=limit,
        page=page,
        total=total,
        total_lower_bound=total_lower_bound,
        has_more=total is None,
    )
    out["detail"] = shape
    return out


def _economic_calendar(
    *,
    impact: Optional[str],
    regions: Optional[set[str]],
    upcoming_only: bool,
    first_day: str,
    last_day: str,
    start: Optional[datetime],
    end: Optional[datetime],
    limit: int,
    page: int,
    detail: str,
) -> Dict[str, Any]:
    wanted: Dict[str, Any] = {"regions": regions, "upcoming_only": upcoming_only, "start": start, "end": end}
    matched = 0

    def page_is_full(new_events: List[Dict[str, Any]]) -> bool:
        nonlocal matched
        matched += len(_select_releases(new_events, **wanted)[0])
        return matched > page * limit

    result = get_economic_calendar(impact=impact, date_from=first_day, date_to=last_day, page_is_full=page_is_full)
    if not result.get("success"):
        return result
    rows, released = _select_releases(result["items"], **wanted)
    out = _calendar_payload(
        result,
        rows[(page - 1) * limit : page * limit],
        kind="economic",
        detail=detail,
        limit=limit,
        page=page,
        total=len(rows) if result.get("complete", True) else None,
        total_lower_bound=len(rows),
    )
    if impact:
        out["impact"] = impact
    differing = sum("provider_conflicts" in row for row in out["items"])
    if differing:
        _append_finviz_warning(
            out, f"Finviz lists {differing} of these releases twice with different values: see provider_conflicts."
        )
    if regions is not None:
        out["country_filter"] = ",".join(sorted(regions))
        if not rows and "US" not in regions:
            _append_finviz_warning(
                out,
                "Finviz's economic calendar covers US releases only. That it lists none for "
                f"{out['country_filter']} does not mean that none are due there.",
            )
    if upcoming_only:
        out["upcoming_only"] = True
        out["sort"] = "scheduled_time_ascending"
    if rows and not out["count"]:
        out["message"] = f"Page {page} is beyond the {len(rows)} matching releases."
    elif not rows:
        out["message"] = "No release matches the filters."
        if released:
            out["hint"] = f"{released} matching release(s) are out already. Pass --upcoming false to see them."
            out["filtered_released_count"] = released
        elif regions is None or "US" in regions:
            out["hint"] = "Widen impact, start or end."
    return out


def _company_calendar(kind: str, *, first_day: str, last_day: str, limit: int, page: int, detail: str) -> Dict[str, Any]:
    fetch = get_earnings_calendar_api if kind == "earnings" else get_dividends_calendar_api
    result = fetch(limit=limit, page=page, date_from=first_day, date_to=last_day)
    if not result.get("success"):
        return result
    rows = _normalize_finviz_output_rows(result["items"])
    if kind == "earnings":
        rows = _normalize_finviz_earnings_items(rows, result)
    else:
        rows = [_normalize_finviz_dividend_item(row) for row in rows]
    out = _calendar_payload(
        result, rows, kind=kind, detail=detail, limit=result["limit"], page=result["page"], total=result["total"]
    )
    if result["limit"] != limit:
        out["requested_limit"] = limit
        _append_finviz_warning(
            out, f"limit was capped from {limit} to {result['limit']} by the Finviz provider adapter."
        )
    if not result["total"]:
        out["message"] = f"Finviz lists no {kind} for these days."
        if kind == "earnings":
            out["hint"] = "calendar --kind earnings --view period lists the companies of a week, with price and volume."
    elif not rows and not result.get("partial"):
        out["message"] = f"Page {page} is beyond the {result['total']} rows of this range."
    return out


def run_finviz_calendar(
    calendar: str = "economic",
    impact: Optional[str] = None,
    country: Optional[str] = None,
    currency: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    upcoming: Optional[bool] = None,
    limit: int = 20,
    page: int = 1,
    detail: str = "compact",
) -> Dict[str, Any]:
    """Fetch a calendar of releases, earnings or dividends for a range of days."""

    try:
        start_bound = _parse_calendar_bound(start, inclusive_end=False)
        end_bound = _parse_calendar_bound(end, inclusive_end=True)
    except ValueError as exc:
        return build_error_payload(
            str(exc),
            code="invalid_date",
            operation="calendar",
            remediation=(
                "Pass YYYY-MM-DD, an ISO timestamp, or a dateparser "
                "expression such as start='2 days ago', end='today'."
            ),
        )
    time_ignored = False
    if calendar != "economic":
        for bound in (start_bound, end_bound):
            if bound is not None and bound["instant_utc"] is not None:
                bound["instant_utc"] = None
                time_ignored = True
    start_instant = None if start_bound is None else start_bound["instant_utc"]
    end_instant = None if end_bound is None else end_bound["instant_utc"]

    regions, filter_error = _resolve_release_regions(country, currency)
    if filter_error:
        return build_error_payload(
            str(filter_error),
            code="invalid_parameter",
            operation="calendar",
            remediation="Use a supported country or currency code, such as US or USD.",
        )
    first_day = None if start_bound is None else str(start_bound["date_ny"])
    last_day = None if end_bound is None else str(end_bound["date_ny"])
    if (start_instant and end_instant and end_instant < start_instant) or (
        first_day and last_day and last_day < first_day
    ):
        return build_error_payload(
            "end must be on or after start",
            code="invalid_date_range",
            operation="calendar",
            details={
                "start": format_datetime_utc(start_instant) if start_instant else first_day,
                "end": format_datetime_utc(end_instant) if end_instant else last_day,
            },
            remediation="Set end to a date or timestamp on or after start.",
        )
    first_day, last_day = resolve_date_range(
        date_from=first_day, date_to=last_day, without_dates=None if calendar == "economic" else 30
    )
    if calendar == "economic" and date.fromisoformat(last_day) - date.fromisoformat(first_day) > _LONGEST_RELEASE_RANGE:
        return build_error_payload(
            f"The economic calendar covers at most one year per request, but {first_day} to {last_day} is longer.",
            code="invalid_date_range",
            operation="calendar",
            details={"start": first_day, "end": last_day, "most_days": _LONGEST_RELEASE_RANGE.days},
            remediation="Move start and end closer together.",
        )

    if calendar == "economic":
        payload = _economic_calendar(
            impact=impact,
            regions=regions,
            upcoming_only=(start_bound is None and end_bound is None) if upcoming is None else upcoming,
            first_day=first_day,
            last_day=last_day,
            start=start_instant,
            end=end_instant,
            limit=limit,
            page=page,
            detail=detail,
        )
    else:
        payload = _company_calendar(
            calendar, first_day=first_day, last_day=last_day, limit=limit, page=page, detail=detail
        )
    if time_ignored and payload.get("success"):
        _append_finviz_warning(
            payload,
            f"The time of day in start and end was ignored: Finviz gives only the day of {calendar}. "
            "The range covers whole days in New York.",
        )
    return _stamp_calendar_requested_bounds(
        payload,
        start_bound=start_bound,
        end_bound=end_bound,
    )


def finviz_earnings(
    period: Literal["this-week", "next-week", "previous-week", "this-month"] = "this-week",
    limit: Annotated[int, Field(ge=1)] = 10,
    page: Annotated[int, Field(ge=1)] = 1,
    include_elapsed: bool = False,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """
    Get the companies that report in a week or month, with their latest price.

    Internal adapter. Public callers use ``calendar(kind='earnings', view='period')``.

    The current week and month show the reports that are still to come, unless ``include_elapsed`` is set. A report
    before the open counts as out from 09:30 New York on, one after the close from 20:00 on, because Finviz does not
    give the time of a report.
    """
    def _run() -> Dict[str, Any]:
        period_key = str(period or "").strip().lower().replace("_", "-").replace(" ", "-")
        if period_key not in _FINVIZ_EARNINGS_PERIODS:
            return build_error_payload(
                "Invalid period. Use one of: " + ", ".join(sorted(_FINVIZ_EARNINGS_PERIODS)) + ".",
                code="finviz_earnings_invalid_period",
                operation="calendar",
                valid_values={"period": list(_FINVIZ_EARNINGS_PERIODS)},
            )
        detail_error = _validate_finviz_detail(detail, operation="finviz_earnings")
        if detail_error is not None:
            return detail_error
        result = get_earnings_calendar(
            period=_FINVIZ_EARNINGS_PERIODS[period_key],
            limit=limit,
            page=page,
            include_elapsed=include_elapsed,
        )
        if not result.get("success"):
            return result

        detail_mode = normalize_output_verbosity_detail(detail, default="compact")
        rows = []
        for source in result["earnings"]:
            row = _read_finviz_screen_row(source)
            row["price_change_pct"] = row.pop("change_pct", None)
            formatted = _format_finviz_large_number(row.get("market_cap"))
            if detail_mode == "full":
                row["market_cap_formatted"] = formatted
            else:
                row = {field: row.get(field) for field in _FINVIZ_EARNINGS_COMPACT_FIELDS}
                row["market_cap"] = formatted
            rows.append({key: value for key, value in row.items() if value is not None})
        out = {key: value for key, value in result.items() if key != "earnings"}
        out |= {"period": period_key, "detail": detail_mode, "items": rows, "row_key": "items"}
        units = _finviz_units_of_rows(rows)
        if units:
            out["units"] = units
        if any("price" in row for row in rows):
            _add_finviz_price_age(out, us_shares=True)
            out["price_change_basis"] = "daily_market_move"
        if not result["reports_in_period"]:
            out["message"] = "Finviz lists no reports for this period."
        elif not result["total"]:
            out["message"] = f"All {result['reports_in_period']} reports of this period are out."
            out["hint"] = "Pass --include-elapsed true to see them, or --period next-week for the next ones."
        elif not rows:
            out["message"] = f"Page {page} is beyond the {result['total']} reports of this period."
        elif detail_mode != "full":
            out["hint"] = (
                "For estimates, results and surprises use calendar --kind earnings --view range "
                f"--start {result['period_start']} --end {result['period_end']}."
            )
        if result["limit"] != limit:
            out["requested_limit"] = limit
            _append_finviz_warning(
                out, f"limit was capped from {limit} to {result['limit']} by the Finviz provider adapter."
            )
        _apply_finviz_pagination_contract(
            out, returned=len(rows), limit=result["limit"], page=result["page"], total=result["total"]
        )
        return out

    return _run_logged_tool(
        "finviz_earnings",
        {
            "period": period,
            "limit": limit,
            "page": page,
            "include_elapsed": include_elapsed,
            "detail": detail,
        },
        _run,
    )
