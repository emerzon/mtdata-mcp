"""Finviz data as plain dictionaries: company pages, screens, performance tables, news and calendars."""

import datetime
import json
import logging
from bisect import bisect_left
from functools import wraps
from typing import Any, Callable, Dict, List, Literal, Optional
from zoneinfo import ZoneInfo

from ...shared.symbols import normalize_equity_provider_symbol
from ...utils.time import format_datetime_utc
from ..news_text import normalize_news_text
from . import dates
from .client import download_times
from .dates import (
    FINVIZ_CALENDAR_TIMEZONE,
    _finviz_market_date,
    align_to_next_monday_if_weekend,
    finviz_earnings_period_window,
    normalize_finviz_dates_in_rows,
    parse_finviz_date_only_token,
    parse_finviz_earnings_date,
    resolve_date_range,
)
from .errors import FinvizNoData, finviz_failure
from .pages import (
    CALENDAR_PAGE_ROWS,
    SCREEN_PAGE_ROWS,
    calendar_page,
    company_page,
    economic_page,
    insider_page,
    news_page,
    performance_page,
    screen_page,
)
from .pagination import _sanitize_row, paginate_finviz_records, sanitize_pagination
from .utils import (
    crypto_day_week_identical,
    finviz_calendar_impact,
)

logger = logging.getLogger(__name__)


# When a report counts as out. Finviz gives only the day and the session, so a report after the close gets the whole
# evening: at 16:01 none of them can be out yet.
_REPORT_SESSIONS = {
    "/b": ("before_market", datetime.time(9, 30)),
    "/a": ("after_market", datetime.time(20, 0)),
}
_MARKET_CLOSE = datetime.time(16, 0)


def _answer(endpoint: str, *, company: bool = False) -> Callable[..., Any]:
    """Let a service function return just its data. A failure becomes an answer that says what went wrong."""

    def decorate(fetch: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
        @wraps(fetch)
        def answer(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            try:
                with download_times() as times:
                    out = fetch(*args, **kwargs)
                return {"success": True, **out, "data_fetched_at": format_datetime_utc(min(times, default=dates.finviz_now()))}
            except Exception as exc:
                symbol = kwargs.get("symbol", args[0] if args else None) if company else None
                ticker = normalize_equity_provider_symbol(symbol) if company else None
                failure = finviz_failure(exc, symbol=ticker, endpoint=endpoint)
                unexpected = failure["error_code"] == "finviz_unavailable"
                logger.warning("Finviz %s failed: %s", endpoint, exc, exc_info=unexpected)
                return failure

        return answer

    return decorate


def _read_rows(
    load: Callable[[int], tuple[List[Dict[str, Any]], int]], page_rows: int, *, start: int, count: int
) -> tuple[List[Dict[str, Any]], int]:
    """Read ``count`` rows from position ``start`` on. Only the Finviz pages of ``page_rows`` that hold them are loaded."""
    number, skip = start // page_rows + 1, start % page_rows
    rows, total = load(number)
    while len(rows) < skip + count and number * page_rows < total:
        number += 1
        more, _total = load(number)
        if not more:
            break
        rows = rows + more
    return rows[skip : skip + count], total


def _strip_string_fields_in_rows(rows: List[Dict[str, Any]], *keys: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    wanted = set(keys)
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_out = dict(row)
        for key in wanted:
            value = row_out.get(key)
            if isinstance(value, str):
                row_out[key] = normalize_news_text(value)
        out.append(row_out)
    return out


_FINVIZ_SCREEN_ORDER_ALIASES = {
    "ticker": "Ticker",
    "symbol": "Ticker",
    "company": "Company",
    "marketcap": "Market Cap.",
    "market_cap": "Market Cap.",
    "market_capitalization": "Market Cap.",
    "price": "Price",
    "volume": "Volume",
    "change": "Change",
}


def _resolve_finviz_screen_order(order: Any) -> tuple[str, bool, str]:
    text = str(order or "").strip()
    if not text:
        return "Market Cap.", False, "-marketcap"
    ascend = True
    if text.startswith("-"):
        ascend = False
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()
    key = text.strip().lower().replace(" ", "_").replace(".", "")
    return _FINVIZ_SCREEN_ORDER_ALIASES.get(key, text), ascend, str(order)


def _drop_duplicate_day_week_performance(rows: List[Dict[str, Any]]) -> bool:
    if not crypto_day_week_identical(rows):
        return False
    for row in rows:
        row.pop("Perf Week", None)
    return True


def _company(symbol: str, part: str) -> tuple[str, Any]:
    ticker = normalize_equity_provider_symbol(symbol)
    content = company_page(ticker)[part]
    if isinstance(content, Exception):
        raise content
    return ticker, content


@_answer("company", company=True)
def get_company_name(symbol: str) -> Dict[str, Any]:
    """Get the name of a company. The other functions for companies read the same page, which is loaded only once."""
    ticker, name = _company(symbol, "name")
    return {"symbol": ticker, "company": name}


@_answer("fundamentals", company=True)
def get_stock_fundamentals(symbol: str) -> Dict[str, Any]:
    """Get the metrics of a company as Finviz prints them, for example P/E, EPS, market cap and sector."""
    ticker, metrics = _company(symbol, "fundamentals")
    return {"symbol": ticker, "fundamentals": _sanitize_row(metrics)}


@_answer("description", company=True)
def get_stock_description(symbol: str) -> Dict[str, Any]:
    """Get the description of a company."""
    ticker, description = _company(symbol, "description")
    return {"symbol": ticker, "description": description}


@_answer("news", company=True)
def get_stock_news(symbol: str, limit: int = 20, page: int = 1) -> Dict[str, Any]:
    """Get the headlines of a company's page with title, link, date and source."""
    ticker, rows = _company(symbol, "news")
    if not rows:
        raise FinvizNoData(f"Finviz lists no news for {ticker}.")
    news, total, _limit, page, pages = paginate_finviz_records(rows, limit=limit, page=page)
    return {
        "symbol": ticker,
        "count": len(news),
        "total": total,
        "page": page,
        "pages": pages,
        "news": _strip_string_fields_in_rows(news, "Title", "Source", "Date", "Link"),
    }


@_answer("insider_trades", company=True)
def get_stock_insider_trades(symbol: str, limit: int = 20, page: int = 1) -> Dict[str, Any]:
    """Get the insider trades of a company with owner, role, date, transaction, price, shares and value."""
    ticker, rows = _company(symbol, "insider_trades")
    if not rows:
        raise FinvizNoData(f"Finviz lists no insider trades for {ticker}.")
    trades, total, _limit, page, pages = paginate_finviz_records(rows, limit=limit, page=page)
    return {
        "symbol": ticker,
        "count": len(trades),
        "total": total,
        "page": page,
        "pages": pages,
        "insider_trades": normalize_finviz_dates_in_rows(trades, "Date"),
    }


@_answer("ratings", company=True)
def get_stock_ratings(symbol: str) -> Dict[str, Any]:
    """Get the analyst ratings of a company with date, action, firm, rating and price target."""
    ticker, ratings = _company(symbol, "ratings")
    if not ratings:
        raise FinvizNoData(f"Finviz lists no ratings for {ticker}.")
    return {"symbol": ticker, "count": len(ratings), "ratings": ratings}


@_answer("peers", company=True)
def get_stock_peers(symbol: str) -> Dict[str, Any]:
    """Get the tickers of similar companies."""
    ticker, peers = _company(symbol, "peers")
    # Finviz puts the company itself at the head of its peers.
    peers = [peer for peer in peers if peer != ticker]
    if not peers:
        raise FinvizNoData(f"Finviz lists no peers for {ticker}.")
    return {"symbol": ticker, "peers": peers}


@_answer("screener")
def screen_stocks(
    filters: Optional[Dict[str, str]] = None,
    order: Optional[str] = None,
    limit: int = 20,
    page: int = 1,
    view: str = "overview",
) -> Dict[str, Any]:
    """Screen US stocks. All cells stay as Finviz prints them, for example "9.47%" and "5.07T".

    ``filters`` maps Finviz's filter names to their options, for example ``{"Exchange": "NASDAQ"}``. ``order`` is a sort
    key, with a leading minus for the largest first. ``view`` picks the columns.
    """
    limit, page = sanitize_pagination(limit, page)
    order_name, ascend, order_applied = _resolve_finviz_screen_order(order)
    request = (view, tuple((filters or {}).items()), order_name, ascend)
    stocks, total = _read_rows(
        lambda number: screen_page(*request, number), SCREEN_PAGE_ROWS, start=(page - 1) * limit, count=limit
    )
    out = {
        "view": view,
        "filters": filters or {},
        "order": order_applied,
        "count": len(stocks),
        "total": total,
        "limit": limit,
        "page": page,
        "pages": -(-total // limit),
        "stocks": stocks,
    }
    if not total:
        out |= {"empty_reason": "no_filter_matches", "message": "No stocks matched the filter criteria"}
    return out


@_answer("market_news")
def get_general_news(news_type: str = "news", limit: int = 20, page: int = 1) -> Dict[str, Any]:
    """Get general financial headlines (``news``) or blog posts (``blogs``)."""
    kind = "blogs" if news_type.lower() == "blogs" else "news"
    rows = news_page()[kind]
    if not rows:
        raise FinvizNoData(f"Finviz lists no {kind} at the moment.")
    items, total, _limit, page, pages = paginate_finviz_records(rows, limit=limit, page=page)
    return {
        "type": kind,
        "count": len(items),
        "total": total,
        "page": page,
        "pages": pages,
        "items": _strip_string_fields_in_rows(items, "Title", "Source", "Date", "Link"),
    }


@_answer("insider_activity")
def get_insider_activity(option: str = "latest", limit: int = 50, page: int = 1) -> Dict[str, Any]:
    """Get insider trades of the whole market. ``option`` is one of the library's tables, such as "top week buys"."""
    rows = insider_page(option)
    if not rows:
        raise FinvizNoData(f"Finviz lists no insider trades for the table '{option}'.")
    unique = list({tuple(row.items()): row for row in rows}.values())
    trades, total, _limit, page, pages = paginate_finviz_records(unique, limit=limit, page=page)
    return {
        "option": option,
        "count": len(trades),
        "total": total,
        "page": page,
        "pages": pages,
        "insider_trades": normalize_finviz_dates_in_rows(trades, "Date"),
        "duplicates_removed": len(rows) - len(unique),
    }


def _performance(market: str, rows_key: str, rows: List[Dict[str, Any]], warnings_out: List[str]) -> Dict[str, Any]:
    if _drop_duplicate_day_week_performance(rows):
        warnings_out.append(
            "Finviz returned identical 'Perf Day' and 'Perf Week' values; omitted the duplicate weekly column."
        )
    out = {"market": market, "count": len(rows), rows_key: rows}
    return {**out, "warnings": warnings_out} if warnings_out else out


@_answer("forex")
def get_forex_performance() -> Dict[str, Any]:
    """Get prices and changes of currency pairs."""
    return _performance("forex", "pairs", performance_page("forex"), [])


@_answer("crypto")
def get_crypto_performance() -> Dict[str, Any]:
    """Get prices and changes of cryptocurrencies."""
    rows = performance_page("crypto")
    without_price = []
    for row in rows:
        if row.get("Price") == 0:
            row["Price"] = None
            row["Price Status"] = "unavailable_provider_rounded_zero"
            without_price.append(str(row.get("Ticker") or row.get("Name") or "unknown"))
    warnings_out = []
    if without_price:
        warnings_out.append(
            "Finviz returned zero for crypto prices that its feed cannot represent at sub-penny precision; "
            f"omitted those prices for: {', '.join(without_price)}."
        )
    return _performance("crypto", "coins", rows, warnings_out)


@_answer("futures")
def get_futures_performance() -> Dict[str, Any]:
    """Get prices and changes of futures."""
    return _performance("futures", "futures", performance_page("futures"), [])


@_answer("earnings_period")
def get_earnings_calendar(
    period: str = "This Week",
    limit: int = 50,
    page: int = 1,
    include_elapsed: bool = False,
) -> Dict[str, Any]:
    """Get the companies that report in a period, from the screener, in order of their report.

    ``period`` is "This Week", "Next Week", "Previous Week" or "This Month". Reports that are out are left out of the
    current week and month, unless ``include_elapsed`` is set.
    """
    limit, page = sanitize_pagination(limit, page)
    now = dates.finviz_now()
    period_key = period.lower().replace(" ", "-")
    first_day, last_day = finviz_earnings_period_window(period_key, now.date())

    def load(number: int) -> Any:
        return screen_page("financial", (("Earnings Date", period),), "Earnings Date", True, number)

    def session_of(row: Dict[str, Any]) -> tuple[Optional[datetime.date], Optional[str], datetime.time]:
        cell = str(row.get("Earnings") or "")
        day = parse_finviz_earnings_date(cell, reference_date=now.date(), period_window=(first_day, last_day))
        return day, *_REPORT_SESSIONS.get(cell[-2:].lower(), (None, datetime.time.max))

    def is_to_come(position: int) -> bool:
        number, index = divmod(position, SCREEN_PAGE_ROWS)
        day, _timing, out_at = session_of(load(number + 1).rows[index])
        return day is not None and (day, out_at) > (now.date(), now.time())

    rows, matches = load(1)
    if rows and all(session_of(row)[0] is None for row in rows):
        raise FinvizNoData(
            f"Finviz lists no report from {first_day} to {last_day}: its answer for {period!r} begins with "
            f"{rows[0].get('Earnings')!r}."
        )
    skips_reported = not include_elapsed and period_key in {"this-week", "this-month"}
    start = 0
    if skips_reported and matches and not is_to_come(0):
        # Rows are in order of their report, so halving finds the first one still to come: 8 pages of 95 at most.
        start = bisect_left(range(matches), True, key=is_to_come)
    rows, _total = _read_rows(load, SCREEN_PAGE_ROWS, start=start + (page - 1) * limit, count=limit)
    earnings, rejected = [], 0
    for row in rows:
        day, timing, _out_at = session_of(row)
        if day is None:
            rejected += 1
            continue
        row |= {"earnings_date": day.isoformat(), "earnings_timing": timing}
        if skips_reported and day == now.date() and timing == "after_market" and now.time() >= _MARKET_CLOSE:
            row["report_status"] = "may already have reported"
        earnings.append(row)
    out: Dict[str, Any] = {
        "period": period,
        "period_start": first_day.isoformat(),
        "period_end": last_day.isoformat(),
        "include_elapsed": not skips_reported,
        "calendar_reference_at": now.isoformat(timespec="seconds"),
        "calendar_timezone": FINVIZ_CALENDAR_TIMEZONE,
        "reports_in_period": matches,
        "count": len(earnings),
        "total": matches - start,
        "limit": limit,
        "page": page,
        "earnings": earnings,
    }
    if rejected:
        out |= {
            "partial": True,
            "period_rows_rejected": rejected,
            "warnings": [f"Left out {rejected} rows whose report date is not between {first_day} and {last_day}."],
        }
    return out


def _calendar_event_identity(event: Dict[str, Any]) -> tuple[Any, ...]:
    calendar_id = event.get("calendarId", event.get("calendar_id"))
    if calendar_id not in (None, ""):
        return ("calendar_id", str(calendar_id).strip())

    fields = (
        "date",
        "event",
        "ticker",
        "symbol",
        "category",
        "reference",
        "country",
        "currency",
    )
    composite = tuple(str(event.get(field) or "").strip().casefold() for field in fields)
    if any(composite):
        return ("composite", *composite)
    return ("raw", json.dumps(event, sort_keys=True, default=str))


def _calendar_value_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _calendar_value_is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _merge_calendar_event_variants(
    retained: Dict[str, Any],
    variant: Dict[str, Any],
) -> tuple[Dict[str, Any], bool]:
    merged = dict(retained)
    conflicts = dict(merged.get("providerConflicts") or {})
    for field, value in variant.items():
        if field == "providerConflicts":
            continue
        if field in conflicts:
            values = list(conflicts[field])
            known = {_calendar_value_key(item) for item in values}
            if not _calendar_value_is_empty(value) and _calendar_value_key(value) not in known:
                values.append(value)
            conflicts[field] = sorted(values, key=_calendar_value_key)
            merged[field] = None
            continue
        if field not in merged or _calendar_value_is_empty(merged.get(field)):
            merged[field] = value
            continue
        if _calendar_value_is_empty(value):
            continue
        if _calendar_value_key(merged[field]) == _calendar_value_key(value):
            continue
        conflicts[field] = sorted(
            [merged[field], value],
            key=_calendar_value_key,
        )
        merged[field] = None
    if conflicts:
        merged["providerConflicts"] = conflicts
    return merged, bool(conflicts)


def _deduplicate_calendar_events(
    events: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], int, int]:
    by_identity: Dict[tuple[Any, ...], Dict[str, Any]] = {}
    duplicate_variants = 0
    for event in events:
        identity = _calendar_event_identity(event)
        retained = by_identity.get(identity)
        if retained is None:
            by_identity[identity] = dict(event)
            continue
        duplicate_variants += 1
        by_identity[identity], _has_conflict = _merge_calendar_event_variants(
            retained,
            event,
        )
    deduplicated = list(by_identity.values())
    conflict_events = sum(
        1 for event in deduplicated if event.get("providerConflicts")
    )
    return deduplicated, duplicate_variants, conflict_events


@_answer("calendar_economic")
def get_economic_calendar(
    limit: Optional[int] = 100,
    page: int = 1,
    impact: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Get macro releases. Use limit=None for local filtering before paging."""

    impact_levels: Optional[list[str]] = None
    if impact is not None:
        allowed = {"low", "medium", "high"}
        parts = [
            part.strip().lower()
            for part in str(impact).split(",")
            if part.strip()
        ]
        if not parts or not allowed.issuperset(parts):
            raise ValueError(f"impact {impact!r} is not known. Use low, medium, high, or a list such as high,medium.")
        impact_levels = list(dict.fromkeys(parts))
    # Finviz migrated the calendar UI to client-side rendering; the legacy
    # finvizfinance HTML table parser often returns no rows. Prefer the JSON API.
    default_days = 7
    date_from, date_to = resolve_date_range(
        date_from=date_from,
        date_to=date_to,
        default_days=default_days,
    )

    range_start = datetime.date.fromisoformat(date_from)
    range_end = datetime.date.fromisoformat(date_to)
    events = []
    cursor = range_start
    while cursor <= range_end:
        window_end = min(range_end, cursor + datetime.timedelta(days=6))
        api_date_from = align_to_next_monday_if_weekend(cursor.isoformat())
        if datetime.date.fromisoformat(api_date_from) > window_end:
            cursor = window_end + datetime.timedelta(days=1)
            continue
        events += economic_page(api_date_from, window_end.isoformat())
        cursor = window_end + datetime.timedelta(days=1)
    events = _filter_calendar_events_by_date(events, date_from=date_from, date_to=date_to)
    events, duplicate_variants, conflict_events = _deduplicate_calendar_events(
        events
    )

    if impact_levels is not None:
        events = [
            e
            for e in events
            if finviz_calendar_impact(e.get("importance")) in impact_levels
        ]

    events.sort(
        key=lambda event: (
            _calendar_market_sort_key(event["date"])
            if event.get("date") else datetime.datetime.max.replace(tzinfo=datetime.timezone.utc),
            str(event.get("calendarId", event.get("calendar_id", ""))),
            str(event.get("event", "")),
        )
    )

    total = len(events)
    if limit is None:
        safe_limit, safe_page = max(1, total), 1
    else:
        safe_limit, safe_page = sanitize_pagination(limit, page)
    start_idx = (safe_page - 1) * safe_limit
    end_idx = start_idx + safe_limit
    items_list = events[start_idx:end_idx]

    message = None
    impact_norm = ",".join(impact_levels) if impact_levels else None
    if impact_norm and total == 0:
        message = "No economic releases matched impact='{impact}'".format(impact=impact_norm)

    result: Dict[str, Any] = {
        "source": "finviz_api",
        "impact": impact_norm,
        "dateFrom": date_from,
        "dateTo": date_to,
        "calendarTimezone": FINVIZ_CALENDAR_TIMEZONE,
        "count": len(items_list),
        "total": total,
        "page": safe_page,
        "pages": (total + safe_limit - 1) // safe_limit if total else 0,
        "items": items_list,
        "message": message,
        "duplicateVariantsMerged": duplicate_variants,
        "providerConflictEvents": conflict_events,
        "eventIdentity": (
            "calendarId when present; otherwise date, event, ticker/symbol, "
            "category, reference, country, and currency"
        ),
    }
    if duplicate_variants:
        result["warnings"] = [
            f"Merged {duplicate_variants} duplicate provider event variant(s) "
            "before impact filtering and pagination. Conflicting non-empty fields "
            "are null with alternatives in providerConflicts."
        ]
    return result


def _calendar_rows(
    kind: Literal["earnings", "dividends"], date_from: str, date_to: str, *, limit: int, page: int
) -> tuple[List[Dict[str, Any]], int]:
    def load(number: int) -> tuple[List[Dict[str, Any]], int]:
        answer = calendar_page(kind, date_from, date_to, number)
        return answer["items"], int(answer.get("totalItemsCount") or len(answer["items"]))

    return _read_rows(load, CALENDAR_PAGE_ROWS, start=(page - 1) * limit, count=limit)


@_answer("calendar_earnings")
def get_earnings_calendar_api(
    limit: int = 50,
    page: int = 1,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Get the earnings calendar with estimates, results and surprises."""
    safe_limit, safe_page = sanitize_pagination(limit, page)
    default_days = 7 if (date_from is not None and date_to is None) else 30
    date_from, date_to = resolve_date_range(date_from=date_from, date_to=date_to, default_days=default_days)
    items, total = _calendar_rows("earnings", date_from, date_to, limit=safe_limit, page=safe_page)
    return {
        "source": "finviz_api",
        "calendar": "earnings",
        "dateFrom": date_from,
        "dateTo": date_to,
        "calendarTimezone": FINVIZ_CALENDAR_TIMEZONE,
        "count": len(items),
        "total": total,
        "page": safe_page,
        "pages": -(-total // safe_limit),
        "items": items,
    }


@_answer("calendar_dividends")
def get_dividends_calendar_api(
    limit: int = 50,
    page: int = 1,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Get the dividends calendar with ex-dates and amounts."""
    safe_limit, safe_page = sanitize_pagination(limit, page)
    default_days = 7 if (date_from is not None and date_to is None) else 30
    date_from, date_to = resolve_date_range(date_from=date_from, date_to=date_to, default_days=default_days)
    requested_date_from = date_from
    items, total = _calendar_rows("dividends", date_from, date_to, limit=safe_limit, page=safe_page)
    range_metadata: Dict[str, Any] = {}
    today = _finviz_market_date().isoformat()
    if not items and date_from < today <= date_to:
        items, total = _calendar_rows("dividends", today, date_to, limit=safe_limit, page=safe_page)
        date_from = today
        range_metadata = {
            "requested_start": requested_date_from,
            "requested_end": date_to,
            "supported_start": today,
            "range_complete": False,
            "partial": True,
            "range_recovery": "current_forward_retry",
            "warnings": [
                "Finviz returned no dividend rows for a range beginning before "
                "the current New York date. Results were retried from the current "
                "date; the earlier portion is not represented."
            ],
        }
    return {
        "source": "finviz_api",
        "calendar": "dividends",
        "dateFrom": date_from,
        "dateTo": date_to,
        "calendarTimezone": FINVIZ_CALENDAR_TIMEZONE,
        "count": len(items),
        "total": total,
        "page": safe_page,
        "pages": -(-total // safe_limit),
        "items": items,
        **range_metadata,
    }


def _calendar_market_sort_key(raw: Any) -> datetime.datetime:
    """Use the provider's calendar day for date tokens and UTC for ordering."""
    ny = ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)
    day = parse_finviz_date_only_token(raw)
    if day is not None:
        local = datetime.datetime.combine(day, datetime.time.min, tzinfo=ny)
    elif isinstance(raw, datetime.datetime):
        local = raw
    elif isinstance(raw, str):
        local = datetime.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    else:
        raise ValueError("Missing provider date")
    if local.tzinfo is None:
        local = local.replace(tzinfo=ny)
    return local.astimezone(datetime.timezone.utc)


def _filter_calendar_events_by_date(
    events: List[Dict[str, Any]],
    *,
    date_from: str,
    date_to: str,
) -> List[Dict[str, Any]]:
    """Filter events to the inclusive [date_from, date_to] date range."""
    df = datetime.date.fromisoformat(date_from)
    dt = datetime.date.fromisoformat(date_to)
    ny = ZoneInfo(FINVIZ_CALENDAR_TIMEZONE)

    filtered: List[Dict[str, Any]] = []
    for event in events:
        raw = event.get("date")
        if not raw:
            continue
        try:
            d = _calendar_market_sort_key(raw).astimezone(ny).date()
        except (ValueError, OverflowError):
            continue

        if df <= d <= dt:
            filtered.append(event)

    return filtered
