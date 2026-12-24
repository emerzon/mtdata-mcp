"""Finviz data as plain dictionaries: company pages, screens, performance tables, news and calendars."""
import ast
import datetime
import difflib
import json
import logging
import re
from functools import wraps
from typing import Any, Callable, Dict, List, Literal, Optional
from zoneinfo import ZoneInfo

from ...shared.symbols import normalize_equity_provider_symbol
from ..news_text import normalize_news_text
from . import dates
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
from .pages import (
    CALENDAR_PAGE_ROWS,
    SCREEN_PAGE_ROWS,
    _records,
    calendar_page,
    company_page,
    economic_page,
    insider_page,
    news_page,
    performance_page,
    screen_page,
)
from .pagination import _sanitize_row, paginate_finviz_records, sanitize_pagination
from .symbols import looks_like_non_equity_symbol
from .utils import (
    crypto_day_week_identical,
    crypto_price_display,
    finviz_calendar_impact,
)

logger = logging.getLogger(__name__)


def _earnings_event_has_elapsed(
    value: Any,
    *,
    event_date: datetime.date,
    reference_date: datetime.date,
    reference_time: datetime.time,
) -> bool:
    """Return whether a dated Finviz `/b` or `/a` earnings slot has passed."""
    if event_date < reference_date:
        return True
    if event_date > reference_date:
        return False
    token = str(value or "").strip().lower()
    if token.endswith("/b"):
        return reference_time >= datetime.time(9, 30)
    if token.endswith("/a"):
        return reference_time >= datetime.time(16, 0)
    return False


def _sanitize_error_message(exc: Exception, *, symbol: str | None = None) -> str:
    """Sanitize exception messages to hide internal implementation details.
    
    Strips HTTP URLs, internal parameter structures, and replaces with
    user-friendly error messages.
    
    Parameters
    ----------
    exc : Exception
        The exception to sanitize
    symbol : str, optional
        The symbol that was being requested (used for more specific error messages)
    """
    error_str = str(exc)
    error_lower = error_str.lower()

    if isinstance(exc, ValueError) and error_lower.startswith("invalid order"):
        match = re.match(r"Invalid order\s+([^.]*)", error_str, flags=re.IGNORECASE)
        received = match.group(1).strip() if match else "value"
        return f"Invalid Finviz parameter: Invalid order {received}."
    if isinstance(exc, ValueError) and error_lower.startswith("invalid"):
        return f"Invalid Finviz parameter: {error_str}"
    
    # Check for HTTP error patterns and replace with user-friendly message
    if "404" in error_str and "Client Error" in error_str:
        if symbol and looks_like_non_equity_symbol(symbol.upper()):
            return (
                f"{str(symbol).upper()} is not a Finviz-supported symbol. "
                "finviz_news only covers US equities."
            )
        return "Symbol not found. Please check the ticker symbol and try again."
    if "403" in error_str or "Forbidden" in error_str:
        return "Access denied by Finviz. Retry later; the upstream endpoint may be blocking automated access."
    if "429" in error_str or "too many requests" in error_lower or "rate limit" in error_lower:
        return "Finviz rate limit encountered. Retry after 60 seconds."
    if "401" in error_str or "unauthorized" in error_lower or "authentication" in error_lower:
        return "Finviz rejected the request as unauthorized. The upstream endpoint may now require authentication."
    if "500" in error_str or "Server Error" in error_str:
        return "Finviz service error. Retry later; the upstream service returned a server error."
    if "timeout" in error_lower:
        return "Finviz request timed out. Retry later or reduce the requested page size."
    if "connection" in error_lower:
        return "Connection error while contacting Finviz. Check internet connectivity and retry."
    if any(token in error_lower for token in ("parse", "parser", "schema", "column", "html", "json")):
        return "Finviz response could not be parsed. The upstream page or API may have changed."
    if "no " in error_lower and "available" in error_lower:
        return f"{error_str}. Adjust filters or retry later if Finviz data should be available."
    
    # For other errors, return a generic message instead of full exception
    return "Unable to fetch data from Finviz. Please try again later."


def _finviz_error_kind(message: str) -> tuple[str, bool]:
    """Map a sanitized Finviz error message to a (error_code, retryable) pair."""
    low = message.lower()
    if "symbol not found" in low or "ticker symbol" in low and "not found" in low:
        return "finviz_symbol_not_found", False
    if "access denied" in low or "blocking automated access" in low:
        return "finviz_provider_blocked", True
    if "rate limit" in low:
        return "finviz_rate_limited", True
    if "unauthorized" in low:
        return "finviz_unauthorized", False
    if "service error" in low or "server error" in low:
        return "finviz_upstream_error", True
    if "timed out" in low:
        return "finviz_timeout", True
    if "connection error" in low:
        return "finviz_connection_error", True
    if "could not be parsed" in low:
        return "finviz_parse_error", False
    if "invalid finviz parameter" in low:
        return "finviz_invalid_parameter", False
    if "adjust filters" in low or "available" in low:
        return "finviz_no_data", False
    return "finviz_unavailable", True


def _finviz_error_payload(
    exc: Exception,
    *,
    symbol: Optional[str] = None,
    **context: Any,
) -> Dict[str, Any]:
    """Build the common machine-readable envelope for Finviz failures."""
    message = _sanitize_error_message(exc, symbol=symbol)
    error_code, retryable = _finviz_error_kind(message)
    payload: Dict[str, Any] = {
        "success": False,
        "error": message,
        "error_code": error_code,
        "retryable": retryable,
        "provider": "finviz",
        "remediation": (
            "Retry after the provider backoff interval."
            if error_code == "finviz_rate_limited"
            else "Retry after the upstream condition clears."
            if retryable
            else "Check the request parameters and provider compatibility."
        ),
    }
    if error_code == "finviz_rate_limited":
        payload["retry_after_seconds"] = 60
    if error_code == "finviz_invalid_parameter" and "invalid order" in str(exc).lower():
        raw_error = str(exc)
        order_match = re.search(r"Invalid order\s+['\"]?([^'\".]+)", raw_error, re.I)
        choices_match = re.search(r"Possible order:\s*(\[[\s\S]*\])", raw_error, re.I)
        received = order_match.group(1).strip() if order_match else None
        choices: List[str] = []
        if choices_match:
            try:
                parsed = ast.literal_eval(choices_match.group(1))
                if isinstance(parsed, list):
                    choices = [str(item) for item in parsed]
            except (SyntaxError, ValueError):
                choices = []
        payload["parameter"] = "order"
        payload["received"] = received
        payload["valid_values_count"] = len(choices)
        payload["suggestions"] = difflib.get_close_matches(
            str(received or ""), choices, n=3, cutoff=0.2
        )
        payload["remediation"] = (
            "Use one of the suggested order labels or a documented alias such as "
            "-marketcap, price, volume, or change."
        )
    if symbol:
        payload["symbol"] = normalize_equity_provider_symbol(symbol)
    payload.update({key: value for key, value in context.items() if value is not None})
    return payload


class _NothingFound(Exception):
    """Finviz answered, but the page holds nothing of the kind that was asked for."""


def _answer(endpoint: str, *, company: bool = False) -> Callable[..., Any]:
    """Let a service function return just its data. A failure becomes an answer that says what went wrong."""

    def decorate(fetch: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
        @wraps(fetch)
        def answer(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            try:
                return {"success": True, **fetch(*args, **kwargs)}
            except _NothingFound as exc:
                return {"error": str(exc)}
            except Exception as exc:
                logger.warning("Finviz %s failed: %s", endpoint, exc)
                symbol = kwargs.get("symbol", args[0] if args else None) if company else None
                return _finviz_error_payload(exc, symbol=symbol, endpoint=endpoint)

        return answer

    return decorate


def _rows_of_page(
    load: Callable[[int], tuple[List[Dict[str, Any]], int]], page_rows: int, *, limit: int, page: int
) -> tuple[List[Dict[str, Any]], int]:
    """Read one page of ``limit`` rows from Finviz pages of ``page_rows`` rows; only pages that hold them are loaded."""
    start = (page - 1) * limit
    number, skip = start // page_rows + 1, start % page_rows
    rows, total = load(number)
    while len(rows) < skip + limit and number * page_rows < total:
        number += 1
        more, _total = load(number)
        if not more:
            break
        rows = rows + more
    return rows[skip : skip + limit], total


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


def _company(symbol: str) -> tuple[str, Any]:
    ticker = normalize_equity_provider_symbol(symbol)
    return ticker, company_page(ticker)


@_answer("fundamentals", company=True)
def get_stock_fundamentals(symbol: str) -> Dict[str, Any]:
    """Get the metrics of a company as Finviz prints them, for example P/E, EPS, market cap and sector."""
    ticker, page = _company(symbol)
    return {"symbol": ticker, "fundamentals": _sanitize_row(page.ticker_fundament())}


@_answer("description", company=True)
def get_stock_description(symbol: str) -> Dict[str, Any]:
    """Get the description of a company."""
    ticker, page = _company(symbol)
    return {"symbol": ticker, "description": page.ticker_description()}


@_answer("news", company=True)
def get_stock_news(symbol: str, limit: int = 20, page: int = 1) -> Dict[str, Any]:
    """Get the headlines of a company's page with title, link, date and source."""
    ticker, company = _company(symbol)
    rows = _records(company.ticker_news())
    if not rows:
        raise _NothingFound(f"No news found for {symbol}")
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
    ticker, company = _company(symbol)
    rows = _records(company.ticker_inside_trader())
    if not rows:
        raise _NothingFound(f"No insider trades found for {symbol}")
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
    ticker, page = _company(symbol)
    ratings = _records(page.ticker_outer_ratings())
    if not ratings:
        raise _NothingFound(f"No ratings found for {symbol}")
    return {"symbol": ticker, "count": len(ratings), "ratings": ratings}


@_answer("peers", company=True)
def get_stock_peers(symbol: str) -> Dict[str, Any]:
    """Get the tickers of similar companies."""
    ticker, page = _company(symbol)
    # Finviz puts the company itself at the head of its peers.
    peers = [peer for peer in page.ticker_peer() if peer != ticker]
    if not peers:
        raise _NothingFound(f"No peers found for {symbol}")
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
    stocks, total = _rows_of_page(lambda number: screen_page(*request, number), SCREEN_PAGE_ROWS, limit=limit, page=page)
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
        raise _NothingFound(f"No {news_type} found")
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
        raise _NothingFound(f"No insider activity found for option '{option}'")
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
    rounded_zero_symbols: List[str] = []
    for row in rows:
        price_display = crypto_price_display(row.get("Price"))
        if price_display is not None and float(price_display) == 0.0:
            row["Price"] = None
            row["Price Status"] = "unavailable_provider_rounded_zero"
            rounded_zero_symbols.append(str(row.get("Ticker") or row.get("Name") or "unknown"))
        elif price_display is not None:
            row["Price"] = price_display
    warnings_out = []
    if rounded_zero_symbols:
        warnings_out.append(
            "Finviz returned zero for crypto prices that its feed cannot represent at sub-penny precision; "
            f"omitted those prices for: {', '.join(rounded_zero_symbols)}."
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

    ``period`` is "This Week", "Next Week", "Previous Week" or "This Month". Reports that are over are left out of the
    current week and month, unless ``include_elapsed`` is set.
    """
    limit, page = sanitize_pagination(limit, page)
    now = dates.finviz_now()
    reference_date, reference_time = now.date(), now.time()
    period_key = period.lower().replace(" ", "-")
    period_window = finviz_earnings_period_window(period_key, reference_date)
    skip_elapsed = not include_elapsed and period_key in {"this-week", "this-month"}
    kept: List[Dict[str, Any]] = []
    rejected = 0
    number, complete = 0, False
    while len(kept) <= page * limit and not complete:
        number += 1
        rows, total = screen_page("financial", (("Earnings Date", period),), "Earnings Date", True, number)
        complete = number * SCREEN_PAGE_ROWS >= total
        for row in rows:
            event_date = parse_finviz_earnings_date(
                row.get("Earnings"), reference_date=reference_date, period_window=period_window
            )
            if event_date is None:
                rejected += 1
            elif not skip_elapsed or not _earnings_event_has_elapsed(
                row["Earnings"],
                event_date=event_date,
                reference_date=reference_date,
                reference_time=reference_time,
            ):
                kept.append(row)
    items = kept[(page - 1) * limit : page * limit]
    out: Dict[str, Any] = {
        "period": period,
        "include_elapsed": bool(include_elapsed),
        "period_start": period_window[0].isoformat(),
        "period_end": period_window[1].isoformat(),
        "period_rows_rejected": rejected,
        "elapsed_filter_applied": skip_elapsed,
        "calendar_reference_date": reference_date.isoformat(),
        "calendar_reference_at": now.isoformat(timespec="seconds"),
        "calendar_timezone": FINVIZ_CALENDAR_TIMEZONE,
        "count": len(items),
        "limit": limit,
        "page": page,
        "total": len(kept) if complete else None,
        "total_lower_bound": len(kept),
        "has_more": len(kept) > page * limit,
        "earnings": items,
    }
    if rejected:
        out["partial"] = True
        out["warnings"] = [
            f"Rejected {rejected} provider row(s) whose earnings date could not be reconciled with "
            f"{period_window[0].isoformat()} through {period_window[1].isoformat()}."
        ]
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
        invalid = [part for part in parts if part not in allowed]
        if not parts or invalid:
            return {
                "error": "Invalid impact '{impact}'. Expected one or more of: low, medium, high".format(
                    impact=impact
                )
            }
        impact_levels = list(dict.fromkeys(parts))
    try:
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
            "success": True,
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
    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:
        logger.exception("Error fetching economic calendar")
        return _finviz_error_payload(e, endpoint="calendar_economic")


def _calendar_rows(
    kind: Literal["earnings", "dividends"], date_from: str, date_to: str, *, limit: int, page: int
) -> tuple[List[Dict[str, Any]], int]:
    def load(number: int) -> tuple[List[Dict[str, Any]], int]:
        answer = calendar_page(kind, date_from, date_to, number)
        return answer["items"], int(answer.get("totalItemsCount") or len(answer["items"]))

    return _rows_of_page(load, CALENDAR_PAGE_ROWS, limit=limit, page=page)


def get_earnings_calendar_api(
    limit: int = 50,
    page: int = 1,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Get the earnings calendar with estimates, results and surprises."""
    try:
        safe_limit, safe_page = sanitize_pagination(limit, page)
        default_days = 7 if (date_from is not None and date_to is None) else 30
        date_from, date_to = resolve_date_range(date_from=date_from, date_to=date_to, default_days=default_days)
        items, total = _calendar_rows("earnings", date_from, date_to, limit=safe_limit, page=safe_page)
        return {
            "success": True,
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
    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:
        logger.exception("Error fetching earnings calendar (API)")
        return _finviz_error_payload(e, endpoint="calendar_earnings")


def get_dividends_calendar_api(
    limit: int = 50,
    page: int = 1,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Get the dividends calendar with ex-dates and amounts."""
    try:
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
            "success": True,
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
    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:
        logger.exception("Error fetching dividends calendar (API)")
        return _finviz_error_payload(e, endpoint="calendar_dividends")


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
