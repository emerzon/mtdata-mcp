"""Shared Finviz adapter helpers: identity, pagination, logging, delayed metadata."""

import logging
import re
from datetime import datetime
from decimal import Decimal
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
)
from zoneinfo import ZoneInfo

from mtdata.services.finviz import dates as finviz_dates
from mtdata.services.finviz.symbols import looks_like_non_equity_symbol
from mtdata.services.finviz.utils import finviz_percent_value, to_float_or_none
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import (
    build_pagination_meta,
    normalize_output_verbosity_detail,
)
from mtdata.shared.symbols import (
    finviz_forex_symbol_to_mt5,
    non_us_venue_suffix,
    normalize_equity_provider_symbol,
)
from mtdata.utils.freshness import closed_session_context

logger = logging.getLogger("mtdata.core.finviz")


def _finviz_error_payload(
    message: Any,
    *,
    code: str,
    operation: str,
    details: Optional[Dict[str, Any]] = None,
    valid_values: Optional[Dict[str, Any]] = None,
    remediation: Optional[str] = None,
) -> Dict[str, Any]:
    return build_error_payload(
        message,
        code=code,
        operation=operation,
        details=details,
        valid_values=valid_values,
        remediation=remediation,
    )


def _validate_positive_finviz_limit(
    limit: Any,
    *,
    operation: str,
) -> Optional[Dict[str, Any]]:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = 0
    if value >= 1:
        return None
    return _finviz_error_payload(
        "limit must be greater than or equal to 1.",
        code=f"{operation}_invalid_limit",
        operation=operation,
        details={"limit": limit, "minimum": 1},
    )


def _require_equity_symbol(symbol: str, *, tool_name: str) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Return the US ticker for a symbol of the broker, or the error to answer with."""
    ticker = normalize_equity_provider_symbol(symbol)
    if not ticker:
        return None, _finviz_error_payload(
            "A US ticker is needed, for example AAPL.", code="finviz_symbol_required", operation=tool_name
        )
    venue = non_us_venue_suffix(symbol)
    if venue is not None:
        return None, _finviz_error_payload(
            f"{str(symbol).strip().upper()} is listed outside the US (.{venue}), and Finviz covers US listings only.",
            code="finviz_unsupported_symbol",
            operation=tool_name,
            details={"symbol": str(symbol), "suffix": venue},
            remediation=(
                "If the company also has a US listing, pass that ticker, for example VOD for Vodafone. The letters "
                "before the suffix alone can belong to another company."
            ),
        )
    if looks_like_non_equity_symbol(ticker):
        return None, _finviz_error_payload(
            f"{ticker} is not a US share, and Finviz has company pages for US shares only.",
            code="finviz_unsupported_symbol",
            operation=tool_name,
            details={"symbol": ticker},
        )
    return ticker, None


def _attach_finviz_symbol_identity(
    payload: Dict[str, Any],
    *,
    requested_symbol: Any,
    finviz_ticker: str,
) -> Dict[str, Any]:
    """Name the symbol as it was asked for and the ticker that stands for it, if the two differ."""
    if str(requested_symbol).strip().upper() == finviz_ticker:
        return payload
    return {**payload, "requested_symbol": str(requested_symbol), "finviz_ticker": finviz_ticker}


def _us_market_state(now: datetime) -> Dict[str, Any]:
    """Say whether US shares trade, as market_status does, and outside regular hours when they last closed."""
    from mtdata.core.market_status import _check_market_status

    state = {"market_state": _check_market_status("NYSE", now.astimezone(_FINVIZ_CALENDAR_LOCAL_TZ))["status"]}
    # Any share with the suffix of the exchange gets its calendar.
    closure = closed_session_context("SPY.NYSE", now_epoch=now.timestamp())
    return state | {"latest_completed_session": closure["assumed_closure_start"]} if closure else state


def _add_finviz_price_age(out: Dict[str, Any], *, us_shares: bool = False) -> None:
    """Say how old the prices of an answer can be. Finviz names a delay, but not the time of a price."""
    out["nominal_provider_delay_minutes"] = {"minimum": 15, "maximum": 20}
    if us_shares:
        out |= _us_market_state(finviz_dates.finviz_now())
        if out["market_state"] != "open":
            _append_finviz_warning(
                out, "Outside regular US trading hours, prices can be those of latest_completed_session."
            )
    if out.get("detail") == "full":
        out["observation_time_status"] = "provider_timestamp_unavailable"
        out["observation_time_note"] = (
            "data_fetched_at is the time of the download. Finviz does not say when a price was observed; the delay is "
            "the one that it publishes for trading hours."
        )
        if us_shares:
            out["session_timezone"] = _FINVIZ_CALENDAR_LOCAL_TIMEZONE


def _run_logged_tool(operation: str, fields: Dict[str, Any], fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    return run_logged_operation(logger, operation=operation, func=fn, **fields)


def _run_company_tool(
    operation: str,
    symbol: str,
    fetch: Callable[[str], Dict[str, Any]],
    show: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """Read one part of a company's page and let ``show`` turn it into the answer."""

    def _run() -> Dict[str, Any]:
        ticker, error = _require_equity_symbol(symbol, tool_name=operation)
        if error is not None:
            return error
        result = fetch(ticker)
        if result.get("success"):
            result = show(result)
        return _attach_finviz_symbol_identity(result, requested_symbol=symbol, finviz_ticker=ticker)

    return _run_logged_tool(operation, {"symbol": symbol}, _run)


_FINVIZ_MARKET_KEY_ALIASES = {"perf_half": "perf_half_year"}


def _snake_finviz_market_key(value: Any) -> str:
    key = str(value).strip().lower()
    for old, new in (("%", "pct"), ("/", "_"), ("&", "and"), ("-", "_")):
        key = key.replace(old, new)
    normalized = "_".join(part for part in key.replace(".", "").split() if part)
    return _FINVIZ_MARKET_KEY_ALIASES.get(normalized, normalized)


_FOREX_CURRENCY_NAMES = {
    "AUD": "Australian Dollar",
    "CAD": "Canadian Dollar",
    "CHF": "Swiss Franc",
    "EUR": "Euro",
    "GBP": "British Pound",
    "JPY": "Japanese Yen",
    "NZD": "New Zealand Dollar",
    "USD": "US Dollar",
}
_FINVIZ_MARKET_COMPACT_FIELDS = (
    "symbol",
    "display_symbol",
    "name",
    "price",
    "price_status",
    "price_currency",
    "group",
    "perf_5min_pct",
    "perf_hour_pct",
    "perf_day_pct",
    "perf_week_pct",
    "perf_month_pct",
    "perf_quarter_pct",
    "perf_half_year_pct",
    "perf_year_pct",
    "perf_ytd_pct",
)
_FINVIZ_MARKET_PERFORMANCE_PERIOD_FIELDS = (
    ("5_minutes", "perf_5min_pct"),
    ("hour", "perf_hour_pct"),
    ("day", "perf_day_pct"),
    ("week", "perf_week_pct"),
    ("month", "perf_month_pct"),
    ("quarter", "perf_quarter_pct"),
    ("half_year", "perf_half_year_pct"),
    ("year", "perf_year_pct"),
    ("year_to_date", "perf_ytd_pct"),
)
_FINVIZ_SCREEN_COMPACT_FIELDS_BY_VIEW = {
    "overview": (
        "symbol",
        "price",
        "change_pct",
        "volume",
        "market_cap",
        "market_cap_formatted",
        "pe_ratio",
    ),
    "valuation": (
        "symbol",
        "price",
        "market_cap",
        "market_cap_formatted",
        "pe_ratio",
        "forward_pe",
        "peg",
        "price_to_sales",
        "price_to_book",
    ),
    "financial": (
        "symbol",
        "profit_margin",
        "operating_margin",
        "gross_margin",
        "return_on_assets",
        "return_on_equity",
        "return_on_invested_capital",
        "current_ratio",
        "debt_to_equity",
    ),
    "ownership": (
        "symbol",
        "insider_own",
        "insider_trans",
        "inst_own",
        "inst_trans",
        "short_float",
        "short_ratio",
    ),
    "performance": (
        "symbol",
        "performance_week",
        "performance_month",
        "performance_quarter",
        "performance_half_year",
        "performance_year",
        "performance_ytd",
    ),
    "technical": (
        "symbol",
        "price",
        "change_pct",
        "volume",
        "rsi_14",
        "high_52w_distance_pct",
        "low_52w_distance_pct",
        "sma20_distance_pct",
        "sma50_distance_pct",
        "sma200_distance_pct",
        "atr_14",
        "beta",
    ),
}
_FINVIZ_DETAIL_ERROR = (
    "detail must be one of: compact, standard, summary, full. "
    "Finviz standard/summary output uses the compact shape."
)
_FINVIZ_PERFORMANCE_RANK_BY = {
    "5min": "perf_5min_pct",
    "hour": "perf_hour_pct",
    "day": "perf_day_pct",
    "week": "perf_week_pct",
    "month": "perf_month_pct",
    "quarter": "perf_quarter_pct",
    "half": "perf_half_year_pct",
    "year": "perf_year_pct",
    "ytd": "perf_ytd_pct",
}
_FINVIZ_CRYPTO_USD_QUOTES = ("USDT", "USDC", "USD")
_FINVIZ_CRYPTO_OTHER_QUOTES = (
    "EUR",
    "GBP",
    "JPY",
    "AUD",
    "CAD",
    "CHF",
    "NZD",
    "KRW",
    "CNY",
    "HKD",
    "SGD",
    "INR",
    "BRL",
    "MXN",
    "TRY",
    "ZAR",
    "SEK",
    "NOK",
    "DKK",
    "PLN",
    "RUB",
    "BIDR",
    "BUSD",
    "TUSD",
    "DAI",
)
_FINVIZ_FOREX_DELAYED_PRICE_WARNING = (
    "Finviz forex prices are delayed web quotes, not executable MT5 bid/ask; "
    "use market_ticker before order placement."
)
_FINVIZ_FUTURES_DELAYED_WARNING = (
    "Finviz futures rows are delayed generic provider series with unknown "
    "contract and roll identity. Use symbols_list to choose a broker contract, "
    "then market_ticker before order placement."
)
_FINVIZ_USD_PRICE_CURRENCY = "USD"
_FINVIZ_CALENDAR_LOCAL_TIMEZONE = "America/New_York"
_FINVIZ_CALENDAR_LOCAL_TZ = ZoneInfo(_FINVIZ_CALENDAR_LOCAL_TIMEZONE)


def _derive_forex_pair_name(symbol: Any) -> Optional[str]:
    text = str(symbol or "").strip().upper()
    if "/" in text:
        left, right = text.split("/", 1)
    elif len(text) == 6:
        left, right = text[:3], text[3:]
    else:
        return None
    left_name = _FOREX_CURRENCY_NAMES.get(left)
    right_name = _FOREX_CURRENCY_NAMES.get(right)
    if left_name and right_name:
        return f"{left_name} / {right_name}"
    return None


def _forex_pair_currencies(symbol: Any) -> Optional[tuple[str, str]]:
    text = str(symbol or "").strip().upper()
    if "/" in text:
        left, right = text.split("/", 1)
    elif len(text) == 6:
        left, right = text[:3], text[3:]
    else:
        return None
    if left in _FOREX_CURRENCY_NAMES and right in _FOREX_CURRENCY_NAMES:
        return left, right
    return None


def _normalize_finviz_forex_symbol(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    source_symbol = str(row.get("symbol") or "").strip().upper()
    mt5_symbol = finviz_forex_symbol_to_mt5(source_symbol)
    if mt5_symbol is not None:
        out["symbol"] = mt5_symbol
        if source_symbol and source_symbol != mt5_symbol:
            out["display_symbol"] = source_symbol
    currencies = (
        _forex_pair_currencies(source_symbol or out.get("symbol"))
        if out.get("price") not in (None, "")
        else None
    )
    if currencies is not None:
        base_currency, quote_currency = currencies
        out["base_currency"] = base_currency
        out["price_currency"] = quote_currency
    return out


def _append_finviz_warning(payload: Dict[str, Any], warning: str) -> None:
    warnings = payload.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    if warning not in warnings:
        warnings.append(warning)
    payload["warnings"] = warnings


def _compact_finviz_market_row(row: Dict[str, Any], *, rows_key: str) -> Dict[str, Any]:
    if rows_key == "pairs" and not row.get("name"):
        row = {**row, "name": _derive_forex_pair_name(row.get("symbol"))}
    return {field: row[field] for field in _FINVIZ_MARKET_COMPACT_FIELDS if row.get(field) not in (None, "")}


def _is_known_forex_pair_row(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    return _derive_forex_pair_name(row.get("symbol")) is not None


def _compact_finviz_market_symbol(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(value or "").upper())


def _split_finviz_crypto_symbol(value: Any) -> tuple[str, Optional[str]]:
    text = str(value or "").strip().upper().replace(" ", "")
    if not text:
        return "", None
    for separator in ("/", "-", "_"):
        if separator in text:
            left, right = text.split(separator, 1)
            base = _compact_finviz_market_symbol(left)
            quote = _compact_finviz_market_symbol(right) or None
            return base, quote
    compact = _compact_finviz_market_symbol(text)
    for quote in _FINVIZ_CRYPTO_USD_QUOTES + _FINVIZ_CRYPTO_OTHER_QUOTES:
        if compact.endswith(quote) and len(compact) > len(quote):
            return compact[: -len(quote)], quote
    return compact, None


def _finviz_crypto_unsupported_quote_error(
    requested: Any,
    *,
    base: str,
    quote: str,
    operation: str = "finviz_crypto",
) -> Dict[str, Any]:
    return _finviz_error_payload(
        (
            f"Finviz crypto performance is USD-quoted; {requested} is not a "
            "supported pair."
        ),
        code="finviz_crypto_unsupported_quote",
        operation=operation,
        details={"symbol": requested, "base": base, "quote": quote},
        valid_values={"symbol": [base, f"{base}USD"] if base else ["BTC", "BTCUSD"]},
        remediation=(
            "Use a Finviz USD alias such as BTC or BTCUSD, or omit --symbol."
        ),
    )


def _validate_finviz_crypto_symbol_filter(
    requested: Any,
    *,
    operation: str = "finviz_crypto",
) -> Optional[Dict[str, Any]]:
    if requested in (None, ""):
        return None
    base, quote = _split_finviz_crypto_symbol(requested)
    if quote and quote not in _FINVIZ_CRYPTO_USD_QUOTES:
        return _finviz_crypto_unsupported_quote_error(
            requested,
            base=base,
            quote=quote,
            operation=operation,
        )
    return None


def _finviz_crypto_row_matches_symbol(row: Any, requested: Any) -> bool:
    if not isinstance(row, dict):
        return False
    base, quote = _split_finviz_crypto_symbol(requested)
    if not base:
        return False
    if quote and quote not in _FINVIZ_CRYPTO_USD_QUOTES:
        return False
    aliases = {base, f"{base}USD", f"{base}USDT", f"{base}USDC"}
    needle = _compact_finviz_market_symbol(requested)
    if needle:
        aliases.add(needle)
    for field in ("symbol", "ticker", "name"):
        token = _compact_finviz_market_symbol(row.get(field))
        if token and token in aliases:
            return True
    return False


# The future on the foreign currency of a pair. All are quoted in US dollars, so those of USDJPY, USDCAD and USDCHF move
# the other way round than the pair.
_FUTURES_OF_PAIRS = {
    "EURUSD": "6E",
    "GBPUSD": "6B",
    "AUDUSD": "6A",
    "NZDUSD": "6N",
    "USDJPY": "6J",
    "USDCAD": "6C",
    "USDCHF": "6S",
}


def _select_finviz_futures(rows: List[Dict[str, Any]], requested: str) -> List[Dict[str, Any]]:
    """Find futures by ticker or name, else by the beginning of either. A currency pair means the future on it."""
    pair = finviz_forex_symbol_to_mt5(requested)
    wanted = _compact_finviz_market_symbol(requested) if pair is None else _FUTURES_OF_PAIRS.get(pair, "")
    named = [(row, [_compact_finviz_market_symbol(row.get(field)) for field in ("symbol", "name")]) for row in rows]
    exact = [row for row, names in named if wanted and wanted in names]
    if exact or len(wanted) < 2:
        return exact
    return [row for row, names in named if any(name.startswith(wanted) for name in names)]


def _scope_finviz_row_warnings(
    warnings: Any,
    rows: List[Any],
) -> List[str]:
    if not isinstance(warnings, list):
        return []
    present = {
        _compact_finviz_market_symbol(row.get(field))
        for row in rows
        if isinstance(row, dict)
        for field in ("symbol", "ticker", "name")
    }
    present.discard("")
    scoped: List[str] = []
    for warning in warnings:
        text = str(warning)
        listed = re.search(
            r"omitted those prices for:\s*(.+?)\.?\s*$",
            text,
            flags=re.IGNORECASE,
        )
        if listed is None:
            scoped.append(text)
            continue
        names = [
            name.strip()
            for name in listed.group(1).split(",")
            if name.strip()
        ]
        kept_names = [
            name
            for name in names
            if _compact_finviz_market_symbol(name) in present
        ]
        if not kept_names:
            continue
        scoped.append(text[: listed.start(1)] + ", ".join(kept_names) + ".")
    return scoped


def _finviz_market_performance_periods(rows: Any) -> List[str]:
    if not isinstance(rows, list):
        return []
    periods: List[str] = []
    for period, field in _FINVIZ_MARKET_PERFORMANCE_PERIOD_FIELDS:
        if any(
            isinstance(row, dict) and row.get(field) not in (None, "")
            for row in rows
        ):
            periods.append(period)
    return periods


def _finviz_screen_compact_fields(view: Any) -> tuple[str, ...]:
    view_key = str(view or "overview").strip().lower()
    return _FINVIZ_SCREEN_COMPACT_FIELDS_BY_VIEW.get(
        view_key,
        _FINVIZ_SCREEN_COMPACT_FIELDS_BY_VIEW["overview"],
    )


def _read_finviz_screen_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Name the cells of a screener row and turn their texts into numbers."""
    # These cells hold a distance from the level in percent, not the level as on a company page.
    names = {"change": "change_pct", "high_52w": "high_52w_distance_pct", "low_52w": "low_52w_distance_pct"}
    out: Dict[str, Any] = {}
    for label, text in row.items():
        key = _normalize_finviz_output_key(label)
        key = names.get(key, key)
        out[key] = _normalize_finviz_fundamental_value(key, text)
    return out


def _compact_finviz_screen_row(
    row: Dict[str, Any],
    *,
    view: str = "overview",
) -> Dict[str, Any]:
    out = {
        field: row[field]
        for field in _finviz_screen_compact_fields(view)
        if field in row and (row[field] not in (None, "") or _is_finviz_number(field))
    }
    formatted = _format_finviz_large_number(out.get("market_cap"))
    if formatted is not None:
        out["market_cap_formatted"] = formatted
    return out


def _finviz_units(names: Iterable[str]) -> Dict[str, str]:
    """Units of the named metrics, for those whose name does not say it."""
    return {
        name: "percent (1.0 = 1%)" if _is_finviz_percent(name) else _FINVIZ_UNITS[name]
        for name in names
        if _is_finviz_percent(name) or name in _FINVIZ_UNITS
    }


def _finviz_units_of_rows(rows: List[Any]) -> Dict[str, str]:
    return _finviz_units(
        dict.fromkeys(
            key for row in rows if isinstance(row, dict) for key, value in row.items() if value not in (None, "")
        )
    )


def _resolve_finviz_performance_rank(
    rank_by: Any,
    order: Any,
    *,
    operation: str,
) -> tuple[Optional[str], str, Optional[str], Optional[Dict[str, Any]]]:
    rank_key = None if rank_by in (None, "") else str(rank_by).strip().lower()
    order_key = None if order in (None, "") else str(order).strip().lower()
    if rank_key is None:
        if order_key is not None:
            return None, "desc", None, _finviz_error_payload(
                "order requires rank_by.",
                code=f"{operation}_incompatible_parameters",
                operation=operation,
                details={"invalid": ["order"]},
            )
        return None, "desc", None, None
    field = _FINVIZ_PERFORMANCE_RANK_BY.get(rank_key)
    if field is None:
        return None, "desc", None, _finviz_error_payload(
            "rank_by must be one of: " + ", ".join(_FINVIZ_PERFORMANCE_RANK_BY) + ".",
            code=f"{operation}_invalid_rank_by",
            operation=operation,
            details={"rank_by": rank_by},
            valid_values={"rank_by": list(_FINVIZ_PERFORMANCE_RANK_BY)},
            remediation="Choose a rank_by value from valid_values.rank_by.",
        )
    if order_key is None:
        order_key = "desc"
    aliases = {
        "desc": "desc",
        "descending": "desc",
        "asc": "asc",
        "ascending": "asc",
    }
    resolved_order = aliases.get(order_key)
    if resolved_order is None:
        return None, "desc", None, _finviz_error_payload(
            "order must be one of: desc, asc.",
            code=f"{operation}_invalid_order",
            operation=operation,
            details={"order": order},
        )
    return rank_key, resolved_order, field, None


def _available_finviz_rank_by(rows: List[Any]) -> List[str]:
    available: List[str] = []
    for key, field in _FINVIZ_PERFORMANCE_RANK_BY.items():
        if any(
            isinstance(row, dict) and to_float_or_none(row.get(field)) is not None
            for row in rows
        ):
            available.append(key)
    return available


def _sort_finviz_performance_rows(
    rows: List[Any],
    *,
    field: str,
    descending: bool,
) -> List[Any]:
    ranked = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        numeric = to_float_or_none(row.get(field))
        if numeric is not None:
            ranked.append((numeric, row))
    ranked.sort(key=lambda pair: pair[0], reverse=descending)
    return [row for _, row in ranked]


def _normalize_finviz_market_payload(  # noqa: C901
    result: Dict[str, Any],
    *,
    rows_key: str,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    detail: str = "compact",
    tool: str,
    request: Dict[str, Any],
    symbol_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Shape a table of forex pairs, coins or futures: filter by symbol, rank, then page."""
    if not isinstance(result, dict) or "error" in result:
        return result
    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    rows = [_read_finviz_performance_row(row) for row in result.get(rows_key) or []]
    upstream_count = len(rows)
    filtered_non_forex = 0
    symbol_filter_norm: Optional[str] = None
    if rows_key == "pairs":
        rows = [row for row in rows if _is_known_forex_pair_row(row)]
        filtered_non_forex = upstream_count - len(rows)
        if symbol_filter not in (None, ""):
            symbol_filter_norm = finviz_forex_symbol_to_mt5(symbol_filter)
            if symbol_filter_norm is not None:
                rows = [row for row in rows if str(row.get("symbol") or "").upper() == symbol_filter_norm]
    elif symbol_filter not in (None, ""):
        symbol_filter_norm = str(symbol_filter).strip() or None
        if symbol_filter_norm is not None and rows_key == "coins":
            rows = [row for row in rows if _finviz_crypto_row_matches_symbol(row, symbol_filter_norm)]
        elif symbol_filter_norm is not None:
            rows = _select_finviz_futures(rows, symbol_filter_norm)
    unranked_count = 0
    rank_by_value, rank_order_value, rank_field, rank_error = _resolve_finviz_performance_rank(
        request.get("rank_by"),
        request.get("order"),
        operation=tool,
    )
    if rank_error is not None:
        return rank_error
    if rank_field is not None and (rows or symbol_filter_norm is None):
        available_rank_by = _available_finviz_rank_by(rows)
        if rank_by_value not in available_rank_by:
            return _finviz_error_payload(
                f"rank_by={rank_by_value!r} is not present in this provider snapshot.",
                code=f"{tool}_rank_by_unavailable",
                operation=tool,
                details={"rank_by": rank_by_value, "available": available_rank_by},
            )
        matched_count = len(rows)
        rows = _sort_finviz_performance_rows(rows, field=rank_field, descending=rank_order_value == "desc")
        unranked_count = matched_count - len(rows)
    limit_value = _coerce_finviz_limit(limit, default=len(rows))
    offset_value = _coerce_finviz_offset(offset)
    output_rows = [
        {key: round(value, 6) if key in _FINVIZ_PERFORMANCE_RANK_BY.values() else value for key, value in row.items()}
        for row in rows[offset_value : offset_value + limit_value]
    ]
    if detail_mode != "full":
        output_rows = [_compact_finviz_market_row(row, rows_key=rows_key) for row in output_rows]
    out = {key: value for key, value in result.items() if key != rows_key}
    if rows_key == "coins" and symbol_filter_norm is not None:
        scoped_warnings = _scope_finviz_row_warnings(out.pop("warnings", None), rows)
        if scoped_warnings:
            out["warnings"] = scoped_warnings
    out["items"] = output_rows
    out["row_key"] = "items"
    out["count"] = len(output_rows)
    if symbol_filter_norm is not None:
        out["symbol"] = symbol_filter_norm
    _apply_finviz_pagination_contract(
        out, returned=len(output_rows), limit=limit_value, offset=offset_value, total=len(rows)
    )
    out["detail"] = detail_mode
    has_price = any(row.get("price") is not None for row in rows)
    if has_price and rows_key == "coins":
        out["price_currency"] = _FINVIZ_USD_PRICE_CURRENCY
    if has_price and rows_key == "pairs":
        out["price_currency_basis"] = "quote_currency"
        _append_finviz_warning(out, _FINVIZ_FOREX_DELAYED_PRICE_WARNING)
    if rows:
        _add_finviz_price_age(out)
    if symbol_filter_norm is not None and not rows:
        market = {"pairs": "forex", "coins": "crypto", "futures": "futures"}[rows_key]
        _append_finviz_warning(out, f"No Finviz {market} row matched symbol {symbol_filter_norm}.")
    if symbol_filter_norm is not None and rows_key != "pairs":
        out["requested_symbol"] = symbol_filter_norm
        if len(rows) == 1:
            out["provider_symbol"] = out["symbol"] = rows[0]["symbol"]
    if rows_key == "futures":
        _append_finviz_warning(out, _FINVIZ_FUTURES_DELAYED_WARNING)
        pair = finviz_forex_symbol_to_mt5(symbol_filter_norm)
        if rows and pair is not None and pair.startswith("USD"):
            _append_finviz_warning(
                out,
                f"{rows[0]['symbol']} is quoted in US dollars per {pair[3:]}, the other way round than {pair}, so its "
                "performance has the opposite sign.",
            )
    out["performance_format"] = "percent"
    if rank_field is not None:
        if unranked_count:
            out["unranked_count"] = unranked_count
            _append_finviz_warning(
                out, f"Excluded {unranked_count} rows without a finite {rank_field} from ranking.",
            )
        out["rank_by"] = rank_by_value
        out["order"] = rank_order_value
        out["selection_order"] = f"{rank_field}_{rank_order_value}ending"
    else:
        out["selection_order"] = "provider_table_order"
    units = _finviz_units_of_rows(output_rows)
    if units:
        out["units"] = units
    limitations: Dict[str, Any] = {}
    periods = _finviz_market_performance_periods(output_rows)
    if periods:
        limitations["performance_periods"] = periods
    if rows_key == "pairs" and has_price:
        limitations["price"] = "delayed_web_quote_not_executable"
    if rows_key == "futures":
        limitations["contract_identity"] = "expiry_exchange_and_roll_basis_unavailable"
    if limitations:
        out["data_limitations"] = limitations
    if detail_mode == "full":
        out["meta"] = _build_tool_contract_meta(
            tool=tool,
            request=request,
            stats={
                "available": len(rows),
                "returned": len(output_rows),
                "filtered_non_forex": filtered_non_forex if rows_key == "pairs" else None,
            },
        )
    return out


def _read_finviz_performance_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Name the cells of a performance table. Changes arrive as fractions and leave in percent."""
    out = {_snake_finviz_market_key(key): value for key, value in row.items()}
    for source, name in (("ticker", "symbol"), ("pair", "symbol"), ("label", "name")):
        if name not in out and source in out:
            out[name] = out.pop(source)
    for field in [field for field in out if field.startswith("perf_")]:
        change = finviz_percent_value(out.pop(field), decimals=None)
        if change is not None:
            out[f"{field}_pct"] = change
    if "price" in out:
        out["price"] = _parse_finviz_numeric_value(out["price"])
    return _normalize_finviz_forex_symbol(out) if _is_known_forex_pair_row(out) else out


def _coerce_finviz_limit(limit: Optional[int], *, default: int) -> int:
    if limit is None:
        return max(0, int(default))
    return max(0, int(limit))


def _coerce_finviz_offset(offset: Optional[int]) -> int:
    try:
        return max(0, int(offset or 0))
    except Exception:
        return 0


_FINVIZ_FLAT_PAGINATION_FIELDS = (
    "total",
    "total_count",
    "total_lower_bound",
    "total_is_lower_bound",
    "offset",
    "limit",
    "page",
    "pages",
    "has_more",
    "more_available",
    "next_offset",
    "next_page",
    "truncated",
)


def _apply_finviz_pagination_contract(
    out: Dict[str, Any],
    *,
    returned: int,
    limit: int,
    page: int = 1,
    offset: Optional[int] = None,
    total: Any = None,
    total_lower_bound: Any = None,
    has_more: Optional[bool] = None,
) -> Dict[str, Any]:
    """Replace Finviz page aliases with the canonical offset pagination block."""
    limit_value = max(1, int(limit))
    page_value = max(1, int(page))
    offset_value = (
        (page_value - 1) * limit_value
        if offset is None
        else _coerce_finviz_offset(offset)
    )
    returned_value = max(0, int(returned))

    exact_total: Optional[int]
    try:
        exact_total = None if total in (None, "") else max(0, int(total))
    except (TypeError, ValueError):
        exact_total = None
    try:
        lower_bound = (
            None
            if total_lower_bound in (None, "")
            else max(0, int(total_lower_bound))
        )
    except (TypeError, ValueError):
        lower_bound = None

    if exact_total is not None:
        pagination = build_pagination_meta(
            total=exact_total,
            returned=returned_value,
            offset=offset_value,
            limit=limit_value,
        )
    else:
        if returned_value == 0:
            lower_bound_value = lower_bound if lower_bound is not None else 0
            has_more = False
        else:
            minimum_total = offset_value + returned_value + (1 if has_more else 0)
            lower_bound_value = max(lower_bound or 0, minimum_total)
        pagination = {
            "total": None,
            "total_lower_bound": lower_bound_value,
            "returned": returned_value,
            "offset": offset_value,
            "limit": limit_value,
            "has_more": bool(has_more),
            "more_available": None,
        }

    for field in _FINVIZ_FLAT_PAGINATION_FIELDS:
        out.pop(field, None)
    out["pagination"] = pagination
    return out


def _build_tool_contract_meta(
    *,
    tool: str,
    request: Dict[str, Any],
    stats: Optional[Dict[str, Any]] = None,
    pagination: Optional[Dict[str, Any]] = None,
    legends: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"tool": tool}
    if stats:
        out["stats"] = {
            key: value for key, value in stats.items() if value is not None
        }
    if pagination:
        out["pagination"] = {
            key: value for key, value in pagination.items() if value is not None
        }
    if legends:
        out["legends"] = legends
    return out


_FINVIZ_OUTPUT_KEY_MAP = {
    "#Shares": "shares",
    "#Shares Total": "shares_total",
    "Datetime": "datetime",
    "For": "for_currency",
    "Market Cap": "market_cap",
    "Market Cap.": "market_cap",
    "ReferenceDate": "reference_date",
    "SEC Form 4": "sec_form_4",
    "SEC Form 4 Link": "sec_form_4_link",
    "Insider Trading": "owner",
    "Insider_id": "insider_id",
    "Ticker": "symbol",
    "ticker": "symbol",
    "Value ($)": "value_usd",
    "dateFrom": "start",
    "dateTo": "end",
    "earningsdate": "earnings_date",
    "EarningsDate": "earnings_date",
    "isearningdateestimate": "is_earning_date_estimate",
    "IsEarningDateEstimate": "is_earning_date_estimate",
    "epsestimate": "eps_estimate",
    "EPSEstimate": "eps_estimate",
    "epsactual": "eps_actual",
    "EPSActual": "eps_actual",
    "epssurprise": "eps_surprise",
    "EPSSurprise": "eps_surprise",
    "epsreportedsurprise": "eps_reported_surprise",
    "EPSReportedSurprise": "eps_reported_surprise",
    "salesestimate": "sales_estimate",
    "SalesEstimate": "sales_estimate",
    "salesactual": "sales_actual",
    "SalesActual": "sales_actual",
    "salessurprise": "sales_surprise",
    "SalesSurprise": "sales_surprise",
    "marketcap": "market_cap",
    "MarketCap": "market_cap",
    "P/E": "pe_ratio",
    "Forward P/E": "forward_pe",
    "Fwd P/E": "forward_pe",
    "P/S": "price_to_sales",
    "P/B": "price_to_book",
    "P/C": "price_to_cash",
    "P/FCF": "price_to_free_cash_flow",
    "Price/Cash": "price_to_cash",
    "Price/Free Cash Flow": "price_to_free_cash_flow",
    "EPS past 3/5Y": "eps_past_3_5_y",
    "Sales past 3/5Y": "sales_past_3_5_y",
    "EPS (ttm)": "eps_ttm",
    "EPS this Y": "eps_this_year_growth_pct",
    "EPS next Y": "eps_next_year_growth_pct",
    "EPS next 5 Y": "eps_next_5y_growth_pct",
    "EPS Y/Y TTM": "eps_yoy_ttm_growth_pct",
    "EPS Q/Q": "eps_qoq_growth_pct",
    "Sales Y/Y TTM": "sales_yoy_ttm_growth_pct",
    "Sales Q/Q": "sales_qoq_growth_pct",
    "EPS next Q": "eps_next_q",
    "52W High": "high_52w",
    "52W Low": "low_52w",
    "RSI (14)": "rsi_14",
    "RSI": "rsi_14",
    "SMA20": "sma20_distance_pct",
    "SMA50": "sma50_distance_pct",
    "SMA200": "sma200_distance_pct",
    "ATR (14)": "atr_14",
    "ATR": "atr_14",
    "ROA": "return_on_assets",
    "ROE": "return_on_equity",
    "ROIC": "return_on_invested_capital",
    "Curr R": "current_ratio",
    "Quick R": "quick_ratio",
    "LT Debt/Eq": "long_term_debt_to_equity",
    "LTDebt/Eq": "long_term_debt_to_equity",
    "Debt/Eq": "debt_to_equity",
    "Outer": "firm",
    "outer": "firm",
    "Gross M": "gross_margin",
    "Oper M": "operating_margin",
    "Oper Margin": "operating_margin",
    "Profit M": "profit_margin",
    "Book/sh": "book_value_per_share",
    "Shs Outstand": "shares_outstanding",
    "Outstanding": "shares_outstanding",
    "Shs Float": "shares_float",
    "Float": "shares_float",
    "Perf Week": "performance_week",
    "Perf Month": "performance_month",
    "Perf Quarter": "performance_quarter",
    "Perf Half Y": "performance_half_year",
    "Perf Year": "performance_year",
    "Perf YTD": "performance_ytd",
    "Perf 3Y": "performance_3y",
    "Perf 5Y": "performance_5y",
    "Perf 10Y": "performance_10y",
    "Volatility W": "volatility_w_pct",
    "Volatility M": "volatility_m_pct",
    "Volatility": "volatility",
    "Cash/sh": "cash_per_share",
    "Cash/Sh": "cash_per_share",
    "Employees": "employees",
    "EV/EBITDA": "ev_ebitda",
    "EV/Sales": "ev_sales",
    "Recom": "recom",
    "Target Price": "target_price",
    "Prev Close": "prev_close",
    "Short Interest": "short_interest",
    "Option/Short": "option_short",
    "EPS/Sales Surpr.": "eps_sales_surpr",
    "EPS/Sales Surprise": "eps_sales_surpr",
    "Earnings": "earnings",
    "Dividend %": "dividend_yield",
    "Dividend Est.": "dividend_est",
    "Dividend TTM": "dividend_ttm",
    "Dividend Ex-Date": "dividend_ex_date",
    "Dividend Gr. 3Y": "dividend_growth_3y_cagr_pct",
    "Dividend Gr. 5Y": "dividend_growth_5y_cagr_pct",
    "Dividend Gr. 3/5Y": "dividend_growth_3_5_y",
}
_FINVIZ_OUTPUT_KEY_ALIASES = {
    "dividend_growth_3y": "dividend_growth_3y_cagr_pct",
    "dividend_growth_5y": "dividend_growth_5y_cagr_pct",
    "eps_next_5_y": "eps_next_5y_growth_pct",
    "eps_next_5y": "eps_next_5y_growth_pct",
    "eps_next_y": "eps_next_year_growth_pct",
    "eps_past_5_y": "eps_past_5y_cagr_pct",
    "eps_past_5y": "eps_past_5y_cagr_pct",
    "eps_q_q": "eps_qoq_growth_pct",
    "eps_this_y": "eps_this_year_growth_pct",
    "eps_y_y_ttm": "eps_yoy_ttm_growth_pct",
    "oper_margin": "operating_margin",
    "perf_quart": "performance_quarter",
    "perf_quart_pct": "performance_quarter",
    "perf_half": "performance_half_year",
    "perf_half_pct": "performance_half_year",
    "change_from_open": "change_from_open_pct",
    "gap": "gap_pct",
    "sales_past_5_y": "sales_past_5y_cagr_pct",
    "sales_past_5y": "sales_past_5y_cagr_pct",
    "sales_q_q": "sales_qoq_growth_pct",
    "sales_y_y_ttm": "sales_yoy_ttm_growth_pct",
    "date_from": "start",
    "date_to": "end",
    "cash_sh": "cash_per_share",
    "cash_per_sh": "cash_per_share",
    "eps_sales_surprise": "eps_sales_surpr",
}
# Percentages whose names do not end in "_pct".
_FINVIZ_PERCENT_KEYS = frozenset(
    {
        "return_on_assets",
        "return_on_equity",
        "return_on_invested_capital",
        "gross_margin",
        "operating_margin",
        "profit_margin",
        "performance_week",
        "performance_month",
        "performance_quarter",
        "performance_half_year",
        "performance_year",
        "performance_ytd",
        "performance_3y",
        "performance_5y",
        "performance_10y",
        "dividend_yield",
        "payout",
        "insider_own",
        "insider_trans",
        "inst_own",
        "inst_trans",
        "short_float",
    }
)
_FINVIZ_NUMBER_KEYS = frozenset(
    {
        "market_cap",
        "enterprise_value",
        "income",
        "sales",
        "price",
        "prev_close",
        "target_price",
        "volume",
        "avg_volume",
        "rel_volume",
        "pe_ratio",
        "forward_pe",
        "peg",
        "price_to_sales",
        "price_to_book",
        "price_to_cash",
        "price_to_free_cash_flow",
        "ev_ebitda",
        "ev_sales",
        "eps_ttm",
        "eps_next_q",
        "eps_next_year_estimate",
        "rsi_14",
        "atr_14",
        "beta",
        "current_ratio",
        "quick_ratio",
        "long_term_debt_to_equity",
        "debt_to_equity",
        "book_value_per_share",
        "cash_per_share",
        "dividend_est",
        "dividend_ttm",
        "shares_outstanding",
        "shares_float",
        "short_interest",
        "short_ratio",
        "employees",
        "recom",
    }
)
_FINVIZ_UNITS = {
    **dict.fromkeys(
        (
            "eps_ttm",
            "eps_next_q",
            "eps_next_year_estimate",
            "cash_per_share",
            "target_price",
            "prev_close",
            "book_value_per_share",
            "dividend_est",
            "dividend_ttm",
        ),
        "listing_currency_per_share",
    ),
    "employees": "count",
    "short_interest": "shares",
    "short_ratio": "days_to_cover",
    "recom": "analyst_consensus_1_strong_buy_to_5_sell",
}
_FINVIZ_NUMERIC_SUFFIX_MULTIPLIERS = {"K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}
_FINVIZ_INTEGER_NUMERIC_KEYS = frozenset(
    {
        "market_cap",
        "enterprise_value",
        "income",
        "sales",
        "volume",
        "avg_volume",
        "shares_outstanding",
        "shares_float",
        "short_interest",
        "employees",
    }
)


def _is_finviz_percent(name: str) -> bool:
    return name.endswith("_pct") or name in _FINVIZ_PERCENT_KEYS


def _is_finviz_number(name: str) -> bool:
    return name in _FINVIZ_NUMBER_KEYS or _is_finviz_percent(name)


def _normalize_finviz_output_key(key: Any) -> str:
    text = str(key).strip()
    mapped = _FINVIZ_OUTPUT_KEY_MAP.get(text)
    if mapped:
        return mapped
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text)
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", text)
    text = text.replace("%", " pct ").replace("&", " and ").replace("/", " ")
    text = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    normalized = text or str(key)
    return _FINVIZ_OUTPUT_KEY_ALIASES.get(normalized, normalized)


def _parse_finviz_numeric_value(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return to_float_or_none(value)
    text = str(value).strip().replace(",", "")
    if not text or text in {"-", "N/A", "n/a", "None", "none", "null"}:
        return None
    if text.endswith("%"):
        text = text[:-1].strip()
    multiplier = 1
    if text and text[-1].upper() in _FINVIZ_NUMERIC_SUFFIX_MULTIPLIERS:
        multiplier = _FINVIZ_NUMERIC_SUFFIX_MULTIPLIERS[text[-1].upper()]
        text = text[:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return None
    # As floats, 8.28 times a billion is 8279999999.999999.
    return to_float_or_none(float(Decimal(text) * multiplier))


def _normalize_finviz_fundamental_value(key: str, value: Any) -> Any:
    if not _is_finviz_number(key):
        return value
    parsed = _parse_finviz_numeric_value(value)
    if parsed is not None and key in _FINVIZ_INTEGER_NUMERIC_KEYS and parsed.is_integer():
        return int(parsed)
    return parsed


def _format_finviz_large_number(value: Any) -> Optional[str]:
    number = _parse_finviz_numeric_value(value)
    if number is None:
        return None
    abs_number = abs(float(number))
    for threshold, suffix in (
        (1_000_000_000_000.0, "T"),
        (1_000_000_000.0, "B"),
        (1_000_000.0, "M"),
        (1_000.0, "K"),
    ):
        if abs_number >= threshold:
            text = f"{float(number) / threshold:.2f}".rstrip("0").rstrip(".")
            return f"{text}{suffix}"
    return f"{float(number):.0f}"


def _normalize_finviz_output_row(row: Any) -> Any:
    if not isinstance(row, dict):
        return row
    normalized = {
        _normalize_finviz_output_key(key): value for key, value in row.items()
    }
    conflicts = normalized.get("provider_conflicts")
    if isinstance(conflicts, dict):
        normalized["provider_conflicts"] = {
            _normalize_finviz_output_key(key): value
            for key, value in conflicts.items()
        }
    return normalized


def _normalize_finviz_output_rows(rows: Any) -> Any:
    if not isinstance(rows, list):
        return rows
    return [_normalize_finviz_output_row(row) for row in rows]


def _validate_finviz_detail(detail: str, *, operation: str) -> Optional[Dict[str, Any]]:
    normalized = str(detail or "compact").strip().lower()
    if normalized in {"compact", "standard", "summary", "full"}:
        return None
    return _finviz_error_payload(
        _FINVIZ_DETAIL_ERROR,
        code=f"{operation}_invalid_detail",
        operation=operation,
        details={"detail": detail},
    )
