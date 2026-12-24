"""Finviz fundamentals and company-description adapters."""

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

from mtdata.core.finviz.common import (
    _FINVIZ_DELAYED_FRESHNESS,
    _FINVIZ_DETAIL_ERROR,
    _FINVIZ_USD_PRICE_CURRENCY,
    _append_finviz_warning,
    _attach_finviz_symbol_identity,
    _finviz_error_payload,
    _finviz_units,
    _format_finviz_large_number,
    _normalize_finviz_fundamental_value,
    _normalize_finviz_output_key,
    _parse_finviz_numeric_value,
    _require_equity_symbol,
    _run_logged_tool,
    _validate_finviz_detail,
)
from mtdata.services.finviz import (
    get_company_name,
    get_stock_description,
    get_stock_fundamentals,
)
from mtdata.services.finviz.dates import (
    normalize_finviz_date_string,
    parse_finviz_earnings_date,
)
from mtdata.shared.output_contract import normalize_output_verbosity_detail
from mtdata.shared.schema import DetailLiteral

_FINVIZ_FUNDAMENTAL_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "summary": (
        "company",
        "sector",
        "industry",
        "market_cap",
        "price",
        "change_pct",
        "pe_ratio",
        "forward_pe",
        "eps_ttm",
        "high_52w_price",
        "high_52w_distance_pct",
        "low_52w_price",
        "low_52w_distance_pct",
        "rsi_14",
    ),
    "valuation": (
        "market_cap",
        "pe_ratio",
        "forward_pe",
        "peg",
        "price_to_sales",
        "price_to_book",
        "price_to_cash",
        "price_to_free_cash_flow",
        "eps_ttm",
        "eps_next_q",
        "eps_next_year_estimate",
        "eps_next_year_growth_pct",
    ),
    "performance": (
        "performance_week",
        "performance_month",
        "performance_quarter",
        "performance_half_year",
        "performance_year",
        "performance_ytd",
        "performance_3y",
        "performance_5y",
        "performance_10y",
        "high_52w_price",
        "high_52w_distance_pct",
        "low_52w_price",
        "low_52w_distance_pct",
    ),
    "technical": (
        "price",
        "change_pct",
        "rsi_14",
        "sma20_distance_pct",
        "sma50_distance_pct",
        "sma200_distance_pct",
        "atr_14",
        "beta",
        "volatility_w_pct",
        "volatility_m_pct",
        "volume",
        "avg_volume",
        "rel_volume",
    ),
    "dividends": (
        "dividend_est",
        "dividend_est_yield_pct",
        "dividend_ttm",
        "dividend_ttm_yield_pct",
        "dividend_ex_date",
        "dividend_growth_3y_cagr_pct",
        "dividend_growth_5y_cagr_pct",
        "payout",
    ),
    "ownership": (
        "insider_own",
        "insider_trans",
        "inst_own",
        "inst_trans",
        "short_float",
        "short_ratio",
    ),
    "profile": (
        "company",
        "sector",
        "industry",
        "country",
        "exchange",
        "index",
        "employees",
        "ipo",
    ),
}
_FINVIZ_FUNDAMENTAL_CATEGORY_ALIASES = {
    "overview": "summary",
    "tech": "technical",
    "valuation_metrics": "valuation",
}
# Cells with two numbers, such as "360.83 -5.10%" or "1.11 (0.32%)".
_FINVIZ_TWO_NUMBER_CELLS = {
    "high_52w": ("high_52w_price", "high_52w_distance_pct"),
    "low_52w": ("low_52w_price", "low_52w_distance_pct"),
    "eps_past_3_5_y": ("eps_past_3y_cagr_pct", "eps_past_5y_cagr_pct"),
    "sales_past_3_5_y": ("sales_past_3y_cagr_pct", "sales_past_5y_cagr_pct"),
    "eps_sales_surpr": ("eps_surprise_pct", "sales_surprise_pct"),
    "dividend_growth_3_5_y": ("dividend_growth_3y_cagr_pct", "dividend_growth_5y_cagr_pct"),
    "dividend_est": ("dividend_est", "dividend_est_yield_pct"),
    "dividend_ttm": ("dividend_ttm", "dividend_ttm_yield_pct"),
}
_FINVIZ_YES_NO = {"yes": True, "no": False}
_FINVIZ_LARGE_NUMBER_FORMAT_KEYS = frozenset(
    {
        "market_cap",
        "enterprise_value",
        "income",
        "sales",
        "volume",
        "avg_volume",
        "shares_outstanding",
        "shares_float",
        "employees",
        "short_interest",
    }
)


def _read_finviz_metric(label: str, text: str) -> Dict[str, Any]:
    """Turn one cell of a company page into named values. A cell that cannot be read stays as text under raw_<name>."""
    key = _normalize_finviz_output_key(label)
    if label.startswith("EPS next Y"):
        # Two cells have this label: the estimate in dollars, and the growth in percent.
        key = "eps_next_year_growth_pct" if text.endswith("%") else "eps_next_year_estimate"
    if key in _FINVIZ_TWO_NUMBER_CELLS:
        names = _FINVIZ_TWO_NUMBER_CELLS[key]
        numbers = [_parse_finviz_numeric_value(part.strip("()")) for part in text.split()]
        values = {name: number for name, number in zip(names, numbers) if number is not None}
        return values if values and len(numbers) <= 2 else {f"raw_{names[0]}": text}
    if key == "option_short":
        answers = [_FINVIZ_YES_NO.get(part.strip().lower()) for part in text.split("/")]
        return dict(zip(("options_available", "shortable"), answers))
    if key == "earnings":
        day, _space, session = text.rpartition(" ")
        if session.lower() not in {"amc", "bmo"}:
            day, session = text, ""
        report = parse_finviz_earnings_date(day)
        values = {"earnings_date": report.isoformat() if report else day}
        return {**values, "earnings_session": session.lower()} if session else values
    if key in {"dividend_ex_date", "ipo"}:
        return {key: normalize_finviz_date_string(text)}
    value = _normalize_finviz_fundamental_value(key, text)
    return {key: value} if value is not None else {f"raw_{key}": text}


def _read_finviz_metrics(cells: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    """Read all cells of a company page. The second result tells which names a label or an old name stands for."""
    metrics: Dict[str, Any] = {}
    names: Dict[str, List[str]] = {}
    for label, cell in cells.items():
        text = str(cell if cell is not None else "").strip()
        if not text:
            continue
        values = _read_finviz_metric(label, text)
        metrics.update(values)
        for alias in {label.lower(), _normalize_finviz_output_key(label)}:
            names.setdefault(alias, []).extend(values)
    return metrics, names


def _add_finviz_large_number_formats(fundamentals: Dict[str, Any]) -> None:
    for key in sorted(_FINVIZ_LARGE_NUMBER_FORMAT_KEYS):
        if key not in fundamentals:
            continue
        formatted_key = f"{key}_formatted"
        if formatted_key in fundamentals:
            continue
        formatted = _format_finviz_large_number(fundamentals.get(key))
        if formatted:
            fundamentals[formatted_key] = formatted


def _add_finviz_52w_quality_flags(
    fundamentals: Dict[str, Any],
    *,
    include_diagnostics: bool = False,
) -> None:
    price = _parse_finviz_numeric_value(fundamentals.get("price"))
    if price is None or price <= 0:
        return
    warnings_out: List[str] = []
    high = _parse_finviz_numeric_value(fundamentals.get("high_52w_price"))
    if high is not None and high > 0 and price > high:
        fundamentals["new_52w_high"] = False
        fundamentals["new_52w_high_unconfirmed"] = True
        if include_diagnostics:
            fundamentals["high_52w_distance_pct_recomputed"] = round(
                ((price - high) / high) * 100.0,
                2,
            )
        warnings_out.append(
            "Current price is above the reported 52-week high; upstream 52-week data may be delayed."
        )
    low = _parse_finviz_numeric_value(fundamentals.get("low_52w_price"))
    if low is not None and low > 0 and price < low:
        fundamentals["new_52w_low"] = False
        fundamentals["new_52w_low_unconfirmed"] = True
        if include_diagnostics:
            fundamentals["low_52w_distance_pct_recomputed"] = round(
                ((price - low) / low) * 100.0,
                2,
            )
        warnings_out.append(
            "Current price is below the reported 52-week low; upstream 52-week data may be delayed."
        )
    if warnings_out:
        existing = fundamentals.get("data_quality_warnings")
        if not isinstance(existing, list):
            existing = []
        for warning in warnings_out:
            if warning not in existing:
                existing.append(warning)
        fundamentals["data_quality_warnings"] = existing


def _parse_finviz_fields(fields: Optional[Union[str, list[str]]]) -> Optional[list[str]]:
    if fields is None:
        return None
    if isinstance(fields, str):
        return [field.strip() for field in fields.split(",") if field.strip()]
    return [str(field).strip() for field in fields if str(field).strip()]


def _parse_finviz_fundamental_categories(
    category: Any,
) -> tuple[list[str], str]:
    category_input = str(category or "summary").strip().lower()
    parts: list[str] = []
    for raw_part in category_input.replace(";", ",").split(","):
        part = raw_part.strip().lower()
        if not part:
            continue
        part = _FINVIZ_FUNDAMENTAL_CATEGORY_ALIASES.get(part, part)
        if part not in parts:
            parts.append(part)
    if not parts:
        parts = ["summary"]
    mode = "all" if "all" in parts else ",".join(parts)
    return parts, mode


def _filter_finviz_fundamentals_payload(
    result: Dict[str, Any],
    *,
    detail: str,
    category: str,
    fields: Optional[Union[str, list[str]]],
) -> Dict[str, Any]:
    cells = result.get("fundamentals")
    if not isinstance(cells, dict):
        return result

    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    category_input = str(category or "summary").strip().lower()
    category_parts, category_mode = _parse_finviz_fundamental_categories(category)
    if str(detail or "compact").strip().lower() not in {"compact", "standard", "summary", "full"}:
        return _finviz_error_payload(
            _FINVIZ_DETAIL_ERROR,
            code="finviz_fundamentals_invalid_detail",
            operation="finviz_fundamentals",
            details={"detail": detail},
        )
    invalid_categories = [
        part
        for part in category_parts
        if part != "all" and part not in _FINVIZ_FUNDAMENTAL_CATEGORIES
    ]
    if invalid_categories:
        return _finviz_error_payload(
            (
                "category must be one of: all, "
                + ", ".join(sorted(_FINVIZ_FUNDAMENTAL_CATEGORIES))
                + "."
            ),
            code="finviz_fundamentals_invalid_category",
            operation="finviz_fundamentals",
            details={"category": category, "invalid": invalid_categories},
        )

    metrics, names = _read_finviz_metrics(cells)
    requested_fields = _parse_finviz_fields(fields)
    missing_fields: list[str] = []
    if requested_fields is not None:
        wanted: List[str] = []
        for field in dict.fromkeys(requested_fields):
            found = [field] if field in metrics else names.get(field.lower(), [])
            wanted += found
            if not found:
                missing_fields.append(field)
        if not wanted:
            error = _finviz_error_payload(
                "fields must contain at least one available Finviz fundamental field.",
                code="finviz_fundamentals_fields_invalid",
                operation="finviz_fundamentals",
                details={"requested_fields": requested_fields, "missing_fields": missing_fields},
            )
            error["valid_values"] = {"fields": sorted(metrics)}
            error["remediation"] = (
                "Choose a field from valid_values.fields, or omit fields and use "
                "--sections all to see every available metric."
            )
            return error
        category_out = "custom"
    elif category_mode == "all":
        wanted = list(metrics)
        category_out = "all"
    else:
        wanted = [name for part in category_parts for name in _FINVIZ_FUNDAMENTAL_CATEGORIES[part]]
        wanted = [name if name in metrics else f"raw_{name}" for name in wanted]
        category_out = category_mode

    filtered = {name: metrics[name] for name in wanted if name in metrics}
    selected_count = len(filtered)
    _add_finviz_large_number_formats(filtered)
    out = dict(result)
    out["currency"] = "USD"
    _add_finviz_52w_quality_flags(
        filtered,
        include_diagnostics=detail_mode == "full",
    )
    out["fundamentals"] = filtered
    if filtered.get("data_quality_warnings"):
        out["trust"] = "degraded"
    units = _finviz_units(filtered)
    if units:
        out["units"] = units
    out["detail"] = detail_mode
    out["category"] = category_out
    out["freshness"] = _FINVIZ_DELAYED_FRESHNESS
    out["data_delayed"] = True
    if "price" in filtered:
        out["price_source"] = _FINVIZ_DELAYED_FRESHNESS
        out["price_currency"] = _FINVIZ_USD_PRICE_CURRENCY
    if category_input != category_mode:
        out["category_requested"] = category_input
    if detail_mode == "full":
        out["available_field_count"] = len(metrics)
        out["omitted_field_count"] = len(metrics) - selected_count
    if missing_fields:
        out["missing_fields"] = missing_fields
        out["partial_failure"] = True
        _append_finviz_warning(
            out,
            "Some requested fundamental fields were unavailable and were omitted.",
        )
    return out


def finviz_fundamentals(
    symbol: str,
    detail: DetailLiteral = "compact",  # type: ignore
    category: str = "summary",
    fields: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Get fundamental data for a US stock symbol.
    
    Returns metrics like P/E, EPS, market cap, sector, industry, dividend yield,
    52-week range, analyst recommendations, and more.
    
    Parameters
    ----------
    symbol : str
        US stock ticker or broker-style equity symbol (for example AAPL or
        AAPL.NAS). The response distinguishes the requested symbol from the
        normalized Finviz ticker.
    
    Returns
    -------
    dict
        Fundamental metrics for the stock. By default this returns a compact
        summary. ``category="all"`` returns every available metric.
    
    Example
    -------
    >>> finviz_fundamentals("AAPL")
    {"success": True, "symbol": "AAPL", "fundamentals": {"pe_ratio": "28.5", ...}}
    """
    def _run() -> Dict[str, Any]:
        symbol_norm, error = _require_equity_symbol(
            symbol,
            tool_name="finviz_fundamentals",
        )
        if error is not None:
            return error
        result = get_stock_fundamentals(symbol_norm)
        result = _filter_finviz_fundamentals_payload(
            result,
            detail=detail,
            category=category,
            fields=fields,
        )
        return _attach_finviz_symbol_identity(
            result,
            requested_symbol=symbol,
            finviz_ticker=symbol_norm,
        )

    return _run_logged_tool(
        "finviz_fundamentals",
        {"symbol": symbol, "detail": detail, "category": category, "fields": fields},
        _run,
        include_equity_session=True,
    )


def finviz_company_error(symbol: str) -> Optional[Dict[str, Any]]:
    """Load the page that all sections of a company profile are read from. Returns the error if that fails."""
    ticker, error = _require_equity_symbol(symbol, tool_name="equity_profile")
    result = get_company_name(ticker) if error is None else error
    if result.get("success"):
        return None
    return _attach_finviz_symbol_identity(result, requested_symbol=symbol, finviz_ticker=ticker)


_FINVIZ_DESCRIPTION_COMPACT_CHARS = 600


def _apply_finviz_description_detail(
    result: Dict[str, Any], *, detail: str
) -> Dict[str, Any]:
    """Truncate a long company description for compact detail."""
    if not isinstance(result, dict) or result.get("error"):
        return result
    if str(detail or "compact").strip().lower() == "full":
        return result
    description = result.get("description")
    if not isinstance(description, str):
        return result
    full_length = len(description)
    if full_length <= _FINVIZ_DESCRIPTION_COMPACT_CHARS:
        return result
    truncated = description[:_FINVIZ_DESCRIPTION_COMPACT_CHARS].rstrip()
    sentence_cut = truncated.rfind(". ")
    if sentence_cut >= int(_FINVIZ_DESCRIPTION_COMPACT_CHARS * 0.5):
        truncated = truncated[: sentence_cut + 1]
    out = dict(result)
    out["description"] = truncated
    out["description_truncated"] = True
    out["description_full_length"] = full_length
    out["detail_hint"] = "Use --detail full for the complete description."
    return out


def finviz_description(
    symbol: str,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """
    Get company business description for a US stock.

    Parameters
    ----------
    symbol : str
        Stock ticker symbol (e.g., AAPL, TSLA)
    detail : str
        Output detail: compact (default) truncates a long description for token
        efficiency; full returns the complete text.

    Returns
    -------
    dict
        Company description text
    """
    def _run() -> Dict[str, Any]:
        detail_error = _validate_finviz_detail(detail, operation="finviz_description")
        if detail_error is not None:
            return detail_error
        symbol_norm, error = _require_equity_symbol(
            symbol,
            tool_name="finviz_description",
        )
        if error is not None:
            return error
        return _attach_finviz_symbol_identity(
            _apply_finviz_description_detail(
                get_stock_description(symbol_norm), detail=detail
            ),
            requested_symbol=symbol,
            finviz_ticker=symbol_norm,
        )

    return _run_logged_tool(
        "finviz_description",
        {"symbol": symbol, "detail": detail},
        _run,
    )
