"""Finviz fundamentals and company-description adapters."""

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from mtdata.core.finviz.common import (
    _add_finviz_price_age,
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

# The metrics of each section of the profile. The section "all" has every one.
FUNDAMENTAL_SECTIONS: Dict[str, Tuple[str, ...]] = {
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


def _select_finviz_metrics(
    result: Dict[str, Any], *, sections: Sequence[str], fields: Optional[str], detail: str
) -> Dict[str, Any]:
    """Name the metrics of a company page and keep those of the sections, or the ones listed in ``fields``."""
    metrics, names = _read_finviz_metrics(result["fundamentals"])
    missing: List[str] = []
    if fields is not None:
        asked = list(dict.fromkeys(field.strip() for field in fields.split(",") if field.strip()))
        wanted: List[str] = []
        for field in asked:
            found = [field] if field in metrics else names.get(field.lower(), [])
            wanted += found
            if not found:
                missing.append(field)
        if not wanted:
            return _finviz_error_payload(
                "fields must contain at least one available Finviz fundamental field.",
                code="finviz_fundamentals_fields_invalid",
                operation="finviz_fundamentals",
                details={"requested_fields": asked, "missing_fields": missing},
                valid_values={"fields": sorted(metrics)},
                remediation=(
                    "Choose a field from valid_values.fields, or omit fields and use --sections all to see every "
                    "available metric."
                ),
            )
    elif "all" in sections:
        wanted = list(metrics)
    else:
        wanted = [name for section in sections for name in FUNDAMENTAL_SECTIONS[section]]
        wanted = [name if name in metrics else f"raw_{name}" for name in wanted]

    shown = {name: metrics[name] for name in wanted if name in metrics}
    omitted = len(metrics) - len(shown)
    _add_finviz_large_number_formats(shown)
    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    out = {**result, "fundamentals": shown, "currency": "USD", "detail": detail_mode}
    _add_finviz_52w_quality_flags(shown, include_diagnostics=detail_mode == "full")
    if shown.get("data_quality_warnings"):
        out["trust"] = "degraded"
    units = _finviz_units(shown)
    if units:
        out["units"] = units
    _add_finviz_price_age(out, us_shares=True)
    if detail_mode == "full":
        out |= {"available_field_count": len(metrics), "omitted_field_count": omitted}
    if missing:
        out |= {"missing_fields": missing, "partial_failure": True}
        _append_finviz_warning(out, "Some requested fundamental fields were unavailable and were omitted.")
    return out


def finviz_fundamentals(
    symbol: str,
    sections: Sequence[str] = ("summary",),
    fields: Optional[str] = None,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """Get the metrics of a US company, such as P/E, EPS, market cap, 52-week range and analyst targets.

    ``sections`` are keys of FUNDAMENTAL_SECTIONS, or "all". ``fields`` picks single metrics instead, by the names of
    an answer or by Finviz's own labels, separated by commas.
    """

    def _run() -> Dict[str, Any]:
        ticker, error = _require_equity_symbol(symbol, tool_name="finviz_fundamentals")
        if error is not None:
            return error
        result = get_stock_fundamentals(ticker)
        if result.get("success"):
            result = _select_finviz_metrics(result, sections=sections, fields=fields, detail=detail)
        return _attach_finviz_symbol_identity(result, requested_symbol=symbol, finviz_ticker=ticker)

    return _run_logged_tool(
        "finviz_fundamentals", {"symbol": symbol, "sections": sections, "fields": fields, "detail": detail}, _run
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
