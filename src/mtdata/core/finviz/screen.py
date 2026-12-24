"""Finviz screener adapter and filter parsers."""

import difflib
import json
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Union,
)

from pydantic import Field

from mtdata.core.finviz.common import (
    _FINVIZ_USD_PRICE_CURRENCY,
    _add_finviz_price_age,
    _append_finviz_warning,
    _apply_finviz_pagination_contract,
    _build_tool_contract_meta,
    _coerce_finviz_offset,
    _compact_finviz_screen_row,
    _finviz_error_payload,
    _finviz_units_of_rows,
    _read_finviz_screen_row,
    _run_logged_tool,
)
from mtdata.services.finviz import screen_stocks
from mtdata.shared.output_contract import (
    build_pagination_meta,
    normalize_output_verbosity_detail,
)
from mtdata.shared.schema import DetailLiteral

_SCREEN_UNITS = {
    "price": "USD_per_share",
    "market_cap": "USD",
    "volume": "shares (provider delayed snapshot)",
}


# Our columns whose name is neither a label nor a code of Finviz, with its code for the order.
_ORDER_CODES = {
    "symbol": "ticker",
    "pe_ratio": "pe",
    "price_to_sales": "ps",
    "price_to_book": "pb",
    "price_to_cash": "pc",
    "price_to_free_cash_flow": "pfcf",
    "payout": "payoutratio",
    "eps_this_year_growth_pct": "epsyoy",
    "eps_next_year_growth_pct": "epsyoy1",
    "eps_past_5y_cagr_pct": "eps5years",
    "eps_next_5y_growth_pct": "estltgrowth",
    "sales_past_5y_cagr_pct": "sales5years",
    "eps_qoq_growth_pct": "epsqoq",
    "sales_qoq_growth_pct": "salesqoq",
    "short_float": "shortinterestshare",
    "short_ratio": "shortinterestratio",
    "earnings": "earningsdate",
    "return_on_invested_capital": "roi",
    "long_term_debt_to_equity": "ltdebteq",
    "debt_to_equity": "debteq",
    "profit_margin": "netmargin",
    "performance_ytd": "perfytd",
    "atr_14": "averagetruerange",
    "volatility_w_pct": "volatility1w",
    "volatility_m_pct": "volatility4w",
    "sma20_distance_pct": "sma20",
    "sma50_distance_pct": "sma50",
    "sma200_distance_pct": "sma200",
    "high_52w_distance_pct": "high52w",
    "low_52w_distance_pct": "low52w",
    "rsi_14": "rsi",
    "avg_volume": "averagevolume",
    "rel_volume": "relativevolume",
    "change_pct": "change",
    "change_from_open_pct": "changeopen",
    "gap_pct": "gap",
}


def _invalid_finviz_screen_filters_error(
    filters: Any,
    *,
    reason: Optional[str] = None,
    invalid_tokens: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if isinstance(filters, str):
        raw = filters.strip()
        if raw and not raw.startswith("{"):
            message = (
                "Invalid filters format. Received a string value, but screener "
                "expects a JSON object (dict) with filter names as keys, "
                "key=value or key:value pairs, or Finviz screener shorthand tokens "
                "like "
                "'cap_largeover,exch_nyse'. Examples: "
                "'country=USA,marketcap=mega', "
                "'country:USA,marketcap:mega', "
                "{'Exchange': 'NASDAQ', 'Sector': 'Technology'} or "
                "'{\"Exchange\": \"NASDAQ\", \"Sector\": \"Technology\"}'. "
                f"Got: {filters!r}"
            )
        else:
            message = (
                "Invalid filters format. Provide filters as key=value or key:value "
                "pairs, a JSON object (dict), or JSON string with filter names as keys "
                "and filter values as values. Example: 'country=USA,marketcap=mega', "
                "{'Exchange': 'NASDAQ', 'Sector': 'Technology'} or "
                "'{\"Exchange\": \"NASDAQ\", \"Sector\": \"Technology\"}'. "
                f"Got: {filters}"
            )
    else:
        message = (
            "Invalid filters format. Provide filters as key=value or key:value pairs, "
            "a JSON object (dict), or JSON string with filter names as keys and filter "
            "values as values. Example: 'country=USA,marketcap=mega', "
            "{'Exchange': 'NASDAQ', 'Sector': 'Technology'} or "
            "'{\"Exchange\": \"NASDAQ\", \"Sector\": \"Technology\"}'. "
            f"Got: {filters}"
        )
    if reason:
        message = f"{message} {reason}"
    details: Dict[str, Any] = {"received_type": type(filters).__name__}
    if invalid_tokens:
        details["invalid_tokens"] = list(invalid_tokens)
    examples = _finviz_screen_filter_name_examples()
    if examples:
        details["valid_filter_examples"] = examples
    payload = _finviz_error_payload(
        message,
        code="finviz_screen_filters_invalid",
        operation="finviz_screen",
        details=details,
    )
    payload["related_tools"] = ["screener"]
    payload["remediation"] = (
        "Run screener(list_filters=true, filter_name='<filter>') to inspect accepted "
        "values, or use shorthand tokens such as fa_pe_u20."
    )
    return payload


def _finviz_filter_dict() -> Dict[str, Any]:
    from finvizfinance.screener.base import filter_dict

    return filter_dict


def _finviz_screen_shorthand_token_map() -> Dict[str, tuple[str, str]]:
    reverse_filters: Dict[str, tuple[str, str]] = {}
    for filter_name, spec in _finviz_filter_dict().items():
        prefix = str(spec.get("prefix") or "").strip()
        for option_name, option_code in (spec.get("option") or {}).items():
            code = str(option_code or "").strip()
            if prefix and code:
                reverse_filters[f"{prefix}_{code}"] = (str(filter_name), str(option_name))
    return reverse_filters


def _finviz_screen_filter_name_examples(limit: int = 12) -> List[str]:
    return [str(name) for name in list(_finviz_filter_dict().keys())[: max(1, int(limit))]]


def _parse_finviz_screen_shorthand(raw: str) -> Optional[Dict[str, Any]]:
    reverse_filters = _finviz_screen_shorthand_token_map()
    filters: Dict[str, Any] = {}
    for token in [part.strip() for part in raw.split(",") if part.strip()]:
        match = reverse_filters.get(token)
        if match is None or (match[0] in filters and filters[match[0]] != match[1]):
            return None
        filters[match[0]] = match[1]
    return filters or None


def _unknown_finviz_screen_shorthand_tokens(raw: str) -> List[str]:
    reverse_filters = _finviz_screen_shorthand_token_map()
    tokens = [part.strip() for part in raw.split(",") if part.strip()]
    return [token for token in tokens if token not in reverse_filters]


def _compact_finviz_filter_token(value: Any, *, keep_sign: bool = False) -> str:
    text = str(value if value is not None else "").strip().lower()
    return "".join(
        ch for ch in text if ch.isalnum() or (keep_sign and ch in {"+", "-", ".", "<", ">"})
    )


def _find_finviz_label(name: str, codes: Dict[str, str], ours: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Return the label that Finviz has for a name: a label, its code or our word for it, however it is written."""
    labels = {code: label for label, code in codes.items()}
    known = {_compact_finviz_filter_token(ours_): labels[code] for ours_, code in (ours or {}).items()}
    known |= {_compact_finviz_filter_token(text): label for label, code in codes.items() for text in (code, label)}
    return known.get(_compact_finviz_filter_token(name))


def _unknown_finviz_name(parameter: str, name: str, message: str, codes: Dict[str, str], remediation: str) -> Dict[str, Any]:
    return _finviz_error_payload(
        message,
        code="finviz_invalid_parameter",
        operation="finviz_screen",
        details={parameter: name},
        valid_values={parameter: list(codes)},
        remediation=remediation,
    )


def _resolve_finviz_screen_order(order: str) -> tuple[str, bool, Optional[Dict[str, Any]]]:
    """Return the label to sort by and whether the smallest comes first, or an error with all labels."""
    from finvizfinance.constants import order_dict

    label = _find_finviz_label(order, order_dict, _ORDER_CODES)
    if label is not None:
        return label, not order.strip().startswith("-"), None
    return "", True, _unknown_finviz_name(
        "order",
        order,
        f"The screener cannot sort by {order!r}.",
        order_dict,
        "Choose a name from valid_values.order or a column of the answer, with a leading minus for the largest first, "
        "for example --order=-dividend_yield.",
    )


def _resolve_finviz_signal(signal: Optional[str]) -> tuple[str, Optional[Dict[str, Any]]]:
    """Return the label of a ready-made screen, or an error with all labels."""
    from finvizfinance.constants import signal_dict

    if not signal:
        return "", None
    label = _find_finviz_label(signal, signal_dict)
    if label is not None:
        return label, None
    return "", _unknown_finviz_name(
        "signal", signal, f"Finviz has no signal {signal!r}.", signal_dict, "Choose a name from valid_values.signal."
    )


def _resolve_finviz_filter_option(spec: Dict[str, Any], raw_value: str) -> Optional[str]:
    value_key = _compact_finviz_filter_token(raw_value, keep_sign=True)
    if not value_key:
        return None
    aliases: Dict[str, str] = {}
    for option_name, option_code in (spec.get("option") or {}).items():
        option_name_text = str(option_name)
        option_code_text = str(option_code)
        aliases[_compact_finviz_filter_token(option_name_text, keep_sign=True)] = option_name_text
        aliases[_compact_finviz_filter_token(option_code_text, keep_sign=True)] = option_name_text
        first_word = option_name_text.split(maxsplit=1)[0]
        if first_word.startswith(("+", "-")):
            aliases[_compact_finviz_filter_token(first_word, keep_sign=True)] = option_name_text

    if value_key in aliases:
        return aliases[value_key]
    if value_key.startswith("+"):
        return aliases.get(value_key[1:])
    return None


def _split_finviz_filter_operator_key(raw_key: str) -> tuple[str, Optional[str]]:
    key = str(raw_key or "").strip()
    compact_key = _compact_finviz_filter_token(key)
    for suffix, option_prefix in (
        ("under", "Under"),
        ("below", "Under"),
        ("over", "Over"),
        ("above", "Over"),
    ):
        marker = f"_{suffix}"
        if key.lower().endswith(marker):
            return key[: -len(marker)], option_prefix
        compact_marker = suffix
        if compact_key.endswith(compact_marker) and len(compact_key) > len(compact_marker):
            return compact_key[: -len(compact_marker)], option_prefix
    return key, None


def _parse_finviz_screen_key_value_filters(raw: str) -> Optional[Dict[str, Any]]:
    if "=" not in raw and ":" not in raw:
        return None

    filter_dict = _finviz_filter_dict()
    filter_names = {
        _compact_finviz_filter_token(name): str(name)
        for name in filter_dict
    }
    parsed: Dict[str, Any] = {}
    for token in [part.strip() for part in raw.split(",") if part.strip()]:
        if "=" in token:
            key_raw, value_raw = token.split("=", 1)
        elif ":" in token:
            key_raw, value_raw = token.split(":", 1)
        else:
            return None
        filter_name = filter_names.get(_compact_finviz_filter_token(key_raw))
        option_prefix = None
        if filter_name is None:
            base_key, option_prefix = _split_finviz_filter_operator_key(key_raw)
            filter_name = filter_names.get(_compact_finviz_filter_token(base_key))
        if filter_name is None:
            return None
        option_value = (
            f"{option_prefix} {value_raw}".strip()
            if option_prefix
            else value_raw
        )
        option_name = _resolve_finviz_filter_option(
            filter_dict[filter_name],
            option_value,
        )
        if option_name is None or (filter_name in parsed and parsed[filter_name] != option_name):
            return None
        parsed[filter_name] = option_name
    return parsed or None


def _normalize_finviz_screen_filter_dict(
    filters: Dict[str, Any],
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    filter_dict = _finviz_filter_dict()
    filter_names = {
        _compact_finviz_filter_token(name): str(name)
        for name in filter_dict
    }
    normalized: Dict[str, Any] = {}
    invalid_tokens: List[str] = []
    for key, value in filters.items():
        filter_name = filter_names.get(_compact_finviz_filter_token(key))
        if filter_name is None:
            invalid_tokens.append(str(key))
            continue
        option_name = _resolve_finviz_filter_option(filter_dict[filter_name], value)
        if option_name is None or (filter_name in normalized and normalized[filter_name] != option_name):
            invalid_tokens.append(f"{filter_name}={value}")
            continue
        normalized[filter_name] = option_name
    if invalid_tokens:
        return None, _invalid_finviz_screen_filters_error(
            filters,
            reason=(
                "Unknown or conflicting filter key or value. Use exact Finviz filter names, "
                "supported shorthand, or key=value aliases such as pe_under=15."
            ),
            invalid_tokens=invalid_tokens,
        )
    return normalized, None


def _unique_screen_options(pairs: list[tuple[str, Any]]) -> Dict[str, Any]:
    options: Dict[str, Any] = {}
    for key, value in pairs:
        if key in options and options[key] != value:
            raise ValueError("Conflicting filter options.")
        options[key] = value
    return options


def _resolve_finviz_screen_filters(filters: Any) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if filters is None:
        return None, None
    if isinstance(filters, dict):
        return _normalize_finviz_screen_filter_dict(filters)
    if not isinstance(filters, str):
        return None, _invalid_finviz_screen_filters_error(filters)

    raw = filters.strip()
    if not raw:
        return None, None
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw, object_pairs_hook=_unique_screen_options)
        except (ValueError, TypeError):
            return None, _invalid_finviz_screen_filters_error(filters)
        if not isinstance(parsed, dict):
            return None, _invalid_finviz_screen_filters_error(filters)
        return _normalize_finviz_screen_filter_dict(parsed)
    if "=" in raw or ":" in raw:
        parsed = _parse_finviz_screen_key_value_filters(raw)
        if parsed is not None:
            return parsed, None
        invalid_tokens = [part.strip() for part in raw.split(",") if part.strip()]
        return None, _invalid_finviz_screen_filters_error(
            filters,
            reason=(
                "Unsupported Finviz key=value filter or option. Use Finviz "
                "discrete filters such as beta_under=1, pe_under=15, "
                "country=USA, or native shorthand like cap_largeover."
            ),
            invalid_tokens=invalid_tokens,
        )
    if "_" in raw:
        parsed = _parse_finviz_screen_shorthand(raw)
        if parsed is not None:
            return parsed, None
        invalid_tokens = _unknown_finviz_screen_shorthand_tokens(raw)
        if invalid_tokens:
            return None, _invalid_finviz_screen_filters_error(
                filters,
                reason=(
                    "Unrecognized Finviz shorthand token(s): "
                    f"{', '.join(invalid_tokens)}."
                ),
                invalid_tokens=invalid_tokens,
            )
    return None, _invalid_finviz_screen_filters_error(filters)


def _finviz_filter_search_rank(
    *,
    display_name: str,
    prefix: str,
    options: List[Dict[str, Any]],
    query: str,
) -> tuple[Optional[int], List[Dict[str, Any]]]:
    name_l = display_name.strip().lower()
    prefix_l = prefix.strip().lower()
    matched = [
        option
        for option in options
        if query in str(option.get("value") or "").lower()
        or query in str(option.get("token") or "").lower()
    ]
    if name_l == query or (prefix_l and prefix_l == query):
        return 0, matched
    if name_l.startswith(query) or (prefix_l and prefix_l.startswith(query)):
        return 1, matched
    if query in name_l or (prefix_l and query in prefix_l):
        return 2, matched
    if matched:
        return 3, matched
    return None, []


def _screener_catalogue() -> Dict[str, Dict[str, Any]]:
    """The filters of the screener, and in the same form the values of its parameters order and signal."""
    from finvizfinance.constants import order_dict, signal_dict

    return {"order": {"option": order_dict}, "signal": {"option": signal_dict}, **_finviz_filter_dict()}


def finviz_filters_list(
    search: Optional[str] = None,
    filter_name: Optional[str] = None,
    limit: Annotated[int, Field(ge=1)] = 20,
    offset: Annotated[int, Field(ge=0)] = 0,
    value_limit: Annotated[Optional[int], Field(ge=1)] = None,
    value_offset: Annotated[int, Field(ge=0)] = 0,
    detail: DetailLiteral = "compact",  # type: ignore
) -> Dict[str, Any]:
    """List valid Finviz screener filters and accepted values."""
    filter_dict = _screener_catalogue()
    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    query = str(search or "").strip().lower()
    filter_query = str(filter_name or "").strip().lower()
    known_filters = {
        str(name).strip().lower(): (str(name), str(spec.get("prefix") or "").strip())
        for name, spec in filter_dict.items()
    }
    known_prefixes = {
        prefix.lower(): (name, prefix)
        for name, prefix in known_filters.values()
        if prefix
    }
    if filter_query and filter_query not in known_filters and filter_query not in known_prefixes:
        choices = list(known_filters) + list(known_prefixes)
        matches = difflib.get_close_matches(filter_query, choices, n=5, cutoff=0.45)
        suggestions = []
        for match in matches:
            display_name, prefix = known_filters.get(match) or known_prefixes[match]
            suggestion = {"filter": display_name, "prefix": prefix}
            if suggestion not in suggestions:
                suggestions.append(suggestion)
        return _finviz_error_payload(
            f"Unknown Finviz filter '{filter_name}'.",
            code="finviz_filters_list_filter_not_found",
            operation="finviz_filters_list",
            details={
                "filter_name": filter_name,
                "suggestions": suggestions,
                "hint": "Use search to discover filters or omit filter_name to list them.",
            },
        )
    ranked_rows: List[tuple[int, int, Dict[str, Any]]] = []
    for original_index, (display_name, spec) in enumerate(filter_dict.items()):
        prefix = str(spec.get("prefix") or "").strip()
        options = [
            {"value": str(option_name), "token": f"{prefix}_{option_code}" if prefix else option_code}
            for option_name, option_code in (spec.get("option") or {}).items()
            if str(option_name).strip()
        ]
        if filter_query and filter_query not in {
            str(display_name).strip().lower(),
            prefix.lower(),
        }:
            continue
        matched_values: List[Dict[str, Any]] = []
        rank: Optional[int] = None
        if query:
            rank, matched_values = _finviz_filter_search_rank(
                display_name=str(display_name),
                prefix=prefix,
                options=options,
                query=query,
            )
            if rank is None:
                continue
        kind = {"filter": display_name, "prefix": prefix} if prefix else {"parameter": display_name}
        row: Dict[str, Any] = {**kind, "value_count": len(options)}
        if detail_mode == "full" or filter_query:
            effective_value_limit = (
                value_limit
                if value_limit is not None
                else None if detail_mode == "full" else 20
            )
            value_start = max(0, int(value_offset))
            value_stop = (
                len(options)
                if effective_value_limit is None
                else value_start + int(effective_value_limit)
            )
            row["values"] = options[value_start:value_stop]
            row["value_pagination"] = build_pagination_meta(
                total=len(options),
                returned=len(row["values"]),
                offset=value_start,
                limit=(len(options) if effective_value_limit is None else effective_value_limit),
            )
        elif query and matched_values:
            row["matched_values"] = matched_values[:5]
        ranked_rows.append((rank if rank is not None else 0, original_index, row))
    ranked_rows.sort(key=lambda item: (item[0], item[1]))
    rows = [row for _rank, _index, row in ranked_rows]

    try:
        limit_value = max(1, int(limit or 20))
    except Exception:
        return {"error": "limit must be a positive integer."}
    offset_value = _coerce_finviz_offset(offset)
    limited_rows = rows[offset_value: offset_value + limit_value]
    out: Dict[str, Any] = {
        "success": True,
        "items": limited_rows,
        "row_key": "items",
        "count": len(limited_rows),
        "pagination": build_pagination_meta(
            total=len(rows),
            returned=len(limited_rows),
            offset=offset_value,
            limit=limit_value,
        ),
        "detail": detail_mode,
        "hint": (
            "Use screener filters as Filter=Value pairs or shorthand "
            "tokens such as cap_largeover; pass --filter-name or --detail full "
            "for accepted values."
        ),
    }
    if search not in (None, ""):
        out["search"] = search
    if filter_name not in (None, ""):
        out["filter_name"] = filter_name
    return out


def _screen_payload(result: Dict[str, Any], *, limit: int, detail: str) -> Dict[str, Any]:
    """Name the cells of the stocks and keep those that matter in the chosen view."""
    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    rows = [_read_finviz_screen_row(row) for row in result["stocks"]]
    if detail_mode != "full":
        rows = [_compact_finviz_screen_row(row, view=result["view"]) for row in rows]
    out = {key: value for key, value in result.items() if key != "stocks"}
    out |= {"items": rows, "row_key": "items", "count": len(rows)}
    if result["limit"] != limit:
        out["requested_limit"] = limit
        _append_finviz_warning(
            out, f"limit was capped from {limit} to {result['limit']} by the Finviz provider adapter."
        )
    _apply_finviz_pagination_contract(
        out, returned=len(rows), limit=result["limit"], page=result["page"], total=result["total"]
    )
    out["detail"] = detail_mode
    if rows:
        _add_finviz_price_age(out, us_shares=True)
    units = _finviz_units_of_rows(rows)
    shown = {key for row in rows for key, value in row.items() if value is not None}
    if "price" in shown:
        out["price_currency"] = _FINVIZ_USD_PRICE_CURRENCY
    for key, unit in _SCREEN_UNITS.items():
        if key in shown:
            units[key] = unit
    if units:
        out["units"] = units
    if "change_pct" in shown:
        out["change_pct_basis"] = "delayed_price_vs_previous_close"
    if detail_mode == "full":
        out["meta"] = _build_tool_contract_meta(tool="finviz_screen", request={})
    return out


def finviz_screen(
    filters: Optional[Union[str, Dict[str, Any]]] = None,
    signal: Optional[str] = None,
    order: str = "-marketcap",
    limit: Annotated[int, Field(ge=1)] = 20,
    page: Annotated[int, Field(ge=1)] = 1,
    view: Literal["overview", "valuation", "financial", "ownership", "performance", "technical"] = "overview",
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Screen US stocks. Internal adapter of the tool ``screener``.

    ``filters`` are a dictionary such as {"Exchange": "NASDAQ"}, the same as JSON, pairs such as "country=USA,pe_under=15",
    or Finviz's own tokens such as "cap_largeover,exch_nyse". ``signal`` is one of Finviz's ready-made screens, such as
    "Top Gainers". ``order`` is a label or code of Finviz or a column of the answer, with a leading minus for the largest
    first.
    """

    def _run() -> Dict[str, Any]:
        filters_dict, filter_error = _resolve_finviz_screen_filters(filters)
        if filter_error is not None:
            return filter_error
        signal_label, signal_error = _resolve_finviz_signal(signal)
        if signal_error is not None:
            return signal_error
        order_label, ascend, order_error = _resolve_finviz_screen_order(order)
        if order_error is not None:
            return order_error
        result = screen_stocks(
            filters=filters_dict,
            signal=signal_label,
            order=order_label,
            ascend=ascend,
            limit=limit,
            page=page,
            view=view,
        )
        if not result.get("success"):
            return result
        asked = {"signal": signal_label, "order": order} if signal_label else {"order": order}
        return _screen_payload({**result, **asked}, limit=limit, detail=detail)

    fields = {"limit": limit, "page": page, "view": view, "signal": signal, "order": order, "detail": detail}
    return _run_logged_tool("finviz_screen", fields, _run)
