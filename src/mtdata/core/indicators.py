import logging
import re
import textwrap
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import build_pagination_meta, normalize_output_detail

from ..shared.constants import DEFAULT_ROW_LIMIT
from ..shared.schema import (
    CategoryLiteral,
    DetailLiteral,
    IndicatorNameLiteral,
)
from ..utils.coercion import exact_integer
from ..utils.indicators import (
    RUNNING_TOTAL_NOTE,
    RUNNING_TOTALS,
    candle_indicator_limitation,
    example_columns,
    indicator_engine_provenance,
)
from ..utils.indicators import list_ta_indicators as _list_ta_indicators
from ..utils.utils import _table_from_rows
from ._mcp_instance import mcp

logger = logging.getLogger(__name__)

_HEADING = re.compile(r"([A-Z][\w /-]*):\s*$")
_DOC_PARAM_RE = re.compile(r"^[\-\*\u2022]?\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:\s*(.+)$")
_TRADING_STYLES = {"intraday", "swing", "position"}
_DEFAULT_INDICATOR_ORDER = (
    "rsi",
    "macd",
    "atr",
    "ema",
    "sma",
    "bbands",
    "adx",
    "stoch",
    "vwap",
    "obv",
    "ichimoku",
    "cci",
)
_DEFAULT_INDICATOR_RANK = {
    name: index for index, name in enumerate(_DEFAULT_INDICATOR_ORDER)
}


def _backend_calculation_reference(name: str) -> str:
    from importlib import metadata as importlib_metadata

    version = None
    try:
        version = importlib_metadata.version("pandas-ta-classic")
    except importlib_metadata.PackageNotFoundError:
        version = None
    return f"See the documentation of pandas-ta-classic{f' {version}' if version else ''} for {name}."


_CATEGORY_TRADING_CONTEXT: Dict[str, Dict[str, Any]] = {
    "momentum": {
        "common_use": "momentum, reversal, and divergence checks",
        "pairs_well_with": ["trend", "volume", "support_resistance"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "overlap": {
        "common_use": "trend direction, dynamic support/resistance, and pullback context",
        "pairs_well_with": ["momentum", "atr", "volume"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "trend": {
        "common_use": "trend strength, trend-following filters, and regime confirmation",
        "pairs_well_with": ["moving_average", "momentum", "atr"],
        "trading_styles": ["swing", "position", "intraday"],
    },
    "volatility": {
        "common_use": "range expansion, stop distance, and breakout compression checks",
        "pairs_well_with": ["trend", "support_resistance", "volume"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "volume": {
        "common_use": "participation, accumulation/distribution, and move confirmation",
        "pairs_well_with": ["price_action", "momentum", "volatility"],
        "trading_styles": ["intraday", "swing"],
    },
    "statistics": {
        "common_use": "normalization, mean reversion, and outlier checks",
        "pairs_well_with": ["volatility", "trend"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "performance": {
        "common_use": "return and drawdown context for research workflows",
        "pairs_well_with": ["strategy_backtest", "risk"],
        "trading_styles": ["swing", "position"],
    },
    "candles": {
        "common_use": "price-action pattern context and candle-shape transforms",
        "pairs_well_with": ["support_resistance", "volume", "trend"],
        "trading_styles": ["intraday", "swing"],
    },
    "cycles": {
        "common_use": "cycle phase and turning-point research",
        "pairs_well_with": ["momentum", "trend"],
        "trading_styles": ["swing", "position"],
    },
}
_INDICATOR_TRADING_CONTEXT: Dict[str, Dict[str, Any]] = {
    "rsi": {
        "common_use": "overbought/oversold, momentum reversal, and divergence checks",
        "typical_parameters": "rsi(14); 70/30 bands are common, 80/20 is stricter",
        "pairs_well_with": ["macd", "atr", "support_resistance"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "macd": {
        "common_use": "trend-momentum shifts and pullback continuation confirmation",
        "typical_parameters": "macd(12,26,9) is the standard baseline",
        "pairs_well_with": ["ema", "rsi", "volume"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "bbands": {
        "common_use": "volatility contraction/expansion and mean-reversion context",
        "typical_parameters": "bbands(20,2); wider bands reduce false touches",
        "pairs_well_with": ["rsi", "atr", "volume"],
        "trading_styles": ["intraday", "swing"],
    },
    "atr": {
        "common_use": "stop distance, range expansion, and volatility-normalized sizing",
        "typical_parameters": "atr(14) is the standard baseline",
        "pairs_well_with": ["trend", "support_resistance", "barrier_tools"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "adx": {
        "common_use": "trend-strength filter before applying trend-following entries",
        "typical_parameters": "adx(14); readings above 20-25 often mark stronger trend",
        "pairs_well_with": ["ema", "macd", "atr"],
        "trading_styles": ["swing", "position", "intraday"],
    },
    "ema": {
        "common_use": "trend direction, pullback zones, and fast/slow cross context",
        "typical_parameters": "ema(20), ema(50), ema(200) are common baselines",
        "pairs_well_with": ["macd", "atr", "rsi"],
        "trading_styles": ["intraday", "swing", "position"],
    },
    "sma": {
        "common_use": "higher-timeframe trend and widely watched support/resistance",
        "typical_parameters": "sma(20), sma(50), sma(200) are common baselines",
        "pairs_well_with": ["rsi", "atr", "volume"],
        "trading_styles": ["swing", "position"],
    },
    "stoch": {
        "common_use": "range-bound momentum reversals and short-term exhaustion",
        "typical_parameters": "stoch(14,3,3) is a common baseline",
        "pairs_well_with": ["bbands", "support_resistance", "atr"],
        "trading_styles": ["intraday", "swing"],
    },
    "supertrend": {
        "common_use": "trend-following bias and trailing-stop context",
        "typical_parameters": "supertrend(7,3) is a common starting point",
        "pairs_well_with": ["atr", "adx", "ema"],
        "trading_styles": ["intraday", "swing"],
    },
    "vwap": {
        "common_use": "intraday fair-value reference and institutional participation context",
        "typical_parameters": "daily VWAP; reset at the configured broker-server day boundary",
        "pairs_well_with": ["volume", "rsi", "price_action"],
        "trading_styles": ["intraday"],
    },
    "obv": {
        "common_use": "volume confirmation and accumulation/distribution divergence",
        "typical_parameters": "use default OBV and compare slope/divergence to price",
        "pairs_well_with": ["macd", "support_resistance", "trend"],
        "trading_styles": ["swing", "position", "intraday"],
    },
}
_RELATED_INDICATORS: Dict[str, List[str]] = {
    "rsi": ["stochrsi", "tsi", "mfi"],
    "macd": ["ppo", "ema", "adx"],
    "bbands": ["kc", "donchian", "atr"],
    "atr": ["natr", "bbands", "kc"],
    "adx": ["aroon", "chop", "vortex"],
    "ema": ["sma", "hma", "macd"],
    "sma": ["ema", "wma", "vwma"],
    "stoch": ["stochrsi", "rsi", "willr"],
    "supertrend": ["atr", "adx", "ema"],
    "vwap": ["vwma", "obv", "pvt"],
    "obv": ["pvt", "ad", "mfi"],
}


def _doc_sections(text: str) -> Dict[str, str]:
    """Split a docstring at its headings, which are lines such as "Sources:" that are not indented."""
    sections: Dict[str, List[str]] = {"overview": []}
    current = sections["overview"]
    for line in text.splitlines():
        if heading := _HEADING.match(line):
            current = sections.setdefault(heading.group(1).lower(), [])
        else:
            current.append(line)
    return {name: textwrap.dedent("\n".join(lines)).strip() for name, lines in sections.items()}


def _parse_parameter_docs(lines: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    current_param: Optional[str] = None
    for line in lines or []:
        text = str(line or "").strip()
        if not text:
            continue
        match = _DOC_PARAM_RE.match(text)
        if match:
            pname = str(match.group(1)).strip()
            pdesc = str(match.group(2)).strip()
            if not pname or not pdesc:
                current_param = None
                continue
            if pname in out:
                out[pname] = f"{out[pname]} {pdesc}".strip()
            else:
                out[pname] = pdesc
            current_param = pname
            continue
        if current_param:
            out[current_param] = f"{out[current_param]} {text}".strip()
            continue
        current_param = None
    return out


def _flowing(text: str) -> str:
    """Undo the line breaks inside of paragraphs."""
    return "\n".join(" ".join(part.split()) for part in re.split(r"\n\s*\n", text) if part.strip())


def _title(description: str) -> str:
    return description.partition("\n")[0].strip()


def _in_short(description: str) -> str:
    """The title of an indicator, and the first sentence about it."""
    sentence = re.split(r"(?<=[.!?])\s", description.partition("\n")[2], maxsplit=1)[0]
    text = f"{_title(description)}: {sentence}" if sentence else _title(description)
    return textwrap.shorten(text, 300, placeholder="...")


def _indicator_trading_context(item: Dict[str, Any]) -> Dict[str, Any]:
    name = str(item.get("name") or "").strip().lower()
    category = str(item.get("category") or "").strip().lower()
    context = dict(_CATEGORY_TRADING_CONTEXT.get(category, {}))
    if context:
        context["trading_styles_basis"] = "category_heuristic"
        context["trading_styles_note"] = (
            "Broad workflow tag inherited from the indicator category; it is not "
            "an indicator-specific recommendation or performance claim."
        )
    indicator_context = _INDICATOR_TRADING_CONTEXT.get(name)
    if indicator_context:
        context.update(indicator_context)
        context["trading_styles_basis"] = "curated_indicator"
        context["trading_styles_note"] = (
            "Indicator-specific workflow tag curated for catalog discovery; validate "
            "parameters and performance on the intended timeframe."
        )
    return context


def _matches_trading_style(item: Dict[str, Any], style: str) -> bool:
    normalized = str(style or "").strip().lower()
    if not normalized:
        return True
    context = _indicator_trading_context(item)
    return normalized in {str(x).strip().lower() for x in context.get("trading_styles", [])}


def _default_indicator_sort_key(item: Dict[str, Any]) -> tuple[int, int, str, str]:
    """Put broadly used indicators ahead of the alphabetical catalog."""
    name = str(item.get("name") or "").strip().lower()
    rank = _DEFAULT_INDICATOR_RANK.get(name)
    if rank is not None:
        return 0, rank, "", name
    return 1, len(_DEFAULT_INDICATOR_ORDER), str(item.get("category") or ""), name


def _compact_indicator_spec_is_parser_valid(spec: str) -> bool:
    text = str(spec or "").strip()
    match = re.fullmatch(r"([A-Za-z0-9_]+)(?:\((.*)\))?", text)
    if not match:
        return False
    params_blob = match.group(2)
    if params_blob is None or not params_blob.strip():
        return True
    for raw_part in params_blob.split(","):
        part = raw_part.strip()
        if not part:
            continue
        value_text = part.split("=", 1)[-1].strip()
        try:
            float(value_text)
        except (TypeError, ValueError):
            return False
    return True


_PERIOD_PARAM_NAMES = {
    "length",
    "period",
    "timeperiod",
    "n",
    "fast",
    "slow",
    "signal",
}
_INDICATOR_PERIOD_FALLBACKS = {
    "cmo": 14,
}


def _indicator_preferred_spec(name: str, params: List[Dict[str, Any]], context: Dict[str, Any]) -> str:
    lname = str(name or "").strip().lower()
    if lname == "vwap":
        return "vwap"
    if lname == "cdl_pattern":
        return "cdl_pattern"
    period_defaults: Dict[str, Any] = {}
    non_period_defaults: List[Any] = []
    for raw in params or []:
        if not isinstance(raw, dict):
            continue
        default = raw.get("default")
        if isinstance(default, bool) or default is None:
            continue
        if not isinstance(default, (int, float)):
            continue
        param_name = str(raw.get("name") or "").strip().lower()
        if param_name in _PERIOD_PARAM_NAMES:
            period_defaults[param_name] = default
        else:
            non_period_defaults.append(default)
    typical = str(context.get("typical_parameters") or "")
    match = re.search(rf"\b{re.escape(lname)}\([^)]*\)", typical, flags=re.IGNORECASE)
    if match:
        spec = match.group(0).lower()
        numbers = [
            float(part.strip())
            for part in (match.group(0).split("(", 1)[-1].rstrip(")").split(","))
            if part.strip()
            and re.fullmatch(r"-?\d+(?:\.\d+)?", part.strip())
        ]
        first_number = numbers[0] if numbers else None
        uses_non_period_default = (
            first_number is not None
            and any(abs(float(first_number) - float(value)) < 1e-12 for value in non_period_defaults)
            and not any(abs(float(first_number) - float(value)) < 1e-12 for value in period_defaults.values())
        )
        if _compact_indicator_spec_is_parser_valid(spec) and not uses_non_period_default:
            return spec
    if period_defaults:
        key, value = next(iter(period_defaults.items()))
        # A period inferred from a later parameter must not bind to a
        # different input (e.g. KST's signal would otherwise set roc1).
        first = params[0].get("name") if isinstance(params[0], dict) else None
        argument = str(value) if key == first else f"{key}={value}"
        spec = f"{lname}({argument})"
        if _compact_indicator_spec_is_parser_valid(spec):
            return spec
    fallback = _INDICATOR_PERIOD_FALLBACKS.get(lname)
    if fallback is not None:
        spec = f"{lname}({fallback})"
        if _compact_indicator_spec_is_parser_valid(spec):
            return spec
    return lname


def _suggest_indicator_catalog_name(name: Any, items: List[Dict[str, Any]]) -> Optional[str]:
    requested = str(name or "").strip().lower()
    if not requested:
        return None
    catalog = {
        str(item.get("name") or "").strip()
        for item in items
        if str(item.get("name") or "").strip()
    }
    catalog_lookup = {value.lower(): value for value in catalog}
    match = re.fullmatch(r"([a-z][a-z0-9_]*)[_\-]([0-9]{1,3})", requested)
    if not match:
        return None
    return catalog_lookup.get(match.group(1))


def _indicator_usage_metadata(
    name: str,
    params: List[Dict[str, Any]],
    context: Dict[str, Any],
) -> Dict[str, Any]:
    lname = str(name or "").strip().lower()
    if limitation := candle_indicator_limitation(lname):
        return {"compact_spec": None, "cli_supported": False, "note": limitation}
    if lname == "cdl_pattern":
        return {
            "compact_spec": None,
            "cli_supported": False,
            "note": (
                "cdl_pattern is not callable via compact CLI because pattern names "
                "are non-numeric. Use patterns_detect(mode='candlestick') to scan "
                "named candlesticks."
            ),
            "alternative": {
                "tool": "patterns_detect",
                "example": 'patterns_detect(symbol="EURUSD", mode="candlestick")',
            },
        }
    spec = _indicator_preferred_spec(name, params, context)
    usage = {"compact_spec": spec, "columns": list(example_columns(spec))}
    if lname in RUNNING_TOTALS:
        usage["note"] = f"Values are {RUNNING_TOTAL_NOTE}"
    elif lname == "hvol":
        usage["note"] = "For daily bars. Others need the bars per year as well, such as hvol(20,6240) for H1 bars of forex."
    return usage


def _build_indicator_documentation(target: Dict[str, Any]) -> Dict[str, Any]:
    sections = _doc_sections(str(target.get("description") or ""))
    texts = _parse_parameter_docs(sections.get("args", sections.get("parameters", "")).splitlines())
    parameters = []
    for raw in target.get("params") or []:
        parameter = dict(raw)
        if (text := texts.get(parameter["name"])) and not parameter.get("description"):
            # The default stands beside it.
            text = re.sub(r"\s*\bDefault:.*$", "", text) if "default" in parameter else text
            parameter["description"] = text
        parameters.append(parameter)
    sources = [re.sub(r"^[-*\u2022]\s*", "", line.strip()) for line in sections.get("sources", "").splitlines()]
    return {
        "description": _flowing(sections["overview"]),
        "calculation": sections.get("calculation") or _backend_calculation_reference(str(target.get("name") or "")),
        "parameters": parameters,
        "interpretation": sections.get("interpretation"),
        "sources": [source for source in sources if source],
    }


def _indicator_search_rank(item: Dict[str, Any], query: str) -> tuple[int, str] | None:
    q = str(query or "").strip().lower()
    if not q:
        return None

    name = str(item.get("name") or "").strip().lower()
    category = str(item.get("category") or "").strip().lower()

    if name == q:
        return (0, name)
    if name.startswith(q):
        return (1, name)
    if q in name:
        return (2, name)
    if category == q:
        return (3, name)
    if category.startswith(q):
        return (4, name)
    if q in category:
        return (5, name)
    return (6, name) if q in _title(str(item.get("description") or "")).lower() else None


def _format_indicator_param_summary(params: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for raw in params or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        if "default" in raw:
            parts.append(f"{name}={raw.get('default')}")
        else:
            parts.append(name)
        if len(parts) >= 4:
            break
    return ",".join(parts)


def _describe_indicator_params(
    params: List[Dict[str, Any]],
    *,
    include_descriptions: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for raw in params or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        row: Dict[str, Any] = {"name": name}
        if "default" in raw:
            row["default"] = raw.get("default")
        if include_descriptions and raw.get("description") not in (None, ""):
            row["description"] = raw.get("description")
        rows.append(row)
    return rows


def _indicator_catalog() -> List[Dict[str, Any]]:
    """Use the same named records and parameter counts for listing and lookup."""
    items = []
    for row in _list_ta_indicators():
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.strip():
            continue
        category = row.get("category")
        params = row.get("params")
        items.append({
            **row,
            "name": name.strip(),
            "category": category.strip() if isinstance(category, str) else "",
            "description": row.get("description") if isinstance(row.get("description"), str) else "",
            "params": [
                {**param, "name": param["name"].strip()}
                for param in params if isinstance(param, dict)
                and isinstance(param.get("name"), str) and param["name"].strip()
            ] if isinstance(params, list) else [],
        })
    return items


def _normalize_indicator_list_limit(limit: Any) -> tuple[Optional[int], Optional[str]]:
    if limit is None:
        return None, None
    try:
        limit_value = exact_integer(limit)
    except (TypeError, ValueError, OverflowError):
        return None, f"Invalid limit: {limit}. Must be an integer >= 1."
    if limit_value <= 0:
        return None, f"Invalid limit: {limit_value}. Must be >= 1."
    return limit_value, None


@mcp.tool()
def indicators_list(  # noqa: C901
    search_term: Optional[str] = None,
    category: Optional[CategoryLiteral] = None,
    trading_style: Optional[Literal["intraday", "swing", "position"]] = None,
    limit: Annotated[int, Field(ge=1)] = DEFAULT_ROW_LIMIT,
    offset: Annotated[int, Field(ge=0)] = 0,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:  # type: ignore
    """List indicators as a tabular result with optional search, category, and detail filters.

    Parameters: search_term?, category?, trading_style?, limit?, offset?, detail?
    """
    def _run() -> Dict[str, Any]:  # noqa: C901
        try:
            detail_mode = normalize_output_detail(detail, default="compact")
            detailed = detail_mode == "full"
            items = _indicator_catalog()
            q = str(search_term or "").strip().lower()
            search_active = bool(q)
            if search_active:
                ranked = []
                for it in items:
                    rank = _indicator_search_rank(it, q)
                    if rank is not None:
                        ranked.append((rank, it))
                items = [it for _rank, it in sorted(ranked, key=lambda pair: pair[0])]
            cat_q = str(category or "").strip().lower()
            if cat_q:
                items = [it for it in items if (it.get('category') or '').lower() == cat_q]
            style_q = str(trading_style or "").strip().lower()
            if style_q and style_q not in _TRADING_STYLES:
                return {"error": f"Invalid trading_style: {trading_style}. Use intraday, swing, or position."}
            if style_q:
                items = [it for it in items if _matches_trading_style(it, style_q)]
            style_basis_counts: Dict[str, int] = {}
            if style_q:
                for item in items:
                    basis = str(
                        _indicator_trading_context(item).get("trading_styles_basis")
                        or "unknown"
                    )
                    style_basis_counts[basis] = style_basis_counts.get(basis, 0) + 1
            if not search_active and not cat_q and not style_q:
                items.sort(key=_default_indicator_sort_key)
            elif not search_active:
                items.sort(key=lambda x: (x.get('category') or '', x.get('name') or ''))
            total_matches = len(items)
            limit_value, limit_error = _normalize_indicator_list_limit(limit)
            if limit_error:
                return {"error": limit_error}
            try:
                offset_value = exact_integer(offset)
            except Exception:
                return {"error": f"Invalid offset: {offset}. Must be a non-negative integer."}
            if offset_value < 0:
                return {"error": f"Invalid offset: {offset_value}. Must be >= 0."}
            if offset_value:
                items = items[offset_value:]
            if limit_value is not None:
                items = items[:limit_value]
            if detailed:
                rows = []
                for it in items:
                    docs = _build_indicator_documentation(it)
                    params = docs["parameters"]
                    rows.append(
                        [
                            it.get("name", ""),
                            it.get("category", ""),
                            _title(docs["description"]),
                            len(params),
                            params,
                            _indicator_trading_context(it),
                            docs["description"],
                        ]
                    )
                result = _table_from_rows(
                    [
                        "name",
                        "category",
                        "summary",
                        "params_count",
                        "params",
                        "trading_context",
                        "description",
                    ],
                    rows,
                )
            elif detail_mode == "standard":
                include_use = bool(search_active or style_q)
                headers = ["name", "category", "description", "params_count", "params"]
                if include_use:
                    headers.append("use")
                rows = []
                for it in items:
                    row = [
                        it.get('name',''),
                        it.get('category',''),
                        _title(it["description"]),
                        len(it.get("params") or []),
                        _format_indicator_param_summary(it.get("params") or []),
                    ]
                    if include_use:
                        row.append(_indicator_trading_context(it).get("common_use", ""))
                    rows.append(row)
                result = _table_from_rows(headers, rows)
            elif detail_mode == "summary":
                result = _table_from_rows(
                    ["name", "category", "description", "params_count"],
                    [
                        [
                            it.get("name", ""),
                            it.get("category", ""),
                            _title(it["description"]),
                            len(it.get("params") or []),
                        ]
                        for it in items
                    ],
                )
            else:
                result = _table_from_rows(
                    ["name", "category", "params_count"],
                    [
                        [
                            it.get("name", ""),
                            it.get("category", ""),
                            len(it.get("params") or []),
                        ]
                        for it in items
                    ],
                )
            result["detail"] = detail_mode
            limitations = {
                item["name"]: note for item in items
                if (note := candle_indicator_limitation(item["name"]))
            }
            if limitations:
                result["candle_feature_limitations"] = limitations
            if style_q:
                result["trading_style"] = style_q
                heuristic_matches = int(
                    style_basis_counts.get("category_heuristic", 0)
                )
                result["trading_style_filter"] = {
                    "requested": style_q,
                    "semantics": "broad_workflow_tag_not_performance_recommendation",
                    "curated_indicator_matches": int(
                        style_basis_counts.get("curated_indicator", 0)
                    ),
                    "category_heuristic_matches": heuristic_matches,
                    "unknown_basis_matches": int(style_basis_counts.get("unknown", 0)),
                }
                if heuristic_matches:
                    result["warnings"] = [
                        f"{heuristic_matches} match(es) inherit the {style_q} tag from "
                        "a broad indicator category. Inspect trading_context and the "
                        "indicator description before treating the tag as suitable."
                    ]
            more_available = max(0, total_matches - offset_value - len(items))
            result["pagination"] = build_pagination_meta(
                total=total_matches,
                returned=len(items),
                offset=offset_value,
                limit=limit_value,
            )
            if more_available > 0:
                result["search_hint"] = "search_term finds names, titles and categories, such as average or volatility."
            return result
        except Exception as exc:
            return {"error": f"Error listing indicators: {exc}"}

    return run_logged_operation(
        logger,
        operation="indicators_list",
        search_term=search_term,
        category=category,
        trading_style=trading_style,
        limit=limit,
        offset=offset,
        detail=detail,
        func=_run,
    )


# Note: category annotation is set at definition time above to be captured in the MCP schema

@mcp.tool()
def indicators_describe(
    name: IndicatorNameLiteral,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:  # type: ignore
    """Return indicator information with compact, standard, or full detail.

    Parameters: name, detail
    """
    def _run() -> Dict[str, Any]:
        try:
            detail_mode = normalize_output_detail(detail, default="compact")
            items = _indicator_catalog()
            target = next(
                (
                    it
                    for it in items
                    if it["name"].lower() == str(name).strip().lower()
                ),
                None,
            )
            if not target:
                suggested = _suggest_indicator_catalog_name(name, items)
                details: Dict[str, Any] = {"name": str(name)}
                if suggested:
                    details["suggested_name"] = suggested
                error = f"Indicator '{name}' not found"
                if suggested:
                    error = (
                        f"Indicator '{name}' not found. "
                        f"'{name}' looks like a fetch spec or output column; "
                        f"describe '{suggested}' instead."
                    )
                return build_error_payload(
                    error,
                    code="indicator_not_found",
                    operation="indicators_describe",
                    details=details,
                )
            indicator = dict(target)
            docs = _build_indicator_documentation(indicator)
            description = docs["description"]
            params = docs["parameters"]
            trading_context = _indicator_trading_context(indicator)
            usage = _indicator_usage_metadata(str(indicator.get("name") or name), params, trading_context)
            interpretation = docs["interpretation"]
            see_also = _RELATED_INDICATORS.get(str(indicator.get("name") or "").strip().lower(), [])
            compact_indicator: Dict[str, Any] = {
                "name": indicator.get("name"),
                "category": indicator.get("category"),
                "description": _in_short(description),
                "params": _describe_indicator_params(
                    params,
                    include_descriptions=False,
                ),
            }
            if trading_context:
                compact_indicator["trading_context"] = trading_context
            compact_indicator["usage"] = usage
            if interpretation:
                compact_indicator["interpretation"] = interpretation
            if see_also:
                compact_indicator["see_also"] = see_also
            if detail_mode in {"compact", "summary"}:
                return {
                    "success": True,
                    "detail": detail_mode,
                    "indicator": compact_indicator,
                }

            standard_indicator = dict(compact_indicator)
            standard_indicator["description"] = description
            standard_indicator["params"] = _describe_indicator_params(
                params,
                include_descriptions=True,
            )
            if detail_mode == "standard":
                return {
                    "success": True,
                    "detail": detail_mode,
                    "indicator": standard_indicator,
                }

            indicator["description"] = description
            indicator["params"] = params
            if trading_context:
                indicator["trading_context"] = trading_context
            indicator["usage"] = usage
            if interpretation:
                indicator["interpretation"] = interpretation
            if see_also:
                indicator["see_also"] = see_also
            indicator["documentation"] = {"calculation": docs["calculation"], "sources": docs["sources"]}
            return {
                "success": True,
                "detail": "full",
                "indicator": indicator,
                "indicator_engine": indicator_engine_provenance(),
            }
        except Exception as exc:
            return {"error": f"Error getting indicator details: {exc}"}

    return run_logged_operation(
        logger,
        operation="indicators_describe",
        name=name,
        detail=detail,
        func=_run,
    )


