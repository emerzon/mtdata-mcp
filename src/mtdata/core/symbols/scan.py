"""The tools market_scan and symbols_top_markets: which symbols to look at, and what their answers say.

analytics/market_scan.py reads, filters and ranks the symbols.
"""

import logging
import math
import re
from collections import Counter
from dataclasses import replace
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
)

from pydantic import Field

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import (
    build_pagination_meta,
    normalize_output_verbosity_detail,
)
from mtdata.shared.runtime_metadata import attach_mt5_source, run_mt5_logged_operation
from mtdata.shared.symbol_catalog import (
    _case_insensitive_sort_key,
    _invalid_symbol_category_error,
    _normalize_group_path_query,
    _normalize_symbol_category_filter,
    _symbol_category,
    market_watch_visibility,
    symbol_suggestions,
)
from mtdata.shared.symbol_catalog import _extract_group_path as _extract_group_path_util

from ...analytics.market_scan import (
    LIMITS,
    RANKINGS,
    USUAL_BARS,
    Board,
    Reading,
    ScanPlan,
    ScanRun,
    rank_symbols,
    scan_symbols,
)
from ...shared.constants import MAX_HISTORY_BARS
from ...shared.schema import (
    DetailLiteral,
    SymbolsText,
    TimeframeLiteral,
)
from ...shared.symbols import _alnum_upper
from ...utils.coercion import round_significant
from ...utils.freshness import QUOTE_STALE_SECONDS, closed_session_context
from ...utils.market_metadata import TICK_VOLUME_SEMANTICS, TICK_VOLUME_UNIT
from ...utils.mt5 import (
    MT5ConnectionError,
    MT5TimestampConfigurationError,
    _symbol_visibility_snapshot_guard,
    account_currency_from_gateway,
    broker_now_epoch,
    ensure_mt5_connection_or_raise,
    mt5,
)
from ...utils.mt5_enums import allowed_direction
from ...utils.time import (
    bar_close_epoch,
    format_epoch_utc,
    format_observation_utc,
    parse_iso_utc,
)
from .._mcp_instance import mcp
from ..mt5_gateway import create_mt5_gateway

logger = logging.getLogger("mtdata.core.symbols")

RankBy = Literal[
    "abs_price_change_pct", "abs_price_change", "price_change_pct", "price_change", "move_vs_usual",
    "abs_live_price_change_pct", "abs_live_price_change", "live_price_change_pct", "live_price_change",
    "gap_pct", "tick_volume", "rsi", "spread_pct", "spread",
]

_MAX_CANDIDATES = 250
_DEFAULT_BUDGET_SECONDS = 30.0
_MOST_NAMES = 10  # that are listed for one reason


def _takes_orders(symbol: Any) -> bool:
    """Whether the broker allows orders in a symbol. Named symbols are scanned even if positions can only be closed."""
    return allowed_direction(mt5, getattr(symbol, "trade_mode", None)) not in (None, "none")


def _can_be_opened(symbol: Any) -> bool:
    return allowed_direction(mt5, getattr(symbol, "trade_mode", None)) in ("both", "long", "short")


def _parse_market_scan_symbols(symbols: Optional[str]) -> List[str]:
    text = str(symbols or "").replace(";", ",").replace("\n", ",")
    parsed: List[str] = []
    seen: set[str] = set()
    for chunk in text.split(","):
        name = chunk.strip()
        if not name:
            continue
        if name in seen:
            continue
        seen.add(name)
        parsed.append(name)
    return parsed


def _market_scan_group_matches_query(group_path: str, requested: str) -> bool:
    group_normalized = _normalize_group_path_query(group_path).casefold()
    requested_normalized = _normalize_group_path_query(requested).casefold()
    group_compact = re.sub(r"[^a-z0-9]+", "", group_normalized)
    requested_compact = re.sub(r"[^a-z0-9]+", "", requested_normalized)
    if requested_normalized == group_normalized or requested_compact == group_compact:
        return True

    def _tokens(value: str) -> set[str]:
        result: set[str] = set()
        for token in re.split(r"[^a-z0-9]+", value):
            if not token:
                continue
            if token.endswith("ies") and len(token) > 3:
                token = token[:-3] + "y"
            elif token.endswith("s") and len(token) > 1:
                token = token[:-1]
            result.add(token)
        return result

    group_tokens = _tokens(group_normalized)
    requested_tokens = _tokens(requested_normalized)
    generic_tokens = {"stock", "cfd", "market", "instrument", "symbol"}
    informative_tokens = requested_tokens - generic_tokens
    if not informative_tokens:
        return False
    return informative_tokens.issubset(group_tokens)


def _resolve_market_scan_group_path(
    all_symbols: List[Any],
    group: str,
) -> tuple[List[str], Optional[str]]:
    requested = str(group or "").strip()
    if not requested:
        return [], "group must not be empty."

    groups: Dict[str, str] = {}
    for symbol in all_symbols:
        group_path = str(_extract_group_path_util(symbol) or "").strip()
        if not group_path:
            continue
        groups.setdefault(_normalize_group_path_query(group_path).lower(), group_path)

    requested_lower = _normalize_group_path_query(requested).lower()
    exact = groups.get(requested_lower)
    if exact is not None:
        return [exact], None

    partial_matches = sorted(
        (
            value for value in groups.values()
            if _market_scan_group_matches_query(value, requested_lower)
        ),
        key=_case_insensitive_sort_key,
    )
    if len(partial_matches) == 1:
        return [partial_matches[0]], None
    if partial_matches:
        return partial_matches, None
    available = sorted(groups.values(), key=_case_insensitive_sort_key)
    if available:
        preview = ", ".join(available[:5])
        suffix = ", ..." if len(available) > 5 else ""
        return [], f"No symbol group matched '{requested}'. Available groups: {preview}{suffix}"
    return [], f"No symbol group matched '{requested}'."


def _select_market_scan_symbols(
    all_symbols: List[Any],
    *,
    symbols: Optional[str] = None,
    group: Optional[str],
    universe: str,
) -> tuple[List[Any], Dict[str, Any], Optional[str]]:
    requested_names = _parse_market_scan_symbols(symbols)
    selection_meta: Dict[str, Any] = {}
    if requested_names:
        selection_meta["symbols_input"] = list(requested_names)
    if requested_names and group:
        return [], selection_meta, "Provide either symbols or group, not both."

    if requested_names:
        # Resolve identity against the full catalog before checking eligibility:
        # a disabled exact match must never redirect to another instrument.
        by_name: Dict[str, Any] = {}
        by_case: Dict[str, List[str]] = {}
        by_compact: Dict[str, List[str]] = {}
        for symbol in all_symbols:
            name = str(getattr(symbol, "name", "") or "").strip()
            if not name or name in by_name:
                continue
            by_name[name] = symbol
            by_case.setdefault(name.casefold(), []).append(name)
            compact_name = _alnum_upper(name)
            if compact_name:
                by_compact.setdefault(compact_name, []).append(name)
        selected: List[Any] = []
        missing: List[str] = []
        ambiguous: Dict[str, List[str]] = {}
        ineligible: List[str] = []
        aliases: Dict[str, str] = {}
        for name in requested_names:
            matches = [name] if name in by_name else (
                by_case.get(name.casefold()) or by_compact.get(_alnum_upper(name), [])
            )
            if not matches:
                missing.append(name)
                continue
            if len(matches) > 1:
                ambiguous[name] = sorted(matches)
                continue
            symbol_obj = by_name[matches[0]]
            if not _takes_orders(symbol_obj):
                ineligible.append(name)
                continue
            if name != symbol_obj.name:
                aliases[name] = symbol_obj.name
            selected.append(symbol_obj)
        selection_meta["missing_symbols"] = missing
        if ambiguous:
            selection_meta["ambiguous_symbols"] = ambiguous
        if ineligible:
            selection_meta["ineligible_symbols"] = ineligible
        if missing:
            tradable_symbols = [s for s in by_name.values() if _takes_orders(s)]
            suggestions = []
            for requested in missing[:5]:  # Each takes 0.1 s among 6,000 symbols.
                suggestions.extend(symbol_suggestions(tradable_symbols, requested))
                if len(suggestions) >= 5:
                    break
            if suggestions:
                selection_meta["did_you_mean"] = suggestions[:5]
        if not selected and not ambiguous and not ineligible:
            return [], selection_meta, "None of the requested symbols matched the MT5 symbol list."
        return selected, {
            **selection_meta,
            "scope": "symbols",
            "requested_symbols": requested_names,
            "symbol_aliases": aliases,
        }, None

    tradable_symbols = [symbol for symbol in all_symbols if _can_be_opened(symbol)]
    if group:
        resolved_groups, group_error = _resolve_market_scan_group_path(tradable_symbols, group)
        if group_error or not resolved_groups:
            return [], {}, group_error
        resolved_group_set = {
            _normalize_group_path_query(str(group_path).strip()).lower()
            for group_path in resolved_groups
        }
        selected = sorted(
            [
                symbol for symbol in tradable_symbols
                if (
                    _normalize_group_path_query(
                        str(_extract_group_path_util(symbol) or "").strip()
                    ).lower()
                    in resolved_group_set
                )
                and (universe == "all" or market_watch_visibility(symbol) is True)
            ],
            key=lambda symbol: _case_insensitive_sort_key(getattr(symbol, "name", "")),
        )
        return selected, {
            **selection_meta,
            "scope": "group",
            "group": resolved_groups[0] if len(resolved_groups) == 1 else str(group).strip(),
            "groups": resolved_groups,
        }, None

    selected = sorted(
        [
            symbol for symbol in tradable_symbols
            if universe == "all" or market_watch_visibility(symbol) is True
        ],
        key=lambda symbol: _case_insensitive_sort_key(getattr(symbol, "name", "")),
    )
    return selected, {**selection_meta, "scope": "universe"}, None


_MARKET_SCAN_UNITS = {
    "bid": "price",
    "ask": "price",
    "mid": "price",
    "last": "price",
    "close": "price",
    "bar_close": "price",
    "previous_close": "price",
    "price_change_pct": "percent (1.0 = 1%)",
    "usual_change_pct": "percent (1.0 = 1%)",
    "move_vs_usual": "multiples_of_usual_change",
    "live_price_change_pct": "percent (1.0 = 1%)",
    "gap_pct": "percent (1.0 = 1%)",
    "gap_vs_usual": "multiples_of_usual_daily_change",
    "tick_volume": TICK_VOLUME_UNIT,
    "real_volume": "traded_volume",
    "spread_points": "broker_points",
    "spread_pips": "pips (forex_only; null when not applicable)",
    "spread_pct": "percent (1.0 = 1%)",
    "spread_cost_per_lot": "currency_per_lot_estimate",
    "rsi": "0_100",
    "sma_distance_pct": "percent (1.0 = 1%)",
    "price_point": "broker_price_increment",
    "quote_age_seconds": "seconds",
    "bar_age_seconds": "seconds",
}


def _live_change_basis(rows: List[Dict[str, Any]]) -> str:
    bases = {row["live_price_change_basis"] for row in rows if row.get("live_price_change_basis")}
    return bases.pop() if len(bases) == 1 else "latest_completed_close_to_live_price"


_GAP_BASIS = "previous_daily_close_to_first_price_of_gap_date"


def _market_scan_ranking_basis(rank_by: str, rows: List[Dict[str, Any]]) -> str:
    if "live" in rank_by:
        return _live_change_basis(rows)
    return {"spread_pct": "live_quote_bid_ask", "gap_pct": _GAP_BASIS}.get(rank_by, "completed_bar_metric")


def _market_scan_contract_meta(
    *,
    request: Dict[str, Any],
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "tool": "market_scan",
        "request": {
            key: value for key, value in request.items() if value is not None
        },
        "runtime": {},
    }
    if stats:
        out["stats"] = {
            key: value for key, value in stats.items() if value is not None
        }
    return out


def _market_scan_error(
    message: str,
    *,
    code: str,
    request: Dict[str, Any],
    stats: Optional[Dict[str, Any]] = None,
    details: Any = None,
) -> Dict[str, Any]:
    out = build_error_payload(
        message,
        code=str(code),
        operation="market_scan",
    )
    out["meta"] = _market_scan_contract_meta(request=request, stats=stats)
    if details not in (None, [], {}):
        out["details"] = details
    return out


def _attach_market_scan_source(payload: Dict[str, Any], gateway: Any = None) -> Dict[str, Any]:
    """Attach broker identity to MT5-backed scan outcomes, including failures."""
    return attach_mt5_source(payload, gateway=gateway, include_errors=True)


# --- what both answers say

_SHORT_COLUMNS = (
    "group", "asset_class", "price_change_pct", "usual_change_pct", "live_price_change_pct", "bar_close", "bid", "ask", "last",
    "spread_pips", "spread_pct", "time", "bar_stale", "quote_as_of", "quote_age_seconds", "quote_stale",
    "quote_freshness_reason", "quote_timestamp_ahead_of_wall_clock", "quote_timestamp_in_future",
    "quote_timestamp_skew_seconds", "quote_timestamp_warning", "spread_quality", "quote_source_state",
    "quote_usable_for_live_trading", "quote_usable_for_live_trading_basis", "allowed_direction",
)
_PRICES = ("previous_close", "open", "close", "bar_close", "bid", "ask", "last", "spread", "sma_value")
_PERCENTAGES = (
    "price_change_pct", "usual_change_pct", "live_price_change_pct", "gap_pct", "sma_distance_pct", "spread_pct",
)
_DECIMALS = {
    "spread_points": 4, "spread_pips": 4, "spread_cost_per_lot": 6, "rsi": 4, "move_vs_usual": 2, "gap_vs_usual": 2,
    **dict.fromkeys(_PERCENTAGES, 6),
}


def _shown_rows(rows: Iterable[Mapping[str, Any]], *, detail: str, first: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Round the numbers, which must not happen before they are ranked. Short rows begin with the columns in ``first``."""
    shown = []
    for row in rows:
        digits = row["_price_digits"]
        decimals = dict(_DECIMALS)
        if digits is not None:
            decimals.update(dict.fromkeys(_PRICES, digits), mid=digits + 1)
        shown.append({
            name: round(value, decimals[name]) if value is not None and name in decimals else value
            for name, value in row.items() if name != "_price_digits"
        })
    if detail == "full":
        return shown
    for row in shown:
        for name in _PERCENTAGES:
            if (value := row.get(name)) is not None:  # The spread of a coin can be 0.000125%.
                row[name] = round(value, 4) if abs(value) >= 0.01 else round_significant(value, 3)
    names = dict.fromkeys(["symbol", *first, *_SHORT_COLUMNS])
    used = [name for name in names if any(row.get(name) is not None for row in shown)]
    return [{name: row.get(name) for name in used} for row in shown]


def _describe_units(out: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    seen = {name for row in rows for name, value in row.items() if value is not None}
    out["units"] = {name: unit for name, unit in _MARKET_SCAN_UNITS.items() if name in seen}
    if out["units"].get("tick_volume") == TICK_VOLUME_UNIT:
        out["volume_type"], out["volume_semantics"] = "tick_volume", TICK_VOLUME_SEMANTICS


def _warn(out: Dict[str, Any], code: str, message: str) -> None:
    out.setdefault("warnings", []).append({"code": code, "message": message})


def _warn_about_tick_counts(out: Dict[str, Any], board: Board, remedy: str) -> None:
    """Every ranked symbol matters for that, not only those on the page."""
    kinds = sorted({row["asset_class"] for row in board.rows})
    if not kinds:
        return
    out.update(rank_comparable=len(kinds) == 1, ranking_asset_classes=kinds)
    if len(kinds) > 1:
        out["ranking_remediation"] = remedy
        _warn(
            out, "tick_counts_not_comparable",
            "Tick counts tell how often a price changed, and cannot be compared between " + ", ".join(kinds) + ".",
        )


def _warn_about_missing_bars(out: Dict[str, Any], rows: Iterable[Mapping[str, Any]]) -> None:
    names = [row["symbol"] for row in rows if row.get("bar_stale")]
    if names:
        _warn(
            out, "newest_bars_missing",
            f"MetaTrader has not loaded the newest bars of {len(names)} symbol(s) yet: {', '.join(names[:_MOST_NAMES])}. "
            "Their numbers come from older bars. Try again in a few seconds.",
        )


def _warn_about_jumps(out: Dict[str, Any], readings: Iterable[Reading]) -> None:
    """Name overnight jumps of stocks, the latest first. Prices alone do not tell a split from a crash.

    After a large jump, the loader has put older prices on the new level, so no change and no gap shows it.
    """
    # Each text begins with the date.
    jumps = sorted(((text, reading.row["symbol"]) for reading in readings for text in reading.jumps), reverse=True)
    for text, symbol in jumps[:_MOST_NAMES]:
        _warn(out, "possible_stock_split", f"{symbol}: {text}")
    if older := len(jumps[_MOST_NAMES:]):
        _warn(out, "possible_stock_split", f"There are {older} older jumps of this kind. Scan fewer symbols to see them.")


def _failure_groups(failures: Iterable[tuple[str, str]]) -> List[Dict[str, Any]]:
    """Give each reason once, with some of its symbols. If a group was never opened, all of its symbols lack bars."""
    symbols: Dict[str, List[str]] = {}
    for symbol, reason in failures:
        symbols.setdefault(reason, []).append(symbol)
    return [
        {"reason": reason, "count": len(names), "symbols": names[:_MOST_NAMES]}
        for reason, names in sorted(symbols.items(), key=lambda item: -len(item[1]))
    ]


_QUOTE_PROBLEMS = {
    "market_closed": "their market is closed",
    "stale_age": f"their last quote is more than {QUOTE_STALE_SECONDS // 60} minutes old",
    "future_timestamp": "their quote is ahead of the PC clock",
    "no_broker_connection": "the terminal has lost its broker",
    "no_quote": "the broker sends no quote",
    "quote_one_sided": "their quote lacks a bid or an ask",
    "quote_inverted": "their ask lies below their bid",
    "quote_source_conflict": "MetaTrader has two different quotes of the same moment",
    "quote_without_time": "their quote has no time",
}
_NO_SPREAD = {"no_quote", "quote_one_sided", "quote_inverted"}


def _quote_eligibility(board: Board, required: bool) -> Dict[str, Any]:
    return {
        "basis": f"two_sided_quote_of_the_last_{QUOTE_STALE_SECONDS}_seconds_in_an_open_market",
        "required": required,
        "excluded_symbols": len(board.without_quote),
        "excluded_reasons": dict(Counter(reason for _symbol, reason in board.without_quote).most_common()),
        "excluded_examples": [{"symbol": name, "reason": reason} for name, reason in board.without_quote[:_MOST_NAMES]],
    }


def _say_time_is_up(out: Dict[str, Any], run: ScanRun, budget_seconds: float) -> None:
    out.update(
        partial=True,
        scan_status="time_budget_exhausted",
        remediation="Allow more time with --scan-budget-seconds, or 0 for as long as it takes, or scan fewer symbols.",
    )
    _warn(
        out, "time_budget_exhausted",
        f"The time of {budget_seconds:g} s was up after {len(run.readings)} of {len(run.readings) + len(run.unreached)} "
        "symbols. The others could change the ranks.",
    )


def _scan_time_key(stamp: str) -> str:
    # Whole seconds precede fractional successors, but "Z" sorts after ".".
    return stamp.removesuffix("Z")


def _market_scan_freshness_summary(
    rows: List[Dict[str, Any]],
    timeframe: str,
    *,
    include_stale_symbols: bool = True,
    ranked_bars: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if not rows:
        return {}
    stale = [row for row in rows if row.get("bar_stale") or row.get("quote_stale")]
    if len(stale) == len(rows):
        freshness = "stale"
    elif stale:
        freshness = f"mixed, {len(stale)}/{len(rows)} stale"
    else:
        freshness = "fresh"
    out: Dict[str, Any] = {
        "freshness": freshness,
        "stale_rows": len(stale),
        "freshness_basis": "conservative_quote_or_bar",
        "stale_bar_rows": sum(bool(row.get("bar_stale")) for row in rows),
        "unsafe_quote_rows": sum(
            bool(row.get("quote_stale")) or row.get("quote_usable_for_live_trading") is False for row in rows
        ),
    }
    if stale and include_stale_symbols:
        out["stale_symbols"] = [row["symbol"] for row in stale]
    out.update(_compare_bar_times(rows, ranked_bars, timeframe))
    out.update(_compare_quote_times(rows))
    now_epoch = broker_now_epoch()
    closures = [
        reason for row in rows
        if (reason := row["market_status_reason"] if "market_status_reason" in row else _why_closed(row, now_epoch))
    ]
    if closures:
        label = f"closed_{closures[0]}" if len(set(closures)) == 1 else "closed"
        if len(closures) < len(rows):
            label = f"mixed, {len(closures)}/{len(rows)} {label}"
        else:
            out["market_status"] = "closed"  # Then nobody expects newer data.
        out["session_status"] = label
        if not stale:
            out["freshness"] = f"{label}_snapshot"
    return out


def _why_closed(row: Mapping[str, Any], now_epoch: float) -> Optional[str]:
    """The freshness of a quote already takes account of the trading hours. Rows without one do not know them."""
    if row.get("quote_as_of"):
        return None
    closure = closed_session_context(row.get("symbol"), now_epoch=now_epoch)
    return closure["market_status_reason"] if closure else None


def _compare_bar_times(
    rows: List[Dict[str, Any]], ranked_bars: Optional[List[Dict[str, Any]]], timeframe: str,
) -> Dict[str, Any]:
    """Tell whether all ranked symbols, on this page or not, have their last complete bar at the same time.

    ``data_as_of`` is its close, as in all tools, and ``bar_as_of`` its open, as in the rows.
    """
    out: Dict[str, Any] = {}
    page = {row["time"] for row in rows if row.get("time")}
    compared = [row for row in (rows if ranked_bars is None else ranked_bars) if row.get("time")]
    if not compared:
        return out
    if len(compared) > len(rows):
        out["page_bar_time_alignment"] = {"distinct_timestamps": len(page), "comparable": len(page) == 1}
    symbols: Dict[str, List[str]] = {}
    for row in compared:
        symbols.setdefault(row["time"], []).append(row["symbol"])
    times = sorted(symbols, key=_scan_time_key)
    aligned = len(times) == 1
    out["bar_time_alignment"] = {
        "status": "aligned" if aligned else "mixed",
        "comparable": aligned,
        "distinct_timestamps": len(times),
        "basis": "latest_completed_bar_open_per_symbol",
    }
    out["bar_rank_comparable"] = out["price_change_comparable"] = aligned
    closes = [
        format_epoch_utc(bar_close_epoch(parse_iso_utc(opened).timestamp(), timeframe)) for opened in (times[0], times[-1])
    ]
    if aligned:
        out.update(data_as_of=closes[0], bar_as_of=times[0], data_as_of_basis="shared_latest_completed_bar_close")
        return out
    out.update(
        data_as_of_range=dict(zip(("oldest", "newest"), closes)),
        bar_as_of_range={"oldest": times[0], "newest": times[-1]},
        data_as_of_basis="per_row_latest_completed_bar_close",
    )
    out["bar_time_alignment"]["groups"] = [
        {
            "time": opened,
            "symbols": symbols[opened][:20],
            **({"symbols_truncated": True} if len(symbols[opened]) > 20 else {}),
        }
        for opened in times
    ]
    out["comparison_warning"] = (
        "Completed-bar timestamps differ across ranked symbols; one-bar "
        "price-change and volume ranks are not clock-aligned. Use each row's "
        "time before comparing ranks."
    )
    return out


def _compare_quote_times(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    times = sorted(filter(None, (row.get("quote_as_of") for row in rows)), key=_scan_time_key)
    if not times:
        return {}
    incomplete = len(times) < len(rows)
    aligned = not incomplete and times[0] == times[-1]
    return {
        "quote_as_of": times[-1],
        "quote_as_of_range": {"oldest": times[0], "newest": times[-1]},
        "quote_time_alignment": {
            "status": "incomplete" if incomplete else "aligned" if aligned else "mixed",
            "comparable": aligned,
            "atomic": len(rows) <= 1,
            "sampling": "sequential_per_symbol",
            "distinct_timestamps": len(set(times)),
        },
        "quote_rank_comparable": aligned,
    }


def _describe_changes(out: Dict[str, Any], timeframe: str, rows: List[Dict[str, Any]]) -> None:
    out["price_change_basis"] = "previous_completed_close_to_latest_completed_close"
    out["usual_change_basis"] = f"mean_absolute_change_of_the_{USUAL_BARS}_bars_before"
    out["live_price_change_basis"] = _live_change_basis(rows)
    out["price_change_period"] = {"bars": 1, "timeframe": timeframe, "bar_state": "completed"}


def _ranking_name(rank_by: Optional[str]) -> str:
    """The rankings by percent have a short name, too."""
    name = rank_by or "abs_price_change_pct"
    return name if name in RANKINGS or name == "all" else f"{name}_pct"


def _ranking_label(rank_by: str, order: str) -> str:
    ends = ("smallest", "largest") if RANKINGS[rank_by].absolute else ("lowest", "highest")
    return f"{ends[order == 'desc']}_{rank_by}"


def _ranking_policy(board: Board) -> List[str]:
    parts = {"spread_pct": ["usable_quotes_first"]}.get(board.rank_by, ["fresh_bars_first"])
    if RANKINGS[board.rank_by].field == "live_price_change_pct":
        parts = ["usable_quotes_first", "fresh_bars_first"]
    return [*parts, "non_missing_values_first", f"{board.rank_by}_{board.order}", "symbol_asc"]


def _read_catalog() -> tuple[Any, Optional[List[Any]]]:
    """Connect, and list all symbols while no other process has a hidden one switched on."""
    gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
    gateway.ensure_connection()
    with _symbol_visibility_snapshot_guard():
        symbols = gateway.symbols_get()
    return gateway, None if symbols is None else list(symbols)


# --- symbols_top_markets

# The leaderboards of rank_by=all.
_ALL_BOARDS = ("spread_pct", "tick_volume", "price_change_pct", "abs_price_change_pct")


def _leaderboard_name(rank_by: str) -> str:
    return "lowest_spread" if rank_by == "spread_pct" else _ranking_label(rank_by, "desc")


@mcp.tool()
def symbols_top_markets(  # noqa: C901
    rank_by: Literal[
        "all",
        "spread",
        "price_change",
        "spread_pct",
        "tick_volume",
        "move_vs_usual",
        "price_change_pct",
        "abs_price_change",
        "abs_price_change_pct",
        "live_price_change",
        "live_price_change_pct",
        "abs_live_price_change",
        "abs_live_price_change_pct",
    ] = "abs_price_change_pct",  # type: ignore
    limit: Annotated[int, Field(ge=1)] = 10,
    universe: Literal["visible", "all"] = "visible",  # type: ignore
    timeframe: TimeframeLiteral = "H1",
    group: Optional[str] = None,
    category: Optional[str] = None,
    candidate_offset: Annotated[int, Field(ge=0)] = 0,
    candidate_limit: Annotated[Optional[int], Field(ge=1, le=_MAX_CANDIDATES)] = None,
    scan_budget_seconds: Annotated[float, Field(ge=0)] = _DEFAULT_BUDGET_SECONDS,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Rank MT5 symbols by price change, unusual moves, tick volume or spread, without any filter.

    By default these are the symbols in Market Watch with the largest change of their last complete bar.
    `move_vs_usual` ranks by the size of that change compared with the 100 bars before, so that calm and volatile
    symbols can be compared. The live rankings follow the running bar: the bid against the last complete close. `all`
    gives four leaderboards: spread, tick volume, and signed and absolute price change.

    `group` and `category` (forex, crypto, indices, commodities, stocks, bonds, etfs) keep a ranking among comparable
    symbols. `universe="all"` adds hidden symbols, which MT5 has to switch on one by one, so it is slow. A scan stops
    after `scan_budget_seconds` and then says that it is partial. `scan_budget_seconds=0` waits for all symbols. To go
    on after a partial answer, use `candidate_page.next_offset` as `candidate_offset`, and merge the rows by the value
    that ranks them.

    Rankings by spread or live change leave out symbols whose market is closed, or whose last quote is older than 5
    minutes or has only one side. Symbols whose positions can only be closed are not scanned. Use `market_scan` to
    filter, or to name symbols.
    """
    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    ranking = _ranking_name(rank_by)

    def _run() -> Dict[str, Any]:
        try:
            return _leaderboards()
        except (MT5ConnectionError, MT5TimestampConfigurationError) as exc:
            return {"error": str(exc)}
        except Exception as exc:
            return {"error": f"Error scanning top markets: {str(exc)}"}

    def _leaderboards() -> Dict[str, Any]:  # noqa: C901
        category_filter = _normalize_symbol_category_filter(category)
        if category and not category_filter:
            return _invalid_symbol_category_error(category, operation="symbols_top_markets")
        gateway, all_symbols = _read_catalog()
        if all_symbols is None:
            return {"error": f"Failed to get symbols: {gateway.last_error()}"}
        group_filter = _normalize_group_path_query(group) if group else None
        selected, selection, problem = _select_market_scan_symbols(all_symbols, group=group_filter, universe=universe)
        if problem:
            return {"error": problem}
        nothing_in_group = bool(group_filter) and not selected
        if category_filter:
            selected = [symbol for symbol in selected if _symbol_category(symbol) == category_filter]
        is_page = candidate_limit is not None or candidate_offset > 0
        page = selected[candidate_offset:candidate_offset + (candidate_limit or _MAX_CANDIDATES)] if is_page else selected

        plan = ScanPlan(
            timeframe=None if ranking == "spread_pct" else timeframe,
            quote=ranking != "tick_volume",
            account_currency=account_currency_from_gateway(gateway),
        )
        run = scan_symbols(page, plan, gateway, budget_seconds=scan_budget_seconds)
        names = _ALL_BOARDS if ranking == "all" else (ranking,)
        boards = {_leaderboard_name(name): rank_symbols(run.readings, name) for name in names}
        ranked = list({row["symbol"]: row for board in boards.values() for row in board.rows}.values())
        first = ["rank_category", "rank"] if ranking == "all" else []
        leaders = [
            {**({"rank_category": name, "rank": place} if first else {}), **row}
            for name, board in boards.items()
            for place, row in enumerate(board.rows[:limit], start=1)
        ]
        rows = _shown_rows(leaders, detail=detail_mode, first=[*first, *(RANKINGS[name].field for name in names)])

        reached, tradable = len(run.readings), [symbol for symbol in all_symbols if _can_be_opened(symbol)]
        failures = {name: _failure_groups(board.failures) for name, board in boards.items() if board.failures}
        out: Dict[str, Any] = {
            "success": not failures or any(board.judged for board in boards.values()),
            "data": rows,
            "row_key": "data",
            "count": len(rows),
            "ranking": "all" if first else next(iter(boards)),
            "universe": universe,
            "ranking_scope": "candidate_partition" if is_page else "partial_global" if run.unreached else "global",
            "ranking_complete": not (
                run.unreached or failures or len(page) < len(selected)
                or any(board.hides_better_rows(limit) for board in boards.values())
            ),
            "requested_limit": limit,
            "universe_size": len(page),
            "broker_symbol_count": len(all_symbols),
            "tradable_symbol_count": len(tradable),
            "visible_count": sum(market_watch_visibility(symbol) is True for symbol in tradable),
            "candidate_progress": build_pagination_meta(total=len(page), returned=reached, limit=max(1, len(page))),
            "sampling_window": {
                "started_at": format_observation_utc(run.started_at),
                "ended_at": format_observation_utc(run.finished_at),
                "duration_seconds": round(run.seconds, 3),
                "basis": "sequential_per_symbol",
                "atomic": False,
                "comparable": reached <= 1,
            },
        }
        counts = {name: len(board.rows) for name, board in boards.items()}
        if first:
            out["rank_categories"] = list(boards)
            out["returned_counts"] = {name: min(limit, count) for name, count in counts.items()}
            out["available_counts"] = counts
        else:
            out["available_count"] = len(ranked)
        filters = {"group": selection.get("group"), "category": category_filter}
        if len(selection.get("groups", ())) > 1:
            filters["groups"] = selection["groups"]
        if filters := {name: value for name, value in filters.items() if value}:
            out["filters"] = filters
        if universe == "visible" and len(tradable) > len(page):
            out["note"] = (
                f"Ranked visible Market Watch symbols only ({len(page)} of {len(tradable)} tradable symbols from "
                f"{len(all_symbols)} broker symbols); pass --universe all to scan the full catalog."
            )
        if nothing_in_group:
            out["status"] = "no_group_members_in_universe"
            out["remediation"] = (
                "The exact broker group has no members in the selected universe; "
                "retry with --universe all to include hidden symbols."
            )
        if is_page or run.unreached:
            out["candidate_page"] = _candidate_page(len(selected), reached, candidate_offset, candidate_limit, is_page)
        if plan.timeframe:
            out["timeframe"] = timeframe
            _describe_changes(out, timeframe, ranked)
        out.update(_market_scan_freshness_summary(
            leaders, timeframe, ranked_bars=ranked, include_stale_symbols=detail_mode == "full",
        ))
        _describe_units(out, rows)
        for name, board in boards.items():
            if name == "lowest_spread" or "live" in name:
                out["quote_eligibility"] = _quote_eligibility(board, True)
                if not board.rows and board.without_quote:
                    out["message"] = _why_empty(board)
            if name == "highest_tick_volume":
                _warn_about_tick_counts(out, board, "Use --category or --group to rank symbols of one kind.")
        _warn_about_missing_bars(out, (reading.row for reading in run.readings))
        _warn_about_jumps(out, run.readings)
        if run.unreached:
            _say_time_is_up(out, run, scan_budget_seconds)
        if failures:
            out.update(partial_failure=True, evaluation_failures=failures)
            out.setdefault("scan_status", "evaluation_incomplete")
            out.setdefault("remediation", "See evaluation_failures for the symbols that could not be ranked, and why.")
            if not out["success"]:
                out.update(error="No requested leaderboard could be evaluated.", error_code="market_scan_incomplete")
        if detail_mode == "full":
            out.update(rank_by=ranking, limit=limit, scanned_symbols=reached, scan_budget_seconds=scan_budget_seconds)
        return out

    return run_mt5_logged_operation(
        logger,
        operation="symbols_top_markets",
        rank_by=rank_by,
        limit=limit,
        universe=universe,
        timeframe=timeframe,
        detail=detail_mode,
        func=_run,
    )


def _candidate_page(total: int, reached: int, offset: int, limit: Optional[int], is_page: bool) -> Dict[str, Any]:
    """Tell where a scan of a part of the symbols goes on. Symbols that failed count as done."""
    following = offset + reached
    return {
        **build_pagination_meta(
            total=total, returned=reached, offset=offset, limit=limit or (_MAX_CANDIDATES if is_page else max(1, total)),
        ),
        "next_offset": following if following < total else None,
        "aggregation_required": offset > 0 or reached < total,
        "aggregation_note": (
            "Merge top-N rows from every candidate partition by the selected "
            "ranking value to compute the global leaderboard. Resume at "
            "next_offset; keep the same candidate universe and filters."
        ),
    }


# --- market_scan

_MARKET_SCAN_PRESETS: Dict[str, Dict[str, Any]] = {
    "oversold": {"rsi_below": 30.0, "rank_by": "rsi"},
    "overbought": {"rsi_above": 70.0, "rank_by": "rsi"},
    "high_volume": {"rank_by": "tick_volume"},
    "tight_spread": {"max_spread_pct": 0.01, "rank_by": "spread_pct"},
    # At least as much as the symbol usually moves in a day. Over 1,000 days, 2% were too much for every forex pair,
    # while TSLA.NAS opened with such a gap on 29% of them. One usual move is a gap on 1-6% and 18% of the days.
    "gap_up": {"min_gap_vs_usual": 1.0, "rank_by": "gap_pct"},
    "gap_down": {"max_gap_vs_usual": -1.0, "rank_by": "gap_pct"},
}


@mcp.tool()
def market_scan(  # noqa: C901
    symbols: Optional[SymbolsText] = None,
    group: Optional[str] = None,
    preset: Optional[str] = None,
    limit: Annotated[int, Field(ge=1)] = 10,
    offset: Annotated[int, Field(ge=0)] = 0,
    universe: Literal["visible", "all"] = "visible",  # type: ignore
    timeframe: TimeframeLiteral = "H1",
    detail: DetailLiteral = "compact",
    rsi_length: Annotated[int, Field(ge=1)] = 14,
    sma_period: Annotated[int, Field(ge=1)] = 20,
    min_price_change_pct: Optional[float] = None,
    max_price_change_pct: Optional[float] = None,
    max_spread_pct: Annotated[Optional[float], Field(ge=0.0)] = None,
    min_tick_volume: Annotated[Optional[int], Field(ge=0)] = None,
    rsi_below: Annotated[Optional[float], Field(ge=0.0, le=100.0)] = None,
    rsi_above: Annotated[Optional[float], Field(ge=0.0, le=100.0)] = None,
    price_vs_sma: Optional[Literal["above", "below"]] = None,  # type: ignore
    rank_by: Optional[RankBy] = None,
    rank_order: Literal["auto", "asc", "desc", "ascending", "descending"] = "auto",  # type: ignore
    quote_usable_only: Optional[bool] = None,
    scan_budget_seconds: Annotated[float, Field(ge=0)] = _DEFAULT_BUDGET_SECONDS,
    allow_partial: bool = True,
) -> Dict[str, Any]:
    """Filter and rank MT5 symbols by price change, unusual moves, gaps, RSI, tick volume or spread.

    `price_change_pct` is the change of the last complete bar, `usual_change_pct` the mean size of the 100 changes
    before it, and `live_price_change_pct` the change of the running bar: the bid against the last complete close.
    Without `symbols` or `group`, the symbols in Market Watch are scanned; `universe="all"` needs one of both.

    Gaps are those of the current trading day, whatever the timeframe: `gap_pct` compares the first price of
    `gap_date` with the close of the day before, and `gap_vs_usual` compares that with the usual change of a day.

    Rankings by spread or live change leave out symbols whose market is closed, or whose last quote is older than 5
    minutes or has only one side. `quote_usable_only` turns this off, or on for other rankings.
    `quote_usable_for_live_trading` in each row is stricter: it tells whether an order could use the quote.

    The scan stops after `scan_budget_seconds` and names the symbols that it did not reach in `unscanned_symbols`. If
    symbols are unknown or cannot be read, the others are still ranked, with `partial_failure=true`; with
    `allow_partial=false` the scan fails instead. Use `symbols_top_markets` for leaderboards of all symbols.
    """
    detail_mode = normalize_output_verbosity_detail(detail, default="compact")
    preset_name = str(preset or "").strip().lower().replace("-", "_")
    chosen = dict(_MARKET_SCAN_PRESETS.get(preset_name, {}))
    given = {
        "min_price_change_pct": min_price_change_pct,
        "max_price_change_pct": max_price_change_pct,
        "max_spread_pct": max_spread_pct,
        "min_tick_volume": min_tick_volume,
        "rsi_below": rsi_below,
        "rsi_above": rsi_above,
        "rank_by": rank_by,
    }
    chosen.update({name: value for name, value in given.items() if value is not None})
    ranking = _ranking_name(chosen.pop("rank_by", None))
    limits = {**chosen, **({f"{price_vs_sma}_sma": 0.0} if price_vs_sma else {})}
    fields = {RANKINGS[ranking].field, *(LIMITS[name][0] for name in limits)}
    order = {"ascending": "asc", "descending": "desc"}.get(rank_order, rank_order)
    if order == "auto":
        lowest_first = RANKINGS[ranking].ascending or (
            ranking == "rsi" and "rsi_below" in limits and "rsi_above" not in limits
        ) or ranking == "gap_pct" and "max_gap_vs_usual" in limits
        order = "asc" if lowest_first else "desc"
    usable_quotes_only = ranking == "spread_pct" or "live" in ranking or preset_name == "tight_spread"
    if quote_usable_only is not None:
        usable_quotes_only = quote_usable_only
    request: Dict[str, Any] = {
        "symbols": symbols,
        "group": group,
        "preset": preset_name or None,
        "limit": limit,
        "offset": offset,
        "universe": universe,
        "timeframe": timeframe,
        "detail": detail_mode,
        "rank_by": ranking,
        "rank_by_input": rank_by if rank_by not in (None, ranking) else None,
        "rank_order": order,
        "rank_order_input": rank_order if rank_order != order else None,
        "quote_usable_only": usable_quotes_only,
        "scan_budget_seconds": scan_budget_seconds,
        "allow_partial": allow_partial,
        "filters": {
            **chosen,
            **({"price_vs_sma": price_vs_sma, "sma_period": sma_period} if price_vs_sma else {}),
            **({"rsi_length": rsi_length} if "rsi" in fields else {}),
        },
    }

    def _refuse(message: str, code: str = "invalid_input", **more: Any) -> Dict[str, Any]:
        return _market_scan_error(message, code=code, request=request, **more)

    def _run() -> Dict[str, Any]:
        gateway = None
        try:
            if refusal := _check_arguments():
                return refusal
            gateway, all_symbols = _read_catalog()
            answer = _scan(gateway, all_symbols)
        except MT5ConnectionError as exc:
            answer = _refuse(str(exc), "mt5_connection_error")
        except MT5TimestampConfigurationError as exc:
            answer = _refuse(str(exc), "mt5_clock_error")
        except Exception as exc:
            answer = _refuse(f"Error running market scan: {str(exc)}", "market_scan_failed")
        return _attach_market_scan_source(answer, gateway)

    plan = ScanPlan(
        timeframe=timeframe,
        gap=bool(fields & {"gap_pct", "gap_vs_usual"}),
        rsi_length=rsi_length if detail_mode == "full" or "rsi" in fields else 0,
        sma_period=sma_period if detail_mode == "full" or "sma_distance_pct" in fields else 0,
    )

    def _check_arguments() -> Optional[Dict[str, Any]]:
        if preset_name and preset_name not in _MARKET_SCAN_PRESETS:
            return _refuse(f"preset must be one of: {', '.join(sorted(_MARKET_SCAN_PRESETS))}.")
        if symbols is not None and not _parse_market_scan_symbols(symbols):
            return _refuse(
                "symbols was supplied but contains no symbols; omit it to scan the visible universe.",
                "empty_symbol_selector",
            )
        if universe == "all" and not symbols and not group:
            return _refuse(
                "market_scan universe='all' requires symbols or group to bound the scan. Use universe='visible' for "
                "broad scans or symbols_top_markets for quick all-market leaderboards."
            )
        if limits.get("min_price_change_pct", -math.inf) > limits.get("max_price_change_pct", math.inf):
            return _refuse("min_price_change_pct must be <= max_price_change_pct.", "contradictory_filters")
        if limits.get("rsi_above", -math.inf) >= limits.get("rsi_below", math.inf):
            return _refuse("rsi_above must be < rsi_below.", "contradictory_filters")
        if plan.bars > MAX_HISTORY_BARS:
            culprit = f"sma_period={sma_period}" if plan.sma_period == plan.bars else f"rsi_length={rsi_length}"
            return _refuse(
                f"{culprit} needs {plan.bars:,} bars of each symbol, but one request may load at most "
                f"{MAX_HISTORY_BARS:,}. Choose a smaller number."
            )
        return None

    def _choose_symbols(all_symbols: List[Any]) -> tuple[List[Any], Dict[str, Any], Optional[Dict[str, Any]]]:
        """Return the symbols to scan, what is to say about the others, and an answer if there is nothing to scan."""
        chosen_symbols, selection, problem = _select_market_scan_symbols(
            all_symbols, symbols=symbols, group=group, universe=universe,
        )
        request.update({name: selection[name] for name in (
            "symbols_input", "scope", "group", "groups", "requested_symbols", "missing_symbols",
        ) if selection.get(name) is not None})
        missing, similar = selection.get("missing_symbols", []), selection.get("did_you_mean", [])
        ambiguous, ineligible = selection.get("ambiguous_symbols", {}), selection.get("ineligible_symbols", [])
        if problem:
            code = "symbol_not_found" if missing else "symbol_group_error" if group and not symbols else "invalid_input"
            hint = "Browse matching broker symbols with the symbols_list tool (CLI: mtdata-cli symbols_list --search-term TERM)."
            details = {"missing_symbols": missing, "did_you_mean": similar, "search_hint": hint} if missing else None
            return [], selection, _refuse(problem, code, details=details)
        if (ambiguous or ineligible) and (not chosen_symbols or not allow_partial):
            return [], selection, _refuse(
                "Requested symbols must resolve to unique, tradable broker names.",
                "ambiguous_symbols" if ambiguous else "ineligible_symbols",
                details={"ambiguous_symbols": ambiguous, "ineligible_symbols": ineligible, "missing_symbols": missing},
            )
        if missing and not allow_partial:
            return [], selection, _refuse(
                f"Requested symbol(s) not found: {', '.join(missing)}.", "missing_symbols",
                details={"missing_symbols": missing, "did_you_mean": similar},
            )
        # Several requested spellings may resolve to one broker symbol.
        chosen_symbols = list({symbol.name: symbol for symbol in chosen_symbols}.values())
        if len(chosen_symbols) > _MAX_CANDIDATES:
            return [], selection, _refuse(
                f"The filtered universe contains {len(chosen_symbols)} candidates, above the safe synchronous cap of "
                f"{_MAX_CANDIDATES}. Narrow the exact scan with symbols or group.",
                "candidate_universe_too_large",
                stats={"candidate_count": len(chosen_symbols), "candidate_cap": _MAX_CANDIDATES},
            )
        return chosen_symbols, selection, None

    def _scan(gateway: Any, all_symbols: Optional[List[Any]]) -> Dict[str, Any]:
        if all_symbols is None:
            return _refuse(f"Failed to get symbols: {gateway.last_error()}", "data_fetch_failed")
        candidates, selection, refusal = _choose_symbols(all_symbols)
        if refusal:
            return refusal
        run = scan_symbols(
            candidates, replace(plan, account_currency=account_currency_from_gateway(gateway)), gateway,
            budget_seconds=scan_budget_seconds,
        )
        board = rank_symbols(run.readings, ranking, order=order, limits=limits, usable_quotes_only=usable_quotes_only)
        missing = selection.get("missing_symbols", [])
        ambiguous, ineligible = selection.get("ambiguous_symbols", {}), selection.get("ineligible_symbols", [])
        board.failures[:0] = [
            *((name, "Requested symbol not found.") for name in missing),
            *((name, "Ambiguous symbol. Specify the exact broker spelling.") for name in ambiguous),
            *((name, "Broker trade mode is disabled or unknown.") for name in ineligible),
        ]
        first = [RANKINGS[ranking].field, *(LIMITS[name][0] for name in limits)]
        first += ["gap_pct", "gap_vs_usual", "gap_date"] if plan.gap else []
        first += ["tick_volume"] if preset_name else []
        page = board.rows[offset:offset + limit]
        rows = _shown_rows(page, detail=detail_mode, first=[*first, *(["rsi"] if plan.rsi_length else [])])
        for row in rows if detail_mode != "full" else ():
            row.pop("group", None)
        counts = {
            "scanned_symbols": len(run.readings),
            "evaluated_symbols": board.judged,
            "filtered_out_symbols": board.stopped,
            "skipped_symbols": len(board.failures),
            "quote_eligibility_excluded_symbols": len(board.without_quote),
            **({"matched_symbols": len(board.rows)} if detail_mode == "full" else {}),
        }
        out: Dict[str, Any] = {
            "success": True,
            "status": "ok" if board.rows else "no_matches",
            "message": (
                f"Showing {len(rows)} of {len(board.rows)} symbols matching the requested market scan filters."
                if len(rows) < len(board.rows) or run.unreached
                else f"Returned all {len(rows)} symbol(s) matching the requested market scan filters."
            ),
            "data": rows,
            "row_key": "data",
            "count": len(rows),
            "timeframe": timeframe,
            "rank_by": ranking,
            "rank_order": order,
            **({"rank_order_requested": rank_order} if rank_order == "auto" else {}),
            "ranking_policy": _ranking_policy(board),
            "ranking_complete": not (board.hides_better_rows(offset + limit) or board.failures or run.unreached),
            "ranking": _ranking_label(ranking, order),
            "quote_usable_only": usable_quotes_only,
            "quote_eligibility": _quote_eligibility(board, usable_quotes_only),
            "ranking_basis": _market_scan_ranking_basis(ranking, board.rows),
            "pagination": build_pagination_meta(total=len(board.rows), returned=len(rows), offset=offset, limit=limit),
            "universe_size": len(candidates),
            "summary": {"counts": counts},
            "meta": _market_scan_contract_meta(
                request=request, stats={**counts, "matched_symbols": len(board.rows), "query_seconds": round(run.seconds, 3)},
            ),
        }
        _describe_changes(out, timeframe, board.rows)
        if plan.gap:
            out["gap_basis"] = _GAP_BASIS
        if preset_name:
            out["preset"] = preset_name
            out["preset_filters"] = {
                name: value for name, value in _MARKET_SCAN_PRESETS[preset_name].items() if name != "rank_by"
            }
        for name in ("symbol_aliases", "ambiguous_symbols", "ineligible_symbols", "missing_symbols"):
            if selection.get(name):
                out[name] = selection[name]
        if missing:
            _warn(out, "symbols_not_found", f"The broker does not have these symbols: {', '.join(missing)}.")
        out.update(_market_scan_freshness_summary(
            page, timeframe, include_stale_symbols=detail_mode == "full", ranked_bars=board.rows,
        ))
        _describe_units(out, rows)
        if RANKINGS[ranking].field == "price_change_pct" and any(
            row.get("quote_usable_for_live_trading") and abs(row.get("live_price_change_pct") or 0.0) >= 0.15 for row in page
        ):
            _warn(
                out, "prices_moved_since_ranking",
                "Ranked by the last complete bar. At least one price has moved by 0.15% or more since then. "
                "Use --rank-by abs_live_price_change_pct to rank by the running bar.",
            )
        if ranking == "tick_volume":
            _warn_about_tick_counts(out, board, "Use --group to rank symbols of one kind.")
        _warn_about_missing_bars(out, (reading.row for reading in run.readings))
        _warn_about_jumps(out, run.readings)
        if detail_mode == "full":
            out["returned_count"], out["columns"] = len(rows), list(dict.fromkeys(name for row in rows for name in row))
        if not board.rows:
            _describe_empty(out, all_symbols, board)
        if run.unreached:
            _say_time_is_up(out, run, scan_budget_seconds)
            out.update(status="partial", unscanned_symbols=run.unreached)
        if board.failures or run.unreached and not allow_partial:
            _describe_failures(out, board, bool(allow_partial and board.judged))
        return out

    def _describe_empty(out: Dict[str, Any], all_symbols: List[Any], board: Board) -> None:
        out["summary"]["empty"] = True
        out["visible_symbols"] = sum(market_watch_visibility(symbol) is True for symbol in all_symbols)
        out["broker_symbols"] = len(all_symbols)
        if board.judged:
            out["message"] = _why_empty(board, limits)
            if remedy := _what_to_relax(board, usable_quotes_only):
                out["remediation"] = remedy
        elif universe == "visible":
            out["message"] = (
                f"There is nothing to scan. Market Watch has {out['visible_symbols']} visible symbol(s) out of "
                f"{out['broker_symbols']} broker symbol(s)."
            )
            out["remediation"] = (
                "Add symbols to Market Watch, pass explicit --symbols, or use --universe all with --symbols/--group "
                "to widen the scan safely."
            )

    return run_logged_operation(
        logger,
        operation="market_scan",
        symbols=symbols,
        group=group,
        limit=limit,
        offset=offset,
        universe=universe,
        timeframe=timeframe,
        func=_run,
    )


def _describe_failures(out: Dict[str, Any], board: Board, success: bool) -> None:
    """Say which symbols could not be judged, so that nobody takes the ranking for complete."""
    if board.failures:
        out["partial_failure"] = True
        out["failed_symbols"] = _failure_groups(board.failures)
        out["message"] = (
            f"Evaluated {board.judged} symbol(s); {len(board.failures)} symbol(s) could not be evaluated. "
            "Ranking is incomplete."
        )
        wrong_names = sum(len(out.get(name, ())) for name in ("missing_symbols", "ambiguous_symbols", "ineligible_symbols"))
        out["remediation"] = (
            "See failed_symbols for the reasons." if len(board.failures) > wrong_names
            else "Correct the names of these symbols, or leave them out."
        )
        _warn(out, "ranking_incomplete", out["message"])
    out["success"], out["status"] = success, "partial" if success else "failed"
    if not success:
        out["error_code"] = "market_scan_incomplete"
        out["error"] = out["warnings"][-1]["message"]


def _limit_text(name: str, limit: float) -> str:
    if name.endswith("_sma"):
        return f"price {name.removesuffix('_sma')} its average"
    column, _meets, sign = LIMITS[name]
    return f"{column} {sign} {limit:g}"


def _why_empty(board: Board, limits: Optional[Mapping[str, float]] = None) -> str:
    """Say what has stopped the symbols, and how many each reason has stopped."""
    left_out = Counter(reason for _symbol, reason in board.without_quote).most_common()
    reasons = [f"{count} left out because {_QUOTE_PROBLEMS.get(reason, reason)}" for reason, count in left_out]
    reasons += [f"{_limit_text(name, (limits or {})[name])} stopped {count}" for name, count in board.beyond_limits.most_common()]
    return f"No symbol is left of {board.judged}: {'; '.join(reasons)}."


def _what_to_relax(board: Board, usable_quotes_only: bool) -> Optional[str]:
    if len(board.without_quote) >= board.stopped:
        if not usable_quotes_only or all(reason in _NO_SPREAD for _symbol, reason in board.without_quote):
            return None  # They have nothing to be ranked by.
        return "Use --quote-usable-only false to rank these symbols by their last quotes."
    name = board.beyond_limits.most_common(1)[0][0]
    if "gap" in name:
        return "Use --rank-by gap_pct instead of the preset to see smaller gaps."
    flag = "price-vs-sma" if name.endswith("_sma") else name.replace("_", "-")
    return f"Relax --{flag}, which stopped most symbols."
