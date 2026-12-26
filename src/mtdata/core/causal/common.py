"""What the tools for relations share: which symbols to compare, their bars, and the parts that all answers have."""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

from mtdata.analytics.comovement import LEVELS, Pair, compare
from mtdata.analytics.return_scenarios import loader_warnings
from mtdata.analytics.shared_history import load_shared_history
from mtdata.core.causal.requests import BasketRequest, RelationRequest
from mtdata.core.mt5_gateway import create_mt5_gateway
from mtdata.services.data_service import NoHistory, fetch_history_frame
from mtdata.services.data_service.query import (
    _parse_fetch_datetime_arg,
    bar_completion_cutoff,
)
from mtdata.shared.constants import MAX_HISTORY_BARS, TIMEFRAME_SECONDS
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import build_pagination_meta
from mtdata.shared.runtime_metadata import run_mt5_logged_operation
from mtdata.shared.symbol_catalog import (
    _extract_group_path,
    _normalize_group_path_query,
)
from mtdata.utils.bar_completion import closed_bar_count
from mtdata.utils.coercion import round_significant
from mtdata.utils.mt5 import (
    MT5ConnectionError,
    broker_now_epoch,
    ensure_mt5_connection_or_raise,
    mt5,
    resolve_public_symbol,
)
from mtdata.utils.symbol import symbol_suggestions_from_gateway
from mtdata.utils.time import bar_close_epoch, format_epoch_utc
from mtdata.utils.utils import validate_historical_range

logger = logging.getLogger("mtdata.core.causal")

# The work grows with the square of the number of symbols. Cointegration of 63 of them takes half a minute with 500
# bars.
MOST_PAIRS = 2_000
# For bars that MetaTrader has not stored yet, it downloads years of minutes and answers no other program meanwhile.
MOST_BARS = 10 * MAX_HISTORY_BARS
LONGEST_SECONDS = 120  # A call cannot be stopped, and most clients have given up by then.
MORE_BARS = "Raise window_bars, choose a longer period, or name symbols with similar trading hours."
_NAMES_IN_A_WARNING = 5
_MOSTLY_SHARED = 0.95  # Symbols with the same trading hours still lack a few of each other's bars.

PairName = tuple[str, str]


class Refusal(Exception):
    """Why a tool has no result: the text, the code, and what else the answer says."""

    def __init__(self, message: str, *, code: str = "invalid_input", **more: Any):
        super().__init__(message)
        self.code, self.more = code, more


class Basket(NamedTuple):
    """The symbols to compare and their bars since a common start."""

    closes: Dict[str, pd.Series]  # by the time at which each bar opened
    forming: bool  # The last bar of some symbol is not over yet.
    group: Optional[str]
    anchor: Optional[str]  # the only symbol that the caller named, if its group was compared
    left_out: Dict[str, str]  # symbols without bars, and why
    warnings: List[str]


def run_relation(
    operation: str, request: RelationRequest, analyse: Callable[[Any, Basket], Dict[str, Any]], *, needed: int,
) -> Dict[str, Any]:
    """Load the bars of a request and hand them to an analysis."""
    def run() -> Dict[str, Any]:
        if problem := validate_historical_range(request.start, request.end):
            return {**problem, "operation": operation}
        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        try:
            gateway.ensure_connection()
            return analyse(request, _load_basket(request, min(needed, MAX_HISTORY_BARS), gateway))
        except MT5ConnectionError as exc:
            return build_error_payload(str(exc), code="mt5_connection_error", operation=operation)
        except Refusal as exc:
            return build_error_payload(str(exc), code=exc.code, operation=operation, **exc.more)

    return run_mt5_logged_operation(
        logger, operation=operation, symbols=request.symbols, group=getattr(request, "group", None),
        timeframe=request.timeframe, window_bars=request.window_bars, start=request.start, end=request.end, func=run,
    )


def needed_bars(request: Any) -> int:
    """A move needs one bar more than a price does."""
    return request.window_bars + (request.transform not in LEVELS)


def named(names: Iterable[str]) -> str:
    """The first few of some names, and how many more there are."""
    names = list(names)
    more = len(names) - _NAMES_IN_A_WARNING
    return ", ".join(names[:_NAMES_IN_A_WARNING]) + (f" and {more} more" if more > 0 else "")


def _group_members(symbols: Iterable[Any], path: str) -> List[str]:
    return [
        symbol.name for symbol in symbols if getattr(symbol, "visible", True) and _extract_group_path(symbol) == path
    ]


def _group_named(query: str, symbols: Iterable[Any]) -> str:
    """The one group that a path, or a part of one, means."""
    paths = {_extract_group_path(symbol) for symbol in symbols if getattr(symbol, "visible", True)}
    wanted = _normalize_group_path_query(query).lower()
    spelled = {path: _normalize_group_path_query(path).lower() for path in sorted(paths)}
    found = [path for path, text in spelled.items() if text == wanted] or [
        path for path, text in spelled.items() if wanted in text
    ]
    if len(found) == 1:
        return found[0]
    raise Refusal(
        f"{query!r} fits several groups: {named(found)}. Name one of them." if found
        else f"No visible symbol belongs to a group {query!r}.",
        code="symbol_group_error", details={} if found else {"available_groups": list(spelled)[:25]},
        remediation="Use symbols_list with list_mode=groups to see the groups.", related_tools=["symbols_list"],
    )


def _choose_symbols(
    request: RelationRequest, gateway: Any,
) -> tuple[List[str], Optional[str], Dict[str, str]]:
    """The broker's names of the symbols to compare, their group if one was asked for, and names that do not exist."""
    group = getattr(request, "group", None)
    allow_partial = getattr(request, "allow_partial", False)
    asked = list(dict.fromkeys(request.names))
    found = {name: resolve_public_symbol(name, gateway=gateway)[0] for name in asked}
    unknown = [name for name, symbol in found.items() if gateway.symbol_info(symbol) is None]
    names = list(dict.fromkeys(symbol for name, symbol in found.items() if name not in unknown))
    if unknown and not (allow_partial and len(names) > 1):
        similar = [row for name in unknown for row in symbol_suggestions_from_gateway(gateway, name, limit=3)]
        raise Refusal(
            f"The broker has no symbol {', '.join(unknown)}.", code="symbol_not_found",
            details={"missing_symbols": unknown, "did_you_mean": similar},
        )
    missing = dict.fromkeys(unknown, "The broker has no such symbol.")
    if len(names) == 1 and len(request.names) > 1:
        raise Refusal(f"Name at least two different symbols: {', '.join(request.names)} all mean {names[0]}.")
    if len(names) != 1 and not group:
        return names, None, missing
    symbols = gateway.symbols_get()
    if symbols is None:
        raise Refusal(f"MetaTrader did not list its symbols: {gateway.last_error()}", code="symbol_group_error")
    path = _group_named(group, symbols) if group else _extract_group_path(gateway.symbol_info(names[0]))
    members = list(dict.fromkeys([*names, *_group_members(symbols, path)]))
    if len(members) < 2:
        raise Refusal(
            f"The group {path} has fewer than two visible symbols. Name the symbols to compare.",
            code="symbol_group_error",
        )
    return members, path, missing


def _load_basket(request: RelationRequest, needed: int, gateway: Any) -> Basket:
    """Load the closes of all symbols since a time from which on every two of them share enough bars."""
    names, group, missing = _choose_symbols(request, gateway)
    if (most := getattr(request, "most_symbols", None)) and len(names) > most:
        raise Refusal(
            f"{request.method} takes at most {most} symbols, not {len(names)}. Name fewer, or use another method."
        )
    if (pairs := len(names) * (len(names) - 1) // 2) > MOST_PAIRS:
        raise Refusal(
            f"{len(names)} symbols make {pairs:,} pairs, and one call compares {MOST_PAIRS:,} at most. Name the "
            "symbols that matter to you.", code="candidate_limit_exceeded",
        )
    if (seconds := request.seconds(pairs)) > LONGEST_SECONDS:
        raise Refusal(
            f"max_lag={request.max_lag} would take about {seconds / 60:,.0f} minutes here, and one call may take "
            f"{LONGEST_SECONDS / 60:.0f}. Lower max_lag or window_bars{', or name fewer symbols' if pairs > 1 else ''}.",
            code="candidate_limit_exceeded",
        )
    if (bars := len(names) * request.window_bars) > MOST_BARS:
        raise Refusal(
            f"{len(names)} symbols with {request.window_bars:,} bars each are {bars:,} bars, and one call loads "
            f"{MOST_BARS:,} at most. Lower window_bars, or name fewer symbols.", code="history_request_too_large",
        )
    timeframe, empty = request.timeframe, set()
    begin = _parse_fetch_datetime_arg(request.start, timeframe=timeframe)[0] if request.start else None

    def load(symbol: str, count: int = 1, since: Optional[float] = None) -> pd.DataFrame:
        period = {"start": request.start, "range_selection": "last_n"} if request.start else {}
        if since is not None:
            period = {"start": format_epoch_utc(since)}
        try:
            bars = fetch_history_frame(
                symbol, timeframe, count, end=request.end, include_incomplete=request.include_incomplete, retry=False,
                **period,
            )
        except NoHistory:
            empty.add(symbol)
            raise
        if bars.empty:
            empty.add(symbol)
        if request.include_incomplete and request.end:
            _refuse_final_prices(bars, request)
        return bars

    history = load_shared_history(
        names, needed, load, seconds=TIMEFRAME_SECONDS[timeframe], earliest=begin.timestamp() if begin else -np.inf,
    )
    anchor = names[0] if group and request.names else None
    _check_failures(request, history.failures, history.bars, anchor, nothing=empty >= history.failures.keys())
    closes = {
        symbol: pd.Series(bars["close"].to_numpy(dtype=float), index=bars["time"].to_numpy(dtype=float), name=symbol)
        for symbol, bars in history.bars.items()
    }
    warnings = []
    if begin and any(series.index[0] < history.since for series in closes.values()):
        warnings.append(
            f"Only the bars since {format_epoch_utc(history.since, timespec='minutes')} are used, although the period "
            f"begins at {format_epoch_utc(begin.timestamp(), timespec='minutes')}. Raise window_bars to use more of "
            "them."
        )
    closes = {symbol: series[series.index >= history.since] for symbol, series in closes.items()}
    forming = request.include_incomplete and any(
        closed_bar_count(series.index, timeframe, broker_now_epoch()) < len(series) for series in closes.values()
    )
    warnings += _shares(request, closes) + loader_warnings(history.bars)
    return Basket(closes, forming, group, anchor, {**missing, **history.failures}, warnings)


def _refuse_final_prices(bars: pd.DataFrame, request: RelationRequest) -> None:
    """The bar that was forming at the end of a past period holds its final price by now, which nobody knew then."""
    timeframe = request.timeframe
    bound, _problem = _parse_fetch_datetime_arg(request.end, end_bound=True, timeframe=timeframe)
    asked = bar_completion_cutoff(request.end, bound).timestamp()
    known, complete = (closed_bar_count(bars["time"], timeframe, at) for at in (asked, broker_now_epoch()))
    if known < len(bars) == complete:
        raise Refusal(
            "Historical partial-candle values cannot be recovered from completed bars.",
            code="historical_partial_candle_unavailable",
            remediation="Use include_incomplete=false for historical analysis.",
        )


def _check_failures(
    request: RelationRequest, failures: Mapping[str, str], loaded: Mapping[str, Any], anchor: Optional[str], *,
    nothing: bool,
) -> None:
    """Refuse to compare only some of the symbols, unless the caller allows it."""
    if not failures:
        return
    if not loaded:
        raise Refusal(
            next(iter(failures.values())), code="no_data" if nothing else "data_fetch_failed",
            remediation="Choose a longer period, or one in which these markets were open." if nothing else None,
            **({"details": {"reasons": dict(failures)}} if len(failures) > 1 else {}),
        )
    if anchor in failures:
        raise Refusal(
            f"{anchor} cannot be compared with its group: {failures[anchor]}", code="anchor_symbol_missing",
        )
    if len(loaded) < 2 or not getattr(request, "allow_partial", False):
        raise Refusal(
            f"No usable bars for {named(failures)}.", code="symbol_set_incomplete", details={"reasons": dict(failures)},
            remediation=(
                "Leave them out, or set allow_partial=true to compare the others." if len(loaded) > 1
                else "Name other symbols to compare."
            ),
        )


def _shares(request: RelationRequest, closes: Mapping[str, pd.Series]) -> List[str]:
    """Name pairs that share fewer bars than wanted, and symbols that others share too few bars with."""
    wanted = needed_bars(request)
    few, busy = [], {}
    for first, second in combinations(closes, 2):
        shared = len(closes[first].index.intersection(closes[second].index))
        if shared < min(wanted, MAX_HISTORY_BARS):
            few.append(f"{first}-{second} ({max(0, shared - wanted + request.window_bars):,})")
        busy.update({symbol: None for symbol in (first, second) if shared < _MOSTLY_SHARED * len(closes[symbol])})
    warnings = []
    if few and not request.start:
        warnings.append(f"There are too few common bars for {request.window_bars:,} samples of {named(few)}.")
    if busy:
        warnings.append(
            f"{named(busy)} {'has' if len(busy) == 1 else 'have'} bars at times when others have none. Two symbols are "
            "compared only at times when both have a bar."
        )
    return warnings


def without_logarithm(transform: str) -> str:
    """Why bars are in common, but no samples."""
    other = "level" if transform == "log_level" else "diff"
    return f"Too many of these prices are zero or below for transform={transform}. Use transform={other}."


def shared_pairs(request: Any, basket: Basket, *, least: int) -> tuple[Dict[PairName, Pair], Dict[PairName, str]]:
    """Every two symbols at the times at which both have a bar, and why some pairs cannot be compared."""
    pairs, skipped = {}, {}
    least, seconds = max(3, least), TIMEFRAME_SECONDS[request.timeframe]
    for first, second in combinations(basket.closes, 2):
        prices, pair = pd.concat([basket.closes[first], basket.closes[second]], axis=1, join="inner"), None
        if len(prices) > 1:
            pair = compare(prices.index.to_numpy(), prices.to_numpy(), request.transform, seconds)
        known = pair.values[np.isfinite(pair.values).all(axis=1)] if pair else ()
        if pair and len(known) < least <= len(pair.values):
            skipped[first, second] = without_logarithm(request.transform)
        elif len(known) < least:
            skipped[first, second] = f"They have {len(known)} samples in common, and {least} are needed."
        elif (still := np.ptp(known, axis=0) == 0).any():
            skipped[first, second] = f"The price of {(first, second)[int(still.argmax())]} did not change."
        else:
            pairs[first, second] = pair
    return pairs, skipped


def require_results(basket: Basket, compared: Iterable[PairName], skipped: Mapping[PairName, str]) -> None:
    """Refuse an answer without any pair, or without the symbol that the caller named."""
    anchor = basket.anchor
    if any(anchor is None or anchor in pair for pair in compared):
        return
    reasons = {"-".join(pair): reason for pair, reason in skipped.items() if anchor is None or anchor in pair}
    first, reason = next(iter(reasons.items()))
    too_few = any("samples" in reason for reason in reasons.values())
    raise Refusal(
        f"No pair{f' with {anchor}' if anchor else ''} can be compared. {first}: {reason}",
        code="insufficient_overlap" if too_few else "test_failed",
        remediation=MORE_BARS if too_few else None,
        **({"details": {"reasons": reasons}} if len(reasons) > 1 else {}),
    )


def surroundings(
    request: RelationRequest, basket: Basket, times: Iterable[float], context: Mapping[str, Any], *,
    skipped: Optional[Mapping[PairName, str]] = None, warnings: Iterable[str] = (),
) -> Dict[str, Any]:
    """The end of every answer: what holds for all of it, what is missing, and what to know about it.

    ``times`` are those of the first and the last sample.
    """
    warnings, reasons = list(warnings), []
    pairs = {"-".join(pair): reason for pair, reason in (skipped or {}).items()}
    for what, missing in (("Left out", basket.left_out), ("Not compared", pairs)):
        for reason in dict.fromkeys(missing.values()):
            names = [name for name, why in missing.items() if why == reason]
            reasons.append({"reason": reason, "names": names})
            warnings.append(f"{what}: {named(names)}. {reason}")
    warnings += basket.warnings
    quality = {"status": "partial", "symbols_left_out": len(basket.left_out), "pairs_left_out": len(pairs)}
    return {
        "context": {
            "timeframe": request.timeframe,
            # The members of a group depend on what the terminal shows, and a page of pairs need not name them all.
            **({"group": basket.group, "group_symbols": list(basket.closes)} if basket.group else {}),
            **period(times, request.timeframe),
            **({"forming_candle_status": "included"} if basket.forming else {}), **context,
        },
        **({"data_quality": {**quality, **({"reasons": reasons} if request.is_full else {})}} if reasons else {}),
        **({"warnings": warnings} if warnings else {}),
    }


def pair_rows(request: BasketRequest, rows: List[Dict[str, Any]], *, limit: Optional[int]) -> Dict[str, Any]:
    """One page of the rows. The full answer also says when the first and the last sample of each pair were."""
    page = []
    for row in rows[request.offset:][:limit]:
        shown = {name: value for name, value in row.items() if name != "times"}
        page.append({**shown, **period(row["times"], request.timeframe)} if request.is_full else shown)
    return {
        "items": page,
        "pagination": build_pagination_meta(total=len(rows), returned=len(page), offset=request.offset, limit=limit),
    }


def period(times: Iterable[float], timeframe: str) -> Dict[str, Any]:
    """When the first bar of some samples opened, and when the last one closed. One that is still forming ends now."""
    times = list(times)
    ends = min(times), min(bar_close_epoch(max(times), timeframe), broker_now_epoch())
    return dict(zip(("period_start", "period_end"), (format_epoch_utc(at, timespec="minutes") for at in ends)))


def rounded(value: Optional[float], digits: int = 4) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def rounded_p(value: float) -> float:
    return round_significant(value, 3)
