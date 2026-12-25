"""Rank symbols by how far they moved beyond the move that they have in common.

Prices are compared at the times at which all symbols have a bar. So the momentum of a symbol is its real change, with
nights and weekends, and that of all others covers the same time.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from functools import partial
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

from mtdata.analytics.requests import MarketRelativeStrengthRequest
from mtdata.shared.symbol_catalog import _normalize_group_path_query

from ..core.trading.validation import snapshot_unavailable_error
from ..services.data_service import fetch_history_frame
from ..shared.constants import TIMEFRAME_SECONDS
from ..shared.symbols import is_probably_forex_symbol
from ..utils.coercion import observed_bar_count, round_significant
from ..utils.freshness import format_age_seconds
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import MT5ConnectionError, broker_now_epoch, match_symbol_name
from ..utils.quote import (
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ..utils.statistics import sample_mean
from ..utils.time import bar_close_epoch, format_epoch_utc
from ..utils.time_of_day import broker_clock
from .engine_common import _mapping
from .market_scan import _PAUSES_FOR_LATE_BARS
from .return_scenarios import cover_same_period, history_warnings, shared_returns

_DAY = 86_400
# Newest bars that end within this many seconds, or one bar, are of the same time. Calm symbols lack some minutes.
_SAME_END_SECONDS = 600
# No symbol makes the others load more than this many bars, or a week of them. For 100 hourly bars, a stock needs three
# weeks, in which a coin has 500. For 300 minutes on a Monday morning, it needs those since Thursday.
_MOST_BARS_PER_SYMBOL = 5_000
_NAMES_IN_A_WARNING = 10


class _Universe(NamedTuple):
    candidates: List[str]
    benchmark: Optional[str]
    warnings: List[str]


def _error(message: str, code: str, **details: Any) -> Dict[str, Any]:
    return {"success": False, "error": message, "error_code": code, **details}


def _names(symbols: Iterable[str]) -> str:
    listed = list(symbols)
    more = len(listed) - _NAMES_IN_A_WARNING
    return ", ".join(listed[:_NAMES_IN_A_WARNING]) + (f" and {more} more" if more > 0 else "")


def _choose_universe(request: MarketRelativeStrengthRequest, symbols: Iterable[Any]) -> _Universe | Dict[str, Any]:
    """Find the symbols of a request in the broker's list, or say what is wrong with it."""
    catalog = {name: row for row in map(_mapping, symbols) if (name := str(row.get("name") or "").strip())}
    requested = list(dict.fromkeys(item.strip() for item in str(request.symbols or "").split(",") if item.strip()))
    found = {item: match_symbol_name(item, catalog) for item in requested}
    unknown = [item for item, name in found.items() if name is None]
    warnings = [f"Not in the broker's list, and left out: {_names(unknown)}."] if unknown else []
    benchmark = None
    if wanted := str(request.benchmark or "").strip():
        found[wanted] = benchmark = match_symbol_name(wanted, catalog)
        if benchmark is None:
            return _error(
                f"The broker has no symbol {wanted!r} to compare with.", "benchmark_not_found", benchmark=wanted,
                remediation="Use symbols_list to look up its name.",
            )
    translated = [f"{item} as {name}" for item, name in found.items() if name and item.upper() != name.upper()]
    if translated:
        warnings.append(f"Read {_names(translated)}.")
    if requested:
        candidates = list(dict.fromkeys(name for item in requested if (name := found[item]) and name != benchmark))
        if not candidates and not unknown:
            return _error(
                f"{benchmark} cannot be compared with itself.", "insufficient_data",
                remediation="Name another symbol, or another benchmark.",
            )
        if not candidates:
            return _error(
                "The broker has none of the requested symbols.", "symbol_not_found", missing_symbols=unknown,
                remediation="Use symbols_list to look up their names.",
            )
        if len(candidates) > request.max_symbols:
            return _error(
                f"{len(candidates)} symbols are requested, but max_symbols is {request.max_symbols}.",
                "candidate_limit_exceeded", remediation="Raise max_symbols or request fewer symbols.",
            )
        return _Universe(candidates, benchmark, warnings)

    group = _normalize_group_path_query(request.group or "").lower()
    paths = {name: str(row.get("path") or "").strip() for name, row in catalog.items()}
    matching = [name for name, path in paths.items() if group in _normalize_group_path_query(path).lower()]
    if group and not matching:
        return _error(
            f"No symbol group matched {request.group!r}.", "symbol_group_error", requested_group=request.group,
            available_groups=sorted({path for path in paths.values() if path})[:25],
            remediation="Use symbols_list to look up the groups, and retry with a part of a group's name.",
            related_tools=["symbols_list"],
        )
    candidates = [
        name for name in matching
        if name != benchmark and (request.universe != "visible" or catalog[name].get("visible"))
    ]
    if len(candidates) > request.max_symbols:
        # Markets that were quoted within the last hour before the newest quote are open.
        quoted = {name: float(catalog[name].get("time") or 0) for name in candidates}
        open_since = max(quoted.values()) - 3_600
        candidates.sort(key=lambda name: quoted[name] < open_since)
        warnings.append(
            f"{len(candidates)} symbols match, and only {request.max_symbols} of them are compared, open markets first. "
            "max_symbols allows more."
        )
    return _Universe(candidates[:request.max_symbols], benchmark, warnings)


def _load_histories(
    symbols: Iterable[str], load: Callable[[str], pd.DataFrame],
) -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Load the bars of all symbols, and say why some have none.

    Nobody waits for the bars of one symbol while others can be read. If some are missing, MetaTrader is asked again
    for all of these at the end.
    """
    histories: Dict[str, pd.DataFrame] = {}
    failures: Dict[str, str] = {}
    late = list(symbols)
    for pause in (0.0, *_PAUSES_FOR_LATE_BARS):
        if not late:
            break
        time.sleep(pause)
        asked, late = late, []
        for symbol in asked:
            try:
                bars = load(symbol)
            except MT5ConnectionError:
                raise  # Every symbol would fail with it.
            except (RuntimeError, ValueError, OSError) as exc:
                failures[symbol] = str(exc)
                late.append(symbol)
                continue
            failures.pop(symbol, None)
            histories[symbol] = bars
            if bars.empty or bars.attrs.get("newest_bars_missing"):
                late.append(symbol)
    return {symbol: bars for symbol, bars in histories.items() if not bars.empty}, failures


def _ending_together(ends: Mapping[str, float], seconds: int, enough: int) -> set[str]:
    """The symbols with the newest bars. If these are too few to compare, the largest group whose bars end together.

    At night and on weekends, most symbols can be closed. Those that trade are of more use.
    """
    tolerance = max(seconds, _SAME_END_SECONDS)
    if seconds == _DAY and (broker_clock(max(ends.values()) - _DAY) // _DAY + 3) % 7 >= 5:
        # All of Monday, the newest daily bar of a coin is that of Sunday, and that of all other markets the one of Friday.
        tolerance += 2 * _DAY
    groups = [
        {symbol for symbol, end in ends.items() if newest - tolerance <= end <= newest}
        for newest in sorted(set(ends.values()), reverse=True)
    ]
    return groups[0] if len(groups[0]) >= enough else max(groups, key=len)


def _spoilers(histories: Mapping[str, pd.DataFrame], needed: int, keep: Optional[str]) -> List[str]:
    """Name the symbols without which the others share enough bars, those that cost the most of them first."""
    rows = pd.concat(
        {symbol: pd.Series(True, index=bars["time"].to_numpy()) for symbol, bars in histories.items()}, axis=1,
    ).notna()
    out: List[str] = []
    while rows.all(axis=1).sum() < needed and rows.shape[1] > 2:
        missing = ~rows.drop(columns=keep) if keep else ~rows
        alone = missing[(~rows).sum(axis=1) == 1].sum()
        worst = (alone if alone.max() > 0 else missing.sum()).idxmax()
        out.append(worst)
        rows = rows.drop(columns=worst)
    return out


def _common_move(others: np.ndarray, fitted: int) -> np.ndarray:
    """First principal component of the other symbols, each in units of its own usual move.

    A plain average removes nothing from a list of forex pairs, because half of them rise when the dollar falls. In 60
    hourly bars after the fit, this component removed 49% of the variance of nine pairs (the average: -2%), and 36% of
    that of 13 markets (13%).
    """
    recent = others[-fitted:]
    sizes = recent.std(axis=0, ddof=1)
    moving = sizes > 0
    if not moving.any():
        return np.zeros(len(others))
    scaled = others[:, moving] / sizes[moving]
    recent = scaled[-fitted:]
    return scaled @ np.linalg.svd(recent - recent.mean(axis=0), full_matrices=False)[2][0]


def _strength(own: np.ndarray, common: np.ndarray, request: MarketRelativeStrengthRequest) -> Dict[str, Any]:
    """The move of a symbol over each horizon, what is left of it without the common move, and the score."""
    fitted = request.volatility_lookback
    variance = common[-fitted:].var(ddof=1)
    beta = np.cov(own[-fitted:], common[-fitted:])[0, 1] / variance if variance > 0 else 0.0
    rest = own - beta * common
    size = rest[-fitted:].std(ddof=1)
    score = sum(
        weight * rest[-horizon:].sum() / max(size * math.sqrt(horizon), 1e-12)
        for horizon, weight in zip(request.horizons, request.weights)
    )

    def percent(moves: np.ndarray) -> Dict[str, float]:
        return {str(horizon): round(100 * math.expm1(moves[-horizon:].sum()), 3) for horizon in request.horizons}

    return {
        "score": score, "momentum_pct": percent(own), "residual_momentum_pct": percent(rest), "beta": beta,
        "volatility_pct": 100 * size,
    }


def _read_quote(gateway: Any, symbol: str) -> tuple[Dict[str, Any], Optional[float]]:
    """How good the quote of a symbol is, and the spread in percent if one could trade on it."""
    try:
        raw = gateway.symbol_info_tick(symbol)
    except Exception:
        raw = None
    tick, source = resolve_quote_tick(gateway, symbol, raw, now_epoch=broker_now_epoch())
    quality = build_tick_freshness_context(symbol, tick_epoch=tick_epoch(tick), now_epoch=broker_now_epoch())
    quality.update(source)
    bid, ask = tick_value(tick, "bid"), tick_value(tick, "ask")
    enforce_quote_execution_readiness(
        quality, bid=bid, ask=ask, quote_source_conflict=quality.get("quote_source_conflict"),
    )
    live = quality.get("usable_for_live_trading") is True
    return quality, compute_spread_metrics(bid, ask)["spread_pct"] if live else None


def _why_filtered(request: MarketRelativeStrengthRequest, spread: Optional[float], ticks: Optional[int]) -> Optional[str]:
    if request.max_spread_pct is not None and (spread is None or spread > request.max_spread_pct):
        return "no live spread for max_spread_pct" if spread is None else "spread above max_spread_pct"
    if request.min_tick_volume is not None and (ticks is None or ticks < request.min_tick_volume):
        return "no tick count for min_tick_volume" if ticks is None else "fewer ticks than min_tick_volume"
    return None


def _breadth(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Which share of the symbols rose, or stands above an average of its last closes."""
    return {
        "rose": {
            horizon: round(float(np.mean([row["momentum_pct"][horizon] > 0 for row in rows])), 2)
            for horizon in rows[0]["momentum_pct"]
        },
        **{name: round(float(np.mean([row[name] for row in rows])), 2) for name in ("above_sma20", "above_sma50")},
    }


def _shown(row: Dict[str, Any], detail: str, *, benchmark: bool) -> Dict[str, Any]:
    fields = ["symbol", "rank", "score"]
    if detail != "summary":
        fields += ["momentum_pct", "residual_momentum_pct", "spread_pct"]
    if detail in ("standard", "full"):
        fields += ["volatility_pct", "tick_volume", "above_sma20", "above_sma50", *(["beta"] if benchmark else [])]
    if detail == "full":
        fields += ["quote_quality"]
    return {name: row[name] for name in fields if row.get(name) not in (None, {})}


def rank_relative_strength(request: MarketRelativeStrengthRequest, gateway: Any) -> Dict[str, Any]:  # noqa: C901
    """Compare symbols with each other, or with a benchmark, over several horizons."""
    symbols = gateway.symbols_get()
    if symbols is None:
        return snapshot_unavailable_error(gateway, snapshot="symbols", context="select the relative-strength universe")
    universe = _choose_universe(request, symbols)
    if isinstance(universe, dict):
        return universe
    benchmark, warnings = universe.benchmark, list(universe.warnings)
    seconds, now = TIMEFRAME_SECONDS[request.timeframe], broker_now_epoch()
    needed = max(request.volatility_lookback, *request.horizons)
    count = max(100, math.ceil(1.5 * needed) + 1)
    skipped: Dict[str, str] = {}

    def leave_out(names: Iterable[str], reason: str, *, warn: bool = True) -> None:
        if names := list(names):
            skipped.update(dict.fromkeys(names, reason))
            if warn:
                warnings.append(f"Left out for {reason}: {_names(names)}.")

    def fetch(symbol: str, bars: int) -> pd.DataFrame:
        return fetch_history_frame(symbol, request.timeframe, bars, end=request.as_of, retry=False, gateway=gateway)

    histories, failures = _load_histories(
        [*universe.candidates, *([benchmark] if benchmark else [])], partial(fetch, bars=count),
    )
    leave_out(failures, "bars that could not be loaded or used")
    leave_out(
        [symbol for symbol, bars in histories.items() if len(bars) <= needed], f"fewer than {needed + 1} bars",
    )
    longest = seconds * max(_MOST_BARS_PER_SYMBOL, 7 * _DAY // seconds, 10 * count)
    leave_out(
        [
            symbol for symbol, bars in histories.items()
            if symbol not in skipped and bars["time"].iloc[-1] - bars["time"].iloc[0] > longest
        ],
        "bars that are too far apart",
    )
    histories = {symbol: bars for symbol, bars in histories.items() if symbol not in skipped}
    if benchmark and benchmark not in histories:
        return _error(
            f"The benchmark {benchmark} cannot be compared with: {failures.get(benchmark, skipped.get(benchmark))}.",
            "benchmark_history_unavailable", benchmark=benchmark,
        )

    ends = {
        symbol: bar_close_epoch(bars["time"].iloc[-1], request.timeframe)
        for symbol, bars in histories.items() if symbol != benchmark
    }
    together = _ending_together(ends, seconds, 1 if benchmark else 2) if ends else set()
    if together:
        latest = max(ends[symbol] for symbol in together)
        leave_out([symbol for symbol in ends if symbol not in together], (
            f"newest bars that did not end around {format_epoch_utc(latest, timespec='minutes')}, like those of the others"
        ))
    quotes = {}
    for symbol in sorted(together, key=universe.candidates.index):
        quality, spread = ({}, None) if request.as_of else _read_quote(gateway, symbol)
        bars = histories[symbol]
        ticks = observed_bar_count(bars["tick_volume"].iloc[-1]) if "tick_volume" in bars else None
        if reason := _why_filtered(request, spread, ticks):
            leave_out([symbol], reason, warn=False)
        else:
            quotes[symbol] = {"quote_quality": quality, "spread_pct": spread, "tick_volume": ticks}

    compared = {symbol: histories[symbol] for symbol in [*quotes, *([benchmark] if benchmark else [])]}
    if len(compared) < 2:
        return _nothing_left(request, skipped, warnings)
    compared = cover_same_period(compared, count, seconds, fetch)
    spoilers = _spoilers(compared, needed + 1, benchmark)
    leave_out(spoilers, "trading hours that leave too few shared bars")
    compared = {symbol: bars for symbol, bars in compared.items() if symbol not in spoilers}
    returns = shared_returns(compared)
    if len(returns) < needed:
        return _error(
            f"The symbols share only {len(returns)} bars in which their prices can be compared, and {needed} are needed.",
            "insufficient_data", remediation="Compare symbols with similar trading hours, or use longer bars.",
        )
    late = [symbol for symbol, bars in compared.items() if bars.attrs.get("newest_bars_missing") == "many"]
    if late:
        warnings.append(f"Recent bars may still be loading, so try again in a few seconds: {_names(late)}.")
    warnings += history_warnings({symbol: bars for symbol, bars in compared.items() if symbol not in late})
    busiest = max(int((bars["time"] > returns.index[0][0]).sum()) for bars in compared.values())
    if len(returns) < 0.9 * busiest:
        warnings.append(
            "The symbols trade at different hours. Only the bars they share are used, so one bar can span a night or weekend."
        )

    rows = []
    moves = returns.to_numpy()
    for symbol in [name for name in compared if name != benchmark]:
        own = returns.columns.get_loc(symbol)
        common = (
            returns[benchmark].to_numpy() if benchmark
            else _common_move(np.delete(moves, own, axis=1), request.volatility_lookback)
        )
        closes = compared[symbol]["close"].to_numpy(dtype=float)
        rows.append({
            "symbol": symbol, **_strength(moves[:, own], common, request), **quotes[symbol],
            **{f"above_sma{size}": bool(closes[-1] > sample_mean(closes[-size:])) for size in (20, 50)},
        })
    scores = pd.Series([row["score"] for row in rows]).round(9)
    ranks = scores.rank(ascending=False, method="min").astype(int)
    for row, rank in zip(rows, ranks, strict=True):
        row.update(rank=int(rank), score=round(row["score"], 2), beta=round(row["beta"], 2))
        for name in ("volatility_pct", "spread_pct"):
            row[name] = row[name] and round_significant(row[name], 3)
    rows.sort(key=lambda row: row["rank"])
    tied = len(rows) > 1 and ranks.nunique() == 1
    if tied:
        warnings.append("All symbols have the same score, so none leads.")

    shown = 0 if tied else min(request.limit, len(rows))
    laggards = shown // 2
    starts, last = returns.index.get_level_values("start"), returns.index.get_level_values("end")[-1]
    closed = partial(bar_close_epoch, timeframe=request.timeframe)
    if not request.as_of and now - closed(last) > 2 * seconds:
        warnings.append(
            f"The newest bar that all of them have closed {format_age_seconds(now - closed(last))} ago. A market may be "
            "closed."
        )
    if not_live := [symbol for symbol, quote in quotes.items() if not request.as_of and quote["spread_pct"] is None]:
        warnings.append(f"No live quote: {_names(not_live)}.")
    answer: Dict[str, Any] = {
        "success": True,
        "status": "tied" if tied else "compared" if len(rows) == 1 else "ranked",
        "timeframe": request.timeframe,
        "leaders": [_shown(row, request.detail, benchmark=bool(benchmark)) for row in rows[:shown - laggards]],
        "laggards": [_shown(row, request.detail, benchmark=bool(benchmark)) for row in rows[len(rows) - laggards:]],
        "symbols_ranked": len(rows),
        "compared_with": benchmark or "the common move of the others",
        "window": {
            "until": format_epoch_utc(closed(last), timespec="minutes"),
            "since": {
                str(horizon): format_epoch_utc(closed(starts[-horizon]), timespec="minutes") for horizon in request.horizons
            },
        },
        # Half of the pairs with the dollar rise when it falls, so for forex a share of rising symbols says nothing.
        **({"breadth": _breadth(rows)} if len(rows) > 1 and not all(map(is_probably_forex_symbol, quotes)) else {}),
    }
    if request.detail in ("standard", "full") and skipped:
        answer["skipped"] = [
            {"symbol": symbol, "reason": failures.get(symbol, reason)} for symbol, reason in skipped.items()
        ]
    if warnings:
        answer["warnings"] = warnings
    return answer


def _nothing_left(request: MarketRelativeStrengthRequest, skipped: Mapping[str, str], warnings: List[str]) -> Dict[str, Any]:
    """Answer a request whose filters or whose data leave no two symbols to compare."""
    reasons = "; ".join(f"{reason} ({number})" for reason, number in Counter(skipped.values()).most_common())
    if request.max_spread_pct is None and request.min_tick_volume is None:
        return _error(
            f"Fewer than two symbols can be compared. Left out: {reasons or 'none'}.", "insufficient_data",
            remediation="Name more symbols, or one symbol with a benchmark.", **({"warnings": warnings} if warnings else {}),
        )
    return {
        "success": True, "status": "no_matches", "timeframe": request.timeframe, "leaders": [], "laggards": [],
        "message": f"Fewer than two symbols are left to compare. Left out: {reasons}.",
        **({"warnings": warnings} if warnings else {}),
    }
