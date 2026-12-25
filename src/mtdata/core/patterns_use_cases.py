"""Runs the searches of a pattern request and puts what they find into one table."""

from __future__ import annotations

from datetime import datetime
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..patterns.candlestick import select_patterns
from ..patterns.common import WINDOW_BARS, data_quality_warnings
from ..services.data_service import (
    NoHistory,
    fetch_history_frame,
    history_with_warmup,
)
from ..services.data_service.query import _parse_fetch_datetime_arg
from ..shared.constants import TIMEFRAME_SECONDS
from ..shared.output_contract import attach_completed_bar_input_policy
from ..utils.coercion import parse_bool_like
from ..utils.denoise import apply_denoise, consume_denoise_warnings
from ..utils.freshness import completed_bar_freshness_fields
from ..utils.mt5 import (
    broker_now,
    get_symbol_info_cached,
    resolve_public_symbol,
    symbol_price_digits_optional,
)
from ..utils.time import _format_time_minimal
from ..utils.volume_profile import annotate_level_confluence, profile_level_rows
from .level_inputs import level_error
from .mt5_gateway import mt5_connection_error
from .patterns_engines import find_chart_patterns
from .patterns_requests import DEFAULT_LOOKBACK, MAX_LOOKBACK, PatternsDetectRequest
from .patterns_rows import (
    FRESH_BREAK_BARS,
    Row,
    candlestick_rows,
    elliott_rows,
    first_rows,
    fractal_rows,
    harmonic_rows,
    in_order,
    levels_in_order,
    nearest_levels,
    table,
    window,
)
from .patterns_settings import (
    ModeSettings,
    PatternsError,
    read_settings,
    read_smoothing,
    searched_timeframes,
)
from .volume_profile import compute_volume_profile_payload

_LABELS = {
    "all": "patterns", "candlestick": "candlestick patterns", "classic": "chart patterns",
    "harmonic": "harmonic patterns", "elliott": "Elliott waves", "fractal": "fractal levels",
}


def run_patterns_detect(request: PatternsDetectRequest, gateway: Any) -> Dict[str, Any]:
    """Search every mode on every timeframe of the request. A part that fails is named beside what the others found."""
    try:
        settings = read_settings(request.mode, request.config)
        smoothing = read_smoothing(request.denoise)
        timeframes = searched_timeframes(request, settings)
        names, unknown = _candlestick_names(request)
        if (problem := mt5_connection_error(gateway)) is not None:
            return problem
        symbol, symbol_input = resolve_public_symbol(request.symbol, gateway=gateway)
        request = request.model_copy(update={"symbol": symbol})
        answer = _search(request, settings, smoothing, timeframes, names)
    except PatternsError as exc:
        return exc.payload
    if symbol_input is not None:
        answer["symbol_input"] = symbol_input
    if unknown:
        answer["warnings"].append(f"Unknown candlestick patterns were skipped: {', '.join(unknown)}.")
    if smoothing:
        answer["effective_denoise"] = {key: smoothing[key] for key in ("method", "params", "causality")}
        if smoothing["causality"] == "zero_phase":
            answer["warnings"].append(
                "Zero-phase smoothing uses later bars, too, so older patterns can change or disappear with every new bar."
            )
    if not answer["warnings"]:
        del answer["warnings"]
    answer = attach_completed_bar_input_policy(answer)
    if answer.get("failed_items") and not request.allow_partial:
        answer.update(
            success=False,
            error="Some searches failed, see failed_items, and allow_partial=false asks for all of them.",
            error_code="patterns_partial_failure",
        )
    return answer


def _candlestick_names(request: PatternsDetectRequest) -> Tuple[List[str], List[str]]:
    """The candlestick patterns to search, and names that do not exist."""
    names, unknown = select_patterns(request.whitelist, request.robust_only)
    if not names:
        raise PatternsError(
            f"No candlestick pattern matches whitelist '{request.whitelist}'"
            f"{' and robust_only' if request.robust_only else ''}.",
            code="unsupported_detector",
            valid_values={"whitelist": sorted(name.upper() for name in select_patterns(None, request.robust_only)[0])},
        )
    return names, unknown


def _moment(text: str, timeframe: str, *, is_end: bool = False) -> datetime:
    moment, problem = _parse_fetch_datetime_arg(text, end_bound=is_end, timeframe=timeframe)
    if moment is None:
        raise RuntimeError(problem)
    return moment


def load_bars(
    request: PatternsDetectRequest, timeframe: str, smoothing: Optional[Dict[str, Any]], before: int
) -> pd.DataFrame:
    """The closed bars whose patterns are listed, and ``before`` earlier ones that show the detectors where long
    patterns began. ``attrs["first"]`` is the place of the first one that counts."""
    symbol, end = request.symbol, request.end
    asked = request.lookback or (None if request.start else DEFAULT_LOOKBACK)  # None is the whole period
    since = whole_period = None
    if request.start:
        since = _moment(request.start, timeframe)
        until = _moment(end, timeframe, is_end=True) if end else broker_now()
        # A period that can have too many bars is not loaded as a whole: the newest ones show whether it has
        if asked is None and (until - since).total_seconds() <= MAX_LOOKBACK * TIMEFRAME_SECONDS[timeframe]:
            whole_period = request.start
    df, first = history_with_warmup(
        partial(fetch_history_frame, symbol, timeframe), asked or MAX_LOOKBACK, before, start=whole_period, end=end
    )
    notes = list(df.attrs.get("warnings") or [])
    if since is not None:
        earlier = int((df["time"] < since.timestamp()).sum())
        if whole_period or earlier >= first:
            first = earlier
        elif asked:
            notes.append(f"Only the last {asked} bars since {request.start} are searched, because of lookback.")
        else:
            raise PatternsError(
                f"The period has more than {MAX_LOOKBACK:,} {timeframe} bars, the most that are searched at once. "
                "Use a shorter period or a longer timeframe."
            )
    if first >= len(df):
        raise NoHistory(f"No data is available for {symbol} {timeframe} in the requested range: it has no closed bar.")
    if asked and not first and len(df) < asked:
        notes.append(f"MT5 has only {len(df)} {timeframe} bars of {symbol}, not {asked}.")
    if smoothing:
        try:
            apply_denoise(df, smoothing)
        except (RuntimeError, ValueError) as exc:
            raise PatternsError(
                str(exc), code="denoise_failed",
                remediation="Choose another method of denoise_list_methods, or leave out denoise.",
            ) from exc
        notes += consume_denoise_warnings(df)
    notes += data_quality_warnings(
        df, symbol=symbol, timeframe_seconds=float(TIMEFRAME_SECONDS[timeframe]), first=first
    )
    df.attrs.update(
        warnings=list(dict.fromkeys(notes)),
        first=first,
        timeframe=timeframe,
        price_digits=symbol_price_digits_optional(get_symbol_info_cached(symbol)),
    )
    return df


def _search(
    request: PatternsDetectRequest,
    settings: Dict[str, ModeSettings],
    smoothing: Optional[Dict[str, Any]],
    timeframes: List[str],
    names: List[str],
) -> Dict[str, Any]:
    before = max(WINDOW_BARS, *(getattr(own.detector, "max_pattern_span_bars", 0) for own in settings.values()))
    frames: Dict[str, pd.DataFrame] = {}
    found: Dict[str, List[Row]] = {mode: [] for mode in settings}
    facts: Row = {}
    failed: List[Row] = []
    reasons: List[Exception] = []
    for timeframe in timeframes:
        try:
            frames[timeframe] = load_bars(request, timeframe, smoothing, before)
        except (RuntimeError, ValueError) as exc:
            reasons.append(exc)
            failed.append({"timeframe": timeframe, "error": str(exc)})
    # The last daily or weekly close can be days old, so all distances run from the newest one
    price = max(((frame["time"].iloc[-1], frame["close"].iloc[-1]) for frame in frames.values()), default=(0.0, 0.0))[1]
    for mode, own in settings.items():
        for timeframe, frame in frames.items():
            try:
                rows, facts = _find(request, mode, frame, own, float(price), names)
            except Exception as exc:
                reasons.append(exc)
                failed.append({"timeframe": timeframe, "mode": mode, "error": str(exc) or type(exc).__name__})
            else:
                found[mode] += [{"mode": mode, "timeframe": timeframe, **row} for row in rows]
    if len(reasons) == len(timeframes) - len(frames) + len(frames) * len(settings):
        raise _as_answer(reasons[0])
    return _answer(request, frames, float(price), found, facts, failed)


def _find(
    request: PatternsDetectRequest, mode: str, frame: pd.DataFrame, own: ModeSettings, price: float, names: List[str]
) -> Tuple[List[Row], Row]:
    """The patterns of one mode on one timeframe, and what else the answer says about their search."""
    if mode == "candlestick":
        return candlestick_rows(frame, names), {}
    if mode == "classic":
        return find_chart_patterns(
            request.symbol, frame, own.detector, own.options, price, request.engine, request.ensemble
        )
    if mode == "harmonic":
        return harmonic_rows(frame, own.detector, price), {}
    if mode == "elliott":
        return elliott_rows(frame, own.detector), {}
    rows = fractal_rows(frame, own.detector, price)
    if parse_bool_like(own.options.get("volume_profile", False)) is not True:
        return rows, {}
    return _compare_with_volume(request, rows, own.options)


def _compare_with_volume(
    request: PatternsDetectRequest, rows: List[Row], options: Dict[str, Any]
) -> Tuple[List[Row], Row]:
    """Fractal levels with the nearest level of a volume profile, and this profile."""
    profile = compute_volume_profile_payload(
        symbol=request.symbol,
        start=request.start,
        end=request.end,
        source=options.get("volume_profile_source", "auto"),
        price_source="mid",
        volume_source="auto",
        bucket_count=80,
        max_buckets=120,
        value_area_pct=70.0,
        max_tick_window_days=options.get("volume_profile_max_tick_window_days", 1),
        max_ticks=options.get("volume_profile_max_ticks", 50_000),
        max_m1_bars=50_000,
        detail="compact",
        round_prices=False,
    )
    facts: Row = {"volume_profile": profile}
    if profile.get("success") is not True or profile.get("error"):
        return rows, facts
    rows = annotate_level_confluence(
        rows,
        profile_level_rows(profile),
        tolerance_points=float(options.get("volume_profile_tolerance_points", 25.0)),
        price_point=profile.get("price_point"),
    )
    for row in rows:
        near = row.setdefault("volume_profile_confluence", None) or {}
        row["volume_profile_level"] = near.get("level") if near.get("within_tolerance") else None
    compared = [
        row["volume_profile_confluence"]["within_tolerance"]
        for row in rows
        if _is_listed(request, row) and "within_tolerance" in (row["volume_profile_confluence"] or {})
    ]
    return rows, {**facts, "n_volume_profile_compared": len(compared), "n_volume_profile_confluences": sum(compared)}


def _as_answer(reason: Exception) -> PatternsError:
    """The error of a request that found nothing because every search failed."""
    text = str(reason)
    if isinstance(reason, PatternsError):
        return reason
    if isinstance(reason, RuntimeError) and "not found" in text:
        return PatternsError(text, code="symbol_not_found")
    if isinstance(reason, RuntimeError):
        return PatternsError(text, payload=level_error("patterns_detect", reason))
    if not isinstance(reason, ValueError):
        raise reason
    if "need at least" in text:
        return PatternsError(text, code="insufficient_data", remediation="Use a shorter timeframe, which has more bars.")
    return PatternsError(text)


def _is_listed(request: PatternsDetectRequest, row: Row) -> bool:
    return request.include_completed or not row["hidden"]


def _chosen_rows(request: PatternsDetectRequest, listed: Dict[str, List[Row]], price: float) -> List[Row]:
    """The first rows of every mode, or all of them. Those of several modes are sorted together, latest first."""
    chosen: List[Row] = []
    limit = request.shown_rows
    for mode, rows in listed.items():
        rows = levels_in_order(rows, price) if mode == "fractal" else in_order(rows)
        if limit and (limit < len(rows) or request.detail != "full"):
            rows = nearest_levels(rows, price, limit) if mode == "fractal" else first_rows(rows, limit)
        chosen += rows
    return in_order(chosen) if len(listed) > 1 else chosen


def _answer(
    request: PatternsDetectRequest,
    frames: Dict[str, pd.DataFrame],
    price: float,
    found: Dict[str, List[Row]],
    facts: Row,
    failed: List[Row],
) -> Dict[str, Any]:
    """One table of patterns, and which bars were searched. A scan tells that for every timeframe."""
    is_scan = request.mode == "all" or request.timeframe is None and request.mode == "elliott"
    listed = {mode: [row for row in rows if _is_listed(request, row)] for mode, rows in found.items()}
    count = sum(map(len, listed.values()))
    hidden = sum(map(len, found.values())) - count
    chosen = _chosen_rows(request, listed, price)
    first = next(iter(frames))
    digits = frames[first].attrs["price_digits"]

    out: Dict[str, Any] = {
        "success": True,
        "symbol": request.symbol,
        **({} if is_scan else {"timeframe": first}),
        "mode": request.mode,
        "last_close": round(price, 8 if digits is None else digits),
        "n_patterns": count,
        **({"patterns_shown": len(chosen)} if len(chosen) < count and request.detail != "summary" else {}),
        **({"hidden_patterns": hidden} if hidden else {}),
    }
    if request.detail != "summary":
        # Without columns that would say the same in every row
        without = () if request.mode == "all" else ("mode",) if is_scan else ("mode", "timeframe")
        out["patterns"] = table(chosen, full=request.detail == "full", without=without)
    if not count:
        out["note"] = f"No {'current ' if hidden else ''}{_LABELS[request.mode]} in the searched bars."
        if hidden:
            out["note"] += (
                f" include_completed=true lists {hidden} more, which broke {FRESH_BREAK_BARS} or more bars ago or are "
                "far from the price."
            )
    elif request.detail == "full" and len(chosen) < count:
        out["note"] = f"{count - len(chosen)} more patterns are left out. Raise top_k for more of " + (
            "each mode, or search one mode for all of its patterns." if request.mode == "all"
            else "them, or leave it out for all."
        )
    if is_scan:
        lost = {(item["timeframe"], item.get("mode")) for item in failed}
        out["timeframes"] = [
            {
                "timeframe": timeframe,
                **{
                    mode: None if (timeframe, mode) in lost else sum(row["timeframe"] == timeframe for row in rows)
                    for mode, rows in listed.items()
                },
                **window(frame),
            }
            for timeframe, frame in frames.items()
        ]
    else:
        out.update(window(frames[first]))
    out.update(facts)
    if failed:
        out.update(partial_failure=True, failed_items=failed)
    if request.include_series:
        series = {timeframe: _series(frame, request.series_time) for timeframe, frame in frames.items()}
        out.update({"series_by_timeframe": series} if is_scan else series[first])
    out["is_signal"] = False
    out["warnings"] = [
        f"{timeframe}: {text}" if is_scan else text
        for timeframe, frame in frames.items()
        for text in frame.attrs["warnings"]
    ]
    out.update({} if request.end else _age_of_the_bars(request.symbol, frames, is_scan))
    return out


def _series(frame: pd.DataFrame, clock: str) -> Dict[str, Any]:
    """The closes of all analysed bars, also of those before the first one that counts, because patterns can begin
    there."""
    times = frame["time"].tolist()
    return {
        "series_close": frame["close"].tolist(),
        **({"series_epoch": times} if clock == "epoch" else {"series_time": list(map(_format_time_minimal, times))}),
    }


def _age_of_the_bars(symbol: str, frames: Dict[str, pd.DataFrame], is_scan: bool) -> Dict[str, Any]:
    """How old the newest bars are. Of a scan the timeframe counts whose bars are too old, or else the last one that
    closed."""
    ages = {
        timeframe: completed_bar_freshness_fields(symbol, timeframe, float(frame["time"].iloc[-1]))
        for timeframe, frame in frames.items()
    }
    timeframe, age = min(ages.items(), key=lambda own: (not own[1].get("data_stale"), own[1].get("data_age_seconds", 0)))
    if is_scan and "stale_warning" in age:
        age["stale_warning"] = f"{timeframe}: {age['stale_warning']}"
    return {key: value for key, value in age.items() if key != "note"}
