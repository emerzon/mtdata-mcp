import math
import time
from contextlib import nullcontext
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from decimal import Decimal
from numbers import Real
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from ...shared.constants import (
    DEFAULT_ROW_LIMIT,
    FETCH_RETRY_ATTEMPTS,
    FETCH_RETRY_DELAY,
    SIMPLIFY_DEFAULT_METHOD,
    SIMPLIFY_DEFAULT_MODE,
    TICKS_LOOKBACK_DAYS,
)
from ...shared.market_units import forex_points_per_pip
from ...shared.schema import SimplifySpec
from ...utils.coercion import exact_integer
from ...utils.coercion import finite_real as _finite_or_none
from ...utils.freshness import TIMESTAMP_FUTURE_TOLERANCE_SECONDS
from ...utils.market_metadata import build_tick_freshness_context
from ...utils.mt5 import (
    _symbol_info_from_source,
    broker_now_epoch,
    describe_mt5_time_normalization,
    get_symbol_info_cached,
    mt5,
    resolve_broker_symbol_name,
)
from ...utils.mt5 import (
    symbol_history_guard as _symbol_ready_guard,
)
from ...utils.mt5 import (
    symbol_path as _symbol_path,
)
from ...utils.mt5 import (
    symbol_price_currency as _symbol_price_currency,
)
from ...utils.mt5 import (
    symbol_price_digits as _symbol_price_digits,
)
from ...utils.mt5 import (
    symbol_price_point as _symbol_price_point,
)
from ...utils.quote import (
    canonical_quote_midpoint,
    canonical_quote_spread,
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    positive_quote_value,
    tick_epoch,
)
from ...utils.quote import tick_value as _tick_field_value
from ...utils.simplify import (
    _choose_simplify_points,
    _lttb_select_indices,
    _normalize_simplify_spec,
    _select_indices_for_timeseries,
    _simplify_dataframe_rows_ext,
)
from ...utils.statistics import (
    sample_mean,
)
from ...utils.tick_flags import (
    QUOTE_FLAGS,
    TRADE_FLAGS,
    TickFlag,
    tick_flag_bits,
    tick_flag_names,
)
from ...utils.time import (
    _resolve_client_tz,
    as_utc,
    display_timezone_label,
    format_epoch_utc,
    present,
)
from ...utils.utils import (
    _table_from_rows,
)
from .candles import (
    _round_price_value,
    _round_row_price_columns,
)
from .errors import _future_start_error, attach_empty_range_weekend_context
from .query import _parse_fetch_datetime_arg

_TICK_COUNT_EVENT_BASIS = "mt5_copy_ticks_all_records"


_QUOTE_UPDATE_COUNT_EVENT_BASIS = "records_with_bid_or_ask_update_flag"


_INCOMPLETE_TICK_WARNING_RATIO = 0.50


# This many bars in a row without a tick mean that the stored ticks end here.
_MAX_MISSED_QUOTES = 3
_SLOW_QUOTE_SECONDS = 2.0


# The fields of a tick, in the units of MetaTrader. Times are milliseconds in UTC.
TICK_FIELDS = np.dtype([
    ("time_msc", "<i8"), ("bid", "<f8"), ("ask", "<f8"), ("last", "<f8"), ("volume", "<f8"), ("volume_real", "<f8"),
    ("flags", "<i8"), ("time_ambiguous", "?"),
])
_FIRST_SPAN_MS = 60_000
_ANALYSIS_SPAN_MS = 3_600_000  # Analyses mostly need no more than an hour. For BTCUSD, that is 80,000 ticks.
_LONGEST_SEARCH_SECONDS = 8.0


_TICK_PRICE_COLUMNS = frozenset({"bid", "ask", "mid", "spread", "last"})


_TICK_PRICE_STAT_KEYS = frozenset(
    {
        "first",
        "last",
        "low",
        "high",
        "mean",
        "std",
        "stderr",
        "change",
        "median",
        "q25",
        "q75",
    }
)


_TICK_ROW_UNITS = {
    "time_epoch": "unix_seconds",
    "bid": "absolute_price",
    "ask": "absolute_price",
    "last": "absolute_price",
    "mid": "absolute_price",
    "spread": "absolute_price",
    "spread_points": "broker_points",
    "spread_pips": "pips (forex_only; null when not applicable)",
    "spread_pct": "percent (1.0 = 1%)",
    "tick_gap_ms": "milliseconds",
    "volume": "last_trade_volume",
    "volume_real": "last_trade_volume_real",
}


def _round_tick_price_payload(out: Dict[str, Any], digits: int) -> None:
    if digits < 0:
        return
    stats = out.get("stats")
    if isinstance(stats, dict):
        for name in ("bid", "ask", "spread", "last"):
            values = stats.get(name)
            if not isinstance(values, dict):
                continue
            for key in _TICK_PRICE_STAT_KEYS:
                if key in values:
                    stat_digits = digits + 2 if name == "spread" else digits
                    values[key] = _round_price_value(values[key], stat_digits)
    last_quote = out.get("last_quote")
    if isinstance(last_quote, dict):
        for key in ("bid", "ask", "spread"):
            if key in last_quote:
                last_quote[key] = _round_price_value(last_quote[key], digits)
    if isinstance(stats, dict):
        for volume_key in ("volume", "volume_real"):
            volume_stats = stats.get(volume_key)
            if isinstance(volume_stats, dict):
                for key in ("vwap_mid", "vwap_last"):
                    if key in volume_stats:
                        volume_stats[key] = _round_price_value(volume_stats[key], digits + int(key == "vwap_mid"))


def _tick_units_for_headers(headers: List[str]) -> Dict[str, str]:
    return {
        key: unit
        for key, unit in _TICK_ROW_UNITS.items()
        if key in headers
    }


def _tick_spread_points(spread: Any, price_point: Optional[float]) -> Optional[float]:
    if price_point is None or price_point <= 0.0:
        return None
    spread_value = _finite_or_none(spread)
    if spread_value is None:
        return None
    return round(spread_value / price_point, 4)


def _tick_spread_pct(spread: Any, mid: Any) -> Optional[float]:
    spread_value = _finite_or_none(spread)
    mid_value = _finite_or_none(mid)
    if spread_value is None or mid_value is None or mid_value <= 0.0:
        return None
    return round((spread_value / mid_value) * 100.0, 6)


def tick_array(rows: Any) -> np.ndarray:
    """Copy ticks into one array with TICK_FIELDS, in the order of time. Ticks of the same millisecond keep their order."""
    names = getattr(getattr(rows, "dtype", None), "names", None)
    if names:
        ticks = np.zeros(len(rows), TICK_FIELDS)
        for name in TICK_FIELDS.names:
            if name in names:
                ticks[name] = rows[name]
        unknown = ticks["time_msc"] <= 0
        if unknown.any() and "time" in names:
            ticks["time_msc"][unknown] = rows["time"][unknown] * 1000
    else:
        ticks = np.array([_tick_fields(row) for row in rows], dtype=TICK_FIELDS)
    ticks = ticks[ticks["time_msc"] > 0]
    if (np.diff(ticks["time_msc"]) < 0).any():
        ticks = ticks[np.argsort(ticks["time_msc"], kind="stable")]
    return ticks


def _tick_fields(row: Any) -> tuple:
    prices = (_finite_or_none(_tick_field_value(row, name)) for name in ("bid", "ask", "last", "volume", "volume_real"))
    return (
        round((tick_epoch(row) or 0.0) * 1000), *(math.nan if value is None else value for value in prices),
        tick_flag_bits(_tick_field_value(row, "flags")), bool(_tick_field_value(row, "time_ambiguous")),
    )


def without_repeated_quotes(ticks: np.ndarray) -> np.ndarray:
    """Leave out quotes that are there twice. Equal trades of one millisecond are real: one large order fills many."""
    if len(ticks) < 2:
        return ticks
    raw = ticks.view(np.dtype((np.void, ticks.dtype.itemsize)))
    repeated = np.r_[False, raw[1:] == raw[:-1]]
    is_trade = ((ticks["flags"] & TRADE_FLAGS) > 0) & ((ticks["volume"] > 0) | (ticks["volume_real"] > 0))
    return ticks[~repeated | is_trade]


def _ask_for_ticks(read: Callable[[], Any], symbol: str, *, attempts: int, retry_empty: bool = False) -> Any:
    """Ask MetaTrader, and again if it fails. Raises LookupError if it goes on failing."""
    for left in range(attempts - 1, -1, -1):
        rows = read()
        if rows is not None and (len(rows) or not retry_empty):
            return rows
        if left:
            time.sleep(FETCH_RETRY_DELAY)
    if rows is None:
        raise LookupError(f"MetaTrader did not return the ticks of {symbol}.")
    return rows


def read_ticks(
    source: Any, symbol: str, first: int, last: int, *, attempts: int = 1, retry_empty: bool = False,
) -> np.ndarray:
    """Read the ticks between two times in milliseconds, both included. Raises LookupError if MetaTrader fails."""
    # MetaTrader is not reliable for parts of a second, so ask for whole ones and cut.
    begin, end = (datetime.fromtimestamp(second, dt_timezone.utc) for second in (first // 1000, -(-last // 1000)))
    flags = getattr(source, "COPY_TICKS_ALL", -1)
    ticks = tick_array(_ask_for_ticks(
        lambda: source.copy_ticks_range(symbol, begin, end, flags), symbol, attempts=attempts, retry_empty=retry_empty,
    ))
    return ticks[(ticks["time_msc"] >= first) & (ticks["time_msc"] <= last)]


def newest_ticks(
    source: Any, symbol: str, last: int, count: int, first: int, *, attempts: int = 1, retry_empty: bool = False,
    span: int = _FIRST_SPAN_MS,
) -> tuple[np.ndarray, int]:
    """Return the last ``count`` ticks between two times, and from when on they were looked for.

    The span grows until there are enough ticks, because a day of a busy symbol has millions. The terminal searches for a
    long time where the broker has no ticks, and answers no other program meanwhile. So this stops after a slow answer
    without ticks, and after some seconds in all. ``retry_empty`` is for a time in which there was a quote: if the newest
    span has no ticks then, the terminal is still loading them.
    """
    parts: List[np.ndarray] = []
    until, found = last, 0
    deadline = time.monotonic() + _LONGEST_SEARCH_SECONDS
    while True:
        asked, begin = time.monotonic(), max(first, until - span)
        parts.append(read_ticks(source, symbol, begin, until, attempts=attempts, retry_empty=retry_empty and not parts))
        answered = time.monotonic()
        found += len(parts[-1])
        nothing_older = not len(parts[-1]) and answered - asked > _SLOW_QUOTE_SECONDS
        if found >= count or begin <= first or nothing_older or answered > deadline:
            return np.concatenate(parts[::-1])[-count:], begin
        until, span = begin - 1, span * 4


def first_ticks(source: Any, symbol: str, first: int, count: int, last: int, *, attempts: int = 1) -> np.ndarray:
    """Return the first ``count`` ticks between two times. MetaTrader itself skips pauses and years without ticks."""
    begin, flags = datetime.fromtimestamp(first // 1000, dt_timezone.utc), getattr(source, "COPY_TICKS_ALL", -1)
    size = count + 100  # The second in which the time lies can have earlier ticks.
    while True:
        ticks = tick_array(_ask_for_ticks(
            lambda: source.copy_ticks_from(symbol, begin, size, flags), symbol, attempts=attempts,  # noqa: B023
        ))
        wanted = ticks[(ticks["time_msc"] >= first) & (ticks["time_msc"] <= last)]
        if len(wanted) >= count or len(ticks) < size or ticks["time_msc"][-1] > last:
            return wanted[:count]
        size *= 4


def _quote_time_if_newest(symbol: str) -> Optional[float]:
    """Return the time of the last quote if no tick is newer: in a closed market nobody has to search for the last tick.

    MetaTrader can still hold an old quote of a symbol, for example if the symbol has been hidden for a while.
    """
    quoted = tick_epoch(mt5.symbol_info_tick(symbol))
    if quoted is None or broker_now_epoch() - quoted <= TIMESTAMP_FUTURE_TOLERANCE_SECONDS:
        return quoted
    after, now = round(quoted * 1000) + 1, round(broker_now_epoch() * 1000)
    return None if len(first_ticks(mt5, symbol, after, 1, now, attempts=FETCH_RETRY_ATTEMPTS)) else quoted


def _milliseconds(moment: datetime, *, up: bool = False) -> int:
    """Return a time in whole milliseconds, never before 1970. ``up`` rounds to the next one."""
    since = as_utc(moment) - datetime(1970, 1, 1, tzinfo=dt_timezone.utc)
    return max(0, -(-since // timedelta(milliseconds=1)) if up else since // timedelta(milliseconds=1))


def _read_page(
    symbol: str, *, start: Optional[datetime], end: Optional[datetime], limit: int, forward: bool,
    resume: Optional[Tuple[int, int]],
) -> tuple[np.ndarray, Dict[str, Any], Optional[int]]:
    """Read a page of ticks. Return also what the next page needs to know, and from when on ticks can be read."""
    at, known = resume or (None, 0)
    quoted = None
    if end is not None:
        last = _milliseconds(end)
    else:
        quoted = None if forward else _quote_time_if_newest(symbol)
        end = datetime.fromtimestamp(quoted or broker_now_epoch(), dt_timezone.utc)
        last = _milliseconds(end) + TIMESTAMP_FUTURE_TOLERANCE_SECONDS * 1000  # Ticks that come meanwhile belong to it.
    begin = 0 if start is None else _milliseconds(start, up=True)
    wanted = known + limit + 1  # One more tells whether there is another page.
    if forward:
        floor = searched = begin
        ticks = first_ticks(mt5, symbol, begin if at is None else at, wanted, last, attempts=FETCH_RETRY_ATTEMPTS)
        ticks = ticks[known:]
    else:
        floor = max(begin, _milliseconds(end) - TICKS_LOOKBACK_DAYS * 86_400_000)
        ticks, searched = newest_ticks(
            mt5, symbol, last if at is None else at, wanted, floor,
            attempts=FETCH_RETRY_ATTEMPTS, retry_empty=bool(quoted),
        )
        ticks = ticks[:len(ticks) - known]
    page = {"has_more": len(ticks) > limit or bool(len(ticks)) and searched > floor, "gave_up": searched > floor}
    ticks = ticks[:limit] if forward else ticks[-limit:]
    if len(ticks):
        edge = int(ticks["time_msc"][-1 if forward else 0])
        page["resume"] = (edge, int((ticks["time_msc"] == edge).sum()) + (known if edge == at else 0))
    return ticks, page, floor if floor > begin else None


class TicksUnavailable(RuntimeError):
    """MetaTrader did not return the ticks. It may not have them, or could not load them."""


def empty_tick_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            column: pd.Series(dtype=float)
            for column in (
                "epoch",
                "bid",
                "ask",
                "last",
                "volume",
                "volume_real",
                "flags",
                "spread_valid",
                "spread_quality",
                "mid",
                "spread",
            )
        }
    )


def fetch_tick_frame(
    symbol: str,
    start: datetime,
    end: datetime,
    max_ticks: int,
    *,
    gateway: Any = None,
    retry: bool = True,
) -> Tuple[pd.DataFrame, bool]:
    """Return the newest ``max_ticks`` ticks between two times for analyses, and whether there are older ones.

    Only as much is read as it takes to find them, however long the time is.
    """
    try:
        requested_limit = exact_integer(max_ticks)
    except ValueError as exc:
        raise ValueError("max_ticks must be a whole number.") from exc
    if requested_limit <= 0:
        raise ValueError("max_ticks must be greater than 0.")
    start, end = as_utc(start), as_utc(end)
    if start > end:
        raise ValueError("start must be before or equal to end.")
    now = broker_now_epoch()

    resolved_symbol = (
        resolve_broker_symbol_name(symbol)
        if gateway is None
        else resolve_broker_symbol_name(symbol, gateway=gateway)
    )
    info_before = (
        get_symbol_info_cached(resolved_symbol)
        if gateway is None
        else _symbol_info_from_source(gateway, resolved_symbol)
    )
    ready_kwargs: Dict[str, Any] = {"info_before": info_before}
    if gateway is not None:
        ready_kwargs["gateway"] = gateway
    with _symbol_ready_guard(resolved_symbol, **ready_kwargs) as (error, _info):
        if error:
            raise RuntimeError(error)
        source = mt5 if gateway is None else gateway
        try:
            first, last = _milliseconds(start, up=True), min(_milliseconds(end), int(now * 1000))
            ticks, searched = newest_ticks(
                source, resolved_symbol, last, requested_limit + 1, first, span=_ANALYSIS_SPAN_MS,
                attempts=FETCH_RETRY_ATTEMPTS if retry else 1, retry_empty=end.timestamp() > now - 60,
            )
        except LookupError as exc:
            last_error = getattr(source, "last_error", lambda: None)()
            raise TicksUnavailable(f"MetaTrader did not return the ticks of {resolved_symbol}: {last_error}") from exc
    for name in ("bid", "ask", "last", "volume", "volume_real"):
        ticks[name][~(ticks[name] >= 0)] = 0.0
    truncated = len(ticks) > requested_limit or searched > first
    ticks = without_repeated_quotes(ticks)
    if not len(ticks):
        return empty_tick_frame(), truncated
    frame = pd.DataFrame(ticks[-requested_limit:])
    frame["epoch"] = frame["time_msc"] / 1000.0

    flag_values = frame["flags"].astype(np.int64)
    one_sided_update = ((flag_values & int(TickFlag.BID)) != 0) != ((flag_values & int(TickFlag.ASK)) != 0)
    two_sided_quote = (frame["bid"] > 0) & (frame["ask"] > frame["bid"])
    incomplete_one_sided_update = one_sided_update & ~two_sided_quote
    locked_quote = (frame["bid"] > 0) & (frame["ask"] == frame["bid"])
    inverted_quote = (
        (frame["bid"] > 0)
        & (frame["ask"] > 0)
        & (frame["ask"] < frame["bid"])
    )
    frame["spread_quality"] = np.select(
        [incomplete_one_sided_update, locked_quote, inverted_quote],
        ["one_sided_update", "locked", "inverted"],
        default="two_sided",
    )
    frame.loc[
        (frame["bid"] <= 0) | (frame["ask"] <= 0),
        "spread_quality",
    ] = "one_sided"
    frame["spread_valid"] = two_sided_quote
    frame["spread_sample_eligible"] = two_sided_quote
    frame["mid"] = np.where(
        two_sided_quote,
        frame["bid"] + (frame["ask"] - frame["bid"]) / 2.0,
        np.nan,
    )
    frame["spread"] = np.where(
        np.isfinite(frame["mid"]),
        frame["ask"] - frame["bid"],
        np.nan,
    )
    frame.attrs["resolved_symbol"] = resolved_symbol
    return frame.reset_index(drop=True), truncated


def fetch_first_quotes(
    symbol: str,
    windows: Iterable[Tuple[float, float]],
    *,
    gateway: Any = None,
    time_limit_seconds: float = 8.0,
) -> Dict[float, Tuple[float, float]]:
    """Read the first real bid and ask inside each ``(start, end)`` UTC window.

    Returns ``{start: (bid, ask)}`` for the windows that hold a quote. They are
    read newest first, until the time limit or the start of the stored ticks. A
    single answer can take many seconds if the terminal has to download the ticks.
    """
    pending = sorted(set(windows), reverse=True)
    if not pending:
        return {}
    source = mt5 if gateway is None else gateway
    flags = getattr(source, "COPY_TICKS_INFO", 1)
    resolved_symbol = resolve_broker_symbol_name(symbol, gateway=source)
    info = _symbol_info_from_source(source, resolved_symbol)
    # A symbol shown in Market Watch needs no selection, so the terminal-wide
    # lock doesn't have to keep other readers waiting during the lookups.
    ready = (
        nullcontext((None, info))
        if getattr(info, "visible", False) is True
        else _symbol_ready_guard(resolved_symbol, info_before=info, gateway=source)
    )
    deadline = time.monotonic() + time_limit_seconds
    quotes: Dict[float, Tuple[float, float]] = {}
    with ready as (error, _info):
        if error:
            return {}
        missed = 0
        for start, end in pending:
            asked = time.monotonic()
            rows = source.copy_ticks_from(
                resolved_symbol, datetime.fromtimestamp(start, tz=dt_timezone.utc), 1, flags
            )
            answered = time.monotonic()
            tick = rows[0] if rows is not None and len(rows) else {}
            epoch = tick_epoch(tick)
            bid = positive_quote_value(_tick_field_value(tick, "bid"))
            ask = positive_quote_value(_tick_field_value(tick, "ask"))
            if epoch is not None and start <= epoch < end and bid and ask and ask >= bid:
                quotes[start] = (bid, ask)
                missed = 0
            else:
                missed += 1
            # The terminal searches for a long time where the broker has no ticks.
            nothing_older = missed and answered - asked > _SLOW_QUOTE_SECONDS
            if nothing_older or missed >= _MAX_MISSED_QUOTES or answered > deadline:
                break
    return quotes


def _observed_tick_flags_decoded(flags: List[int]) -> Dict[str, List[str]]:
    return {
        str(flag): tick_flag_names(flag)
        for flag in sorted(set(int(value) for value in flags if int(value) != 0))
    }


def _normalize_tick_missing_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalize_tick_missing_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_tick_missing_values(item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_tick_missing_values(item) for item in value]
    if value is None or isinstance(value, (bool, str, bytes)):
        return value
    if isinstance(value, Real) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            return None
        return value
    try:
        if pd.isna(value) and not isinstance(value, (str, bytes)):
            return None
    except Exception:
        pass
    return value


def _compact_tick_summary(out: Dict[str, Any]) -> Dict[str, Any]:
    spread = out.get("stats", {}).get("spread")
    compact_spread: Dict[str, Any] = {}
    if isinstance(spread, dict):
        available = spread.get("available")
        try:
            spread_unavailable = available is not None and not bool(available)
        except Exception:
            spread_unavailable = False
        if spread_unavailable:
            compact_spread["available"] = False
        else:
            for source_key, target_key in (
                ("low", "low"),
                ("high", "high"),
                ("mean", "mean"),
            ):
                value = spread.get(source_key)
                if value is not None:
                    compact_spread[target_key] = value
    compact: Dict[str, Any] = {
        "success": bool(out.get("success")),
        "symbol": out.get("symbol"),
        "count": out.get("count"),
        "start": out.get("start"),
        "end": out.get("end"),
        "duration_seconds": out.get("duration_seconds"),
        "tick_rate_per_second": out.get("tick_rate_per_second"),
        "tick_count": out.get("tick_count", out.get("count")),
        "tick_count_event_basis": out.get("tick_count_event_basis"),
        "trade_event_count": out.get("trade_event_count"),
        "quote_update_count": out.get("quote_update_count"),
        "quote_update_count_event_basis": out.get(
            "quote_update_count_event_basis"
        ),
        "bid_update_count": out.get("bid_update_count"),
        "ask_update_count": out.get("ask_update_count"),
        "timezone": out.get("timezone"),
        "stats": {"spread": compact_spread},
    }
    if isinstance(out.get("_tick_page"), dict):
        compact["_tick_page"] = dict(out["_tick_page"])
    if out.get("price_precision") is not None:
        compact["price_precision"] = out.get("price_precision")
    if out.get("price_point") is not None:
        compact["price_point"] = out.get("price_point")
    if out.get("price_currency") is not None:
        compact["price_currency"] = out.get("price_currency")
    for key in (
        "time_basis",
        "raw_time_basis",
        "time_normalization",
        "broker_server_tz",
        "session_utc_offset_seconds",
        "spread_statistics_basis",
        "feed_tier",
        "history_window_truncated",
        "history_window_limit_days",
        "history_window_floor",
        "data_window",
        "query_applied",
        "warnings",
    ):
        if out.get(key) is not None:
            compact[key] = out.get(key)
    for key in (
        "freshness",
        "freshness_state",
        "data_age_seconds",
        "data_stale",
        "market_status",
        "market_status_reason",
        "market_status_source",
        "freshness_policy_relaxed",
        "usable_for_live_trading",
        "usable_for_live_trading_basis",
        "execution_blockers",
        "note",
    ):
        if out.get(key) not in (None, "", [], {}):
            compact[key] = out.get(key)
    if isinstance(out.get("last_quote"), dict):
        compact["last_quote"] = dict(out["last_quote"])
    if isinstance(out.get("data_quality"), dict):
        compact["data_quality"] = dict(out["data_quality"])
    return compact


def fetch_ticks(  # noqa: C901
    symbol: str,
    limit: int = DEFAULT_ROW_LIMIT,
    start: Optional[str] = None,
    end: Optional[str] = None,
    simplify: Optional[SimplifySpec] = None,
    time_as_epoch: bool = False,
    format: Literal["summary", "rows", "full_rows"] = "summary",
    range_selection: Optional[Literal["first_n", "last_n"]] = None,
    resume: Optional[Tuple[int, int]] = None,
    force_utc: bool = False,
) -> Dict[str, Any]:
    """Fetch tick data and return either a summary (default) or raw rows.

    Parameters
    ----------
    format : {"summary","rows","full_rows"}
        - "summary" (default): spread range and mean, latest quote and event counts.
        - "rows": return tick rows as structured data.
        - "full_rows": return rows with per-tick epoch, mid, spread, and gap fields.
    resume : the millisecond at which the page before ended, and how many ticks of it are known
    """
    try:
        try:
            effective_limit = exact_integer(limit)
        except ValueError:
            return {"error": "limit must be a whole number of ticks."}
        normalized_range_selection = str(
            range_selection or ("last_n" if end or not start else "first_n")
        ).strip().lower()
        if normalized_range_selection not in {"first_n", "last_n"}:
            return {"error": "range_selection must be first_n or last_n."}
        if not start and normalized_range_selection == "first_n":
            return {"error": "range_selection=first_n is not supported for tick queries without a start."}
        if effective_limit <= 0:
            return {"error": "limit must be greater than 0."}
        from_date, problem = _parse_fetch_datetime_arg(start) if start else (None, None)
        problem = problem or from_date and _future_start_error(start, from_date, 0)
        to_date, end_problem = _parse_fetch_datetime_arg(end, end_bound=True) if end else (None, None)
        if problem or end_problem:
            return {"error": problem or end_problem}
        if from_date and to_date and from_date > to_date:
            return {"error": "start must be before or equal to end."}
        # Ensure symbol is ready; remember original visibility to restore later
        symbol = resolve_broker_symbol_name(symbol)
        _info_before = get_symbol_info_cached(symbol)
        with _symbol_ready_guard(symbol, info_before=_info_before) as (err, _info):
            if err:
                return {"error": err}
            price_digits = _symbol_price_digits(_info, _info_before, default=-1)
            price_currency = _symbol_price_currency(_info, _info_before)
            price_point = _symbol_price_point(_info, _info_before)
            points_per_pip = (
                forex_points_per_pip(
                    symbol,
                    path=_symbol_path(_info, _info_before),
                    point=price_point,
                    digits=price_digits,
                )
                if price_point is not None
                else None
            )
            time_normalization = describe_mt5_time_normalization()

            # Normalized params only. This is an output shape selector, not the
            # shared compact/full detail enum.
            output_mode = str(format or "summary").strip().lower()
            try:
                ticks, page, history_floor = _read_page(
                    symbol, start=from_date, end=to_date, limit=effective_limit,
                    forward=normalized_range_selection == "first_n", resume=resume,
                )
            except LookupError:
                return {"error": f"Failed to get ticks for {symbol}: {mt5.last_error()}"}
        # visibility handled by _symbol_ready_guard
        history_window_truncated = history_floor is not None and bool(start)
        effective_start = format_epoch_utc((history_floor or 0) / 1000, timespec="microseconds")

        def _tell_lookback_limit(payload: Dict[str, Any]) -> None:
            if not history_window_truncated:
                return
            payload.update(
                history_window_truncated=True, history_window_limit_days=TICKS_LOOKBACK_DAYS,
                history_window_floor=effective_start, effective_start=effective_start,
            )
            payload["query_applied"].update(
                requested_start=str(start), start=effective_start, effective_start=effective_start,
            )
            warning = f"Only the {TICKS_LOOKBACK_DAYS} days before the end can be read, so back to {effective_start}."
            if warning not in payload.setdefault("warnings", []):
                payload["warnings"].append(warning)

        # Generate tabular format with dynamic column filtering
        if len(ticks) == 0:
            empty_payload: Dict[str, Any] = {
                "success": True,
                "symbol": symbol,
                "count": 0,
                "tick_count": 0,
                "tick_count_event_basis": _TICK_COUNT_EVENT_BASIS,
                "quote_update_count": 0,
                "quote_update_count_event_basis": _QUOTE_UPDATE_COUNT_EVENT_BASIS,
                "bid_update_count": 0,
                "ask_update_count": 0,
                "data": [],
                "empty": True,
                "empty_reason": "no_ticks_in_range",
                "timezone": "UTC",
                "query_applied": {
                    "mode": "historical" if start or end else "latest",
                    "start": start,
                    "end": end,
                    "selection": normalized_range_selection,
                },
                "_tick_page": {"has_more": False, "source_returned": 0},
            }
            _tell_lookback_limit(empty_payload)
            oldest = to_date or from_date
            if page["gave_up"] or oldest and present() - oldest > timedelta(days=TICKS_LOOKBACK_DAYS):
                empty_payload["note"] = (
                    "MetaTrader returned no ticks for this time. The broker may not keep them that far back."
                )
            return attach_empty_range_weekend_context(
                empty_payload,
                symbol=symbol,
                start=start,
                end=end,
                item="ticks",
            )

        if output_mode not in ("summary", "rows", "full_rows"):
            return {"error": f"Invalid format: {format}. Use 'summary', 'rows', or 'full_rows'."}

        # Extract shared tick columns once so summary, simplification,
        # and row rendering can all reuse the same values.
        def _column(name: str, known: np.ndarray) -> List[float]:
            return np.where(known & np.isfinite(ticks[name]), ticks[name], np.nan).tolist()

        _epochs: List[float] = (ticks["time_msc"] / 1000.0).tolist()
        bids, asks, lasts = (_column(name, ticks[name] > 0) for name in ("bid", "ask", "last"))
        volumes, volumes_real = (_column(name, ticks[name] >= 0) for name in ("volume", "volume_real"))
        effective_bids, effective_asks = ([_finite_or_none(value) for value in side] for side in (bids, asks))
        flags: List[int] = ticks["flags"].tolist()
        has_bid, has_ask = np.isfinite(bids), np.isfinite(asks)
        quote_types: List[str] = np.select(
            [has_bid & has_ask, has_bid, has_ask], ["bid_ask", "bid_only", "ask_only"], default="no_quote",
        ).tolist()
        has_trade = (ticks["last"] > 0) | (ticks["volume"] > 0) | (ticks["volume_real"] > 0)
        trade_events: List[bool] = (((ticks["flags"] & TRADE_FLAGS) > 0) & has_trade).tolist()

        has_last = any(math.isfinite(value) for value in lasts)
        finite_volumes = [v for v in volumes if math.isfinite(v)]
        has_volume = bool(finite_volumes) and (
            len(set(finite_volumes)) > 1 or any(v != 0.0 for v in finite_volumes)
        )
        has_flags = len(set(flags)) > 1 or any(v != 0 for v in flags)
        has_real_volume = any(math.isfinite(v) and v != 0.0 for v in volumes_real)
        trade_event_count = int(sum(trade_events))
        quote_only_feed = not has_last and trade_event_count == 0
        incomplete_quote_count = sum(
            1
            for bid, ask in zip(effective_bids, effective_asks, strict=False)
            if bid is None or ask is None
        )
        quote_update_types: List[str] = []
        bid_changed_flags: List[bool] = []
        ask_changed_flags: List[bool] = []
        for flag in flags:
            bid_updated = bool(flag & TickFlag.BID)
            ask_updated = bool(flag & TickFlag.ASK)
            bid_changed_flags.append(bid_updated)
            ask_changed_flags.append(ask_updated)
            if bid_updated and ask_updated:
                update_type = "bid_ask_update"
            elif bid_updated:
                update_type = "bid_only_update"
            elif ask_updated:
                update_type = "ask_only_update"
            else:
                update_type = "update_flags_unavailable"
            quote_update_types.append(update_type)
        one_sided_update_count = sum(
            update_type in {"bid_only_update", "ask_only_update"}
            for update_type in quote_update_types
        )
        bid_update_count = int(sum(bid_changed_flags))
        ask_update_count = int(sum(ask_changed_flags))
        quote_update_count = sum(bool(flag & QUOTE_FLAGS) for flag in flags)
        zero_spread_count = sum(
            quote_type == "bid_ask"
            and bid is not None
            and ask is not None
            and float(ask) == float(bid)
            for quote_type, bid, ask in zip(
                quote_types,
                effective_bids,
                effective_asks,
                strict=False,
            )
        )

        full_rows = output_mode == "full_rows"

        # Keep row schemas stable; compact public output prunes unused fields.
        headers = ["time"]
        if full_rows:
            headers.append("time_epoch")
        headers.extend(["bid", "ask"])
        include_quote_type = any(value != "bid_ask" for value in quote_types)
        if include_quote_type:
            headers.append("quote_type")
        if full_rows:
            headers.extend(
                [
                    "quote_update_type",
                    "bid_changed",
                    "ask_changed",
                    "spread_valid",
                    "spread_basis",
                    "spread_sample_eligible",
                ]
            )
            headers.extend(["mid", "spread"])
            if price_point is not None:
                headers.append("spread_points")
            if points_per_pip is not None:
                headers.append("spread_pips")
            headers.extend(["spread_pct", "tick_gap_ms"])
        headers.extend(["last", "volume", "volume_real", "flags", "flags_decoded"])

        # Choose a consistent millisecond time format for tick rows.
        # Low-level tick fetch helpers have already normalized epochs to UTC.
        client_tz = None if force_utc else _resolve_client_tz()
        _use_ctz = client_tz is not None

        def _format_tick_time(epoch: float) -> str:
            if time_as_epoch:
                return int(epoch) if float(epoch).is_integer() else float(epoch)
            try:
                dt = datetime.fromtimestamp(float(epoch), tz=dt_timezone.utc)
            except Exception:
                return str(epoch)
            if _use_ctz:
                try:
                    dt = dt.astimezone(client_tz)
                except Exception:
                    dt = dt.astimezone()
            millis = int(round(float(dt.microsecond) / 1000.0))
            if millis >= 1000:
                dt = dt + timedelta(seconds=1)
                millis = 0
            offset = dt.strftime("%z")
            if offset == "+0000":
                offset = "Z"
            elif len(offset) == 5 and offset[0] in {"+", "-"}:
                offset = f"{offset[:3]}:{offset[3:]}"
            return f"{dt.strftime('%Y-%m-%dT%H:%M:%S')}.{millis:03d}{offset}"

        original_count = len(ticks)
        simplify_eff = _normalize_simplify_spec(simplify)
        simplify_present = (simplify_eff is not None) or (simplify is not None)
        simplify_used = simplify_eff if simplify_eff is not None else simplify
        simplify_mode = (
            str((simplify_used or {}).get("mode", SIMPLIFY_DEFAULT_MODE)).lower().strip()
            if simplify_present
            else SIMPLIFY_DEFAULT_MODE
        )
        simplify_target_points: Optional[int] = None
        if simplify_present and simplify_mode != "resample":
            try:
                simplify_target_points = _choose_simplify_points(
                    original_count, simplify_used
                )
            except Exception:
                simplify_target_points = None

        # Update flags identify changes, not missing sides. Use the same
        # coherent snapshots for rows, summary statistics and resampling.
        spread_sample_eligible_flags = [
            bid is not None and ask is not None and ask >= bid
            for bid, ask in zip(effective_bids, effective_asks, strict=True)
        ]
        midpoints = [
            canonical_quote_midpoint(bid, ask) if valid else np.nan
            for bid, ask, valid in zip(bids, asks, spread_sample_eligible_flags, strict=True)
        ]
        spreads = [
            canonical_quote_spread(bid, ask) if valid else np.nan
            for bid, ask, valid in zip(bids, asks, spread_sample_eligible_flags, strict=True)
        ]
        df_ticks = pd.DataFrame({
            "__epoch": _epochs,
            "bid": bids,
            "ask": asks,
            "mid": midpoints,
            "spread": spreads,
        })
        # Subtract the broker's decimal clocks before converting the elapsed
        # interval to float. Two nearby Unix floats can lose part of a millisecond.
        duration_seconds = float(Decimal(str(_epochs[-1])) - Decimal(str(_epochs[0])))
        # Between n ticks lie n - 1 pauses.
        tick_rate_per_second = (original_count - 1) / duration_seconds if duration_seconds > 0 else None
        if full_rows:
            tick_gap_ms: List[Optional[float]] = [None]
            previous = Decimal(str(_epochs[0]))
            for epoch in _epochs[1:]:
                current = Decimal(str(epoch))
                tick_gap_ms.append(float((current - previous) * 1000))
                previous = current
            df_ticks["time_epoch"] = [
                int(epoch) if float(epoch).is_integer() else float(epoch)
                for epoch in _epochs
            ]
            if price_point is not None:
                df_ticks["spread_points"] = df_ticks["spread"] / price_point
            if price_point is not None and points_per_pip is not None:
                df_ticks["spread_pips"] = (
                    df_ticks["spread"] / price_point / points_per_pip
                )
            df_ticks["spread_pct"] = (df_ticks["spread"] / df_ticks["mid"]) * 100.0
            df_ticks["tick_gap_ms"] = tick_gap_ms
        df_ticks["last"] = lasts
        df_ticks["volume"] = volumes
        df_ticks["volume_real"] = volumes_real
        df_ticks["flags"] = flags
        df_ticks["trade_event"] = trade_events
        df_ticks["spread_valid"] = spread_sample_eligible_flags
        df_ticks["spread_sample_eligible"] = spread_sample_eligible_flags
        df_ticks["spread_basis"] = [
            "quote_snapshot" if valid else "unavailable"
            for valid in df_ticks["spread_valid"].tolist()
        ]
        df_ticks["bid_changed"] = bid_changed_flags
        df_ticks["ask_changed"] = ask_changed_flags
        df_ticks["quote_update_type"] = quote_update_types
        if include_quote_type:
            df_ticks["quote_type"] = quote_types
        df_ticks["flags_decoded"] = [
            tick_flag_names(flag_value) for flag_value in flags
        ]
        df_ticks["time"] = [_format_tick_time(e) for e in _epochs]

        def _add_tick_data_quality(payload: Dict[str, Any]) -> None:
            if (
                incomplete_quote_count <= 0
                and one_sided_update_count <= 0
                and zero_spread_count <= 0
            ):
                return
            incomplete_ratio = incomplete_quote_count / max(1, original_count)
            quote_type_counts = {
                kind: quote_types.count(kind)
                for kind in sorted(set(quote_types))
            }
            complete_ticks = int(quote_type_counts.get("bid_ask", 0))
            incomplete_ticks = int(original_count - complete_ticks)
            payload["data_quality"] = {
                "incomplete_quote_ticks": int(incomplete_quote_count),
                "complete_ticks": complete_ticks,
                "incomplete_ticks": incomplete_ticks,
                "total_ticks": int(original_count),
                "incomplete_quote_ratio": round(incomplete_ratio, 4),
                "spread_ticks_excluded": int(
                    original_count - sum(spread_sample_eligible_flags)
                ),
                "one_sided_updates": int(one_sided_update_count),
                "valid_spread_sample_count": int(sum(spread_sample_eligible_flags)),
                "spread_sample_basis": "valid_two_sided_quote_snapshots",
                "zero_spread_ticks": int(zero_spread_count),
                "incomplete_quote_warning_threshold": _INCOMPLETE_TICK_WARNING_RATIO,
                "quote_type_counts": quote_type_counts,
            }
            if one_sided_update_count > 0:
                payload["data_quality"]["one_sided_update_status"] = "expected"
            if incomplete_ratio < _INCOMPLETE_TICK_WARNING_RATIO:
                payload["data_quality"]["incomplete_quote_status"] = "info"
                return
            payload["data_quality"]["incomplete_quote_status"] = "warning"
            warnings_list = payload.get("warnings")
            if not isinstance(warnings_list, list):
                warnings_list = []
            warning = f"{incomplete_quote_count} of {original_count} ticks have no bid or no ask, so they have no spread."
            if warning not in warnings_list:
                warnings_list.append(warning)
            payload["warnings"] = warnings_list

        def _add_tick_last_quality(payload: Dict[str, Any]) -> None:
            if has_last:
                return
            payload["last_unavailable"] = True
            if quote_only_feed:
                return
            warnings_list = payload.get("warnings")
            if not isinstance(warnings_list, list):
                warnings_list = []
            warning = "Broker tick data did not provide a usable last price; last is null."
            if warning not in warnings_list:
                warnings_list.append(warning)
            payload["warnings"] = warnings_list

        def _add_tick_context_fields(payload: Dict[str, Any]) -> None:
            payload["_tick_page"] = {
                "source_returned": original_count, "has_more": page["has_more"], "resume": page["resume"],
            }
            payload["spread_statistics_basis"] = "valid_two_sided_quote_snapshots"
            if quote_only_feed:
                payload["feed_tier"] = "quote_only"
            if start or end:
                query_applied: Dict[str, Any] = {
                    "mode": "historical",
                    "limit": int(effective_limit),
                    "limit_anchor": (
                        "end"
                        if normalized_range_selection == "last_n"
                        else "start"
                        if start
                        else "end"
                    ),
                    "selection": normalized_range_selection,
                    "order": "ascending",
                }
                if start:
                    query_applied["start"] = str(start)
                if end:
                    query_applied["end"] = str(end)
                payload["query_applied"] = query_applied
            else:
                payload["query_applied"] = {
                    "mode": "latest",
                    "limit": int(effective_limit),
                    "limit_anchor": "latest",
                    "selection": "last_n",
                    "order": "ascending",
                }
            _tell_lookback_limit(payload)
            last_quote = payload.get("last_quote")
            payload["data_window"] = {
                "start": df_ticks["time"].iloc[0],
                "end": df_ticks["time"].iloc[-1],
            }
            if isinstance(last_quote, dict):
                last_quote["time"] = df_ticks["time"].iloc[-1]
                last_quote["quote_scope"] = (
                    "historical_sample" if start or end else "latest_sample"
                )
            payload.update(time_normalization)
            doubtful = int(ticks["time_ambiguous"].sum())
            if doubtful:
                payload.setdefault("warnings", []).append(
                    f"The broker's clock was set back or forward: the times of {doubtful} ticks may be an hour too late."
                )
            if start or end or not _epochs:
                return
            latest_tick_epoch = float(_epochs[-1])
            freshness_context = build_tick_freshness_context(
                symbol,
                tick_epoch=latest_tick_epoch,
                now_epoch=broker_now_epoch(),
                item="tick",
                symbol_info=_info or _info_before,
            )
            payload.update(freshness_context)
            enforce_quote_execution_readiness(payload, bid=effective_bids[-1], ask=effective_asks[-1])
            blocker = f"latest_quote_{payload['spread_quality']}"
            if not payload["spread_valid"] and blocker not in payload.setdefault("execution_blockers", []):
                payload["execution_blockers"].append(blocker)

        def _last_snapshot_quote() -> Dict[str, Any]:
            bid, ask = effective_bids[-1], effective_asks[-1]
            spread = compute_spread_metrics(bid, ask, point=price_point, points_per_pip=points_per_pip)
            quote = {"bid": bid, "ask": ask}
            quote.update({name: spread[name] for name in ("mid", "spread", "spread_valid", "spread_quality")})
            quote["spread_basis"] = "quote_snapshot" if spread["spread_valid"] else "unavailable"
            for name, digits in (("spread_points", 4), ("spread_pips", 4), ("spread_pct", 6)):
                if spread[name] is not None:
                    quote[name] = round(spread[name], digits)
            return quote

        def _compact_summary_from_ticks() -> Dict[str, Any]:
            df_stats = df_ticks
            spread = pd.to_numeric(
                df_stats["spread"].where(df_stats["spread_sample_eligible"]),
                errors="coerce",
            ).dropna()
            out: Dict[str, Any] = {
                "success": True,
                "symbol": symbol,
                "count": int(len(df_stats)),
                "start": df_stats["time"].iloc[0],
                "end": df_stats["time"].iloc[-1],
                "duration_seconds": duration_seconds,
                "tick_rate_per_second": tick_rate_per_second,
                "tick_count": int(len(df_stats)),
                "tick_count_event_basis": _TICK_COUNT_EVENT_BASIS,
                "trade_event_count": int(sum(trade_events)),
                "quote_update_count": quote_update_count,
                "quote_update_count_event_basis": _QUOTE_UPDATE_COUNT_EVENT_BASIS,
                "bid_update_count": bid_update_count,
                "ask_update_count": ask_update_count,
                "timezone": display_timezone_label(
                    use_client_tz=_use_ctz,
                    client_tz=client_tz,
                    fallback="local",
                ),
                "stats": {
                    "spread": (
                        {
                            "low": float(spread.min()),
                            "high": float(spread.max()),
                            "mean": sample_mean(spread.to_numpy(dtype=float)),
                        }
                        if not spread.empty
                        else {"available": False}
                    )
                },
                "last_quote": _last_snapshot_quote(),
            }
            if price_digits >= 0:
                out["price_precision"] = int(price_digits)
                out["bid_ask_precision"] = int(price_digits)
                out["mid_precision"] = int(price_digits) + 1
            if price_point is not None:
                out["price_point"] = price_point
            if price_currency:
                out["price_currency"] = price_currency
            _add_tick_data_quality(out)
            _add_tick_last_quality(out)
            _add_tick_context_fields(out)
            _round_tick_price_payload(out, price_digits)
            return _normalize_tick_missing_values(_compact_tick_summary(out))

        def _add_tick_summary_fields(payload: Dict[str, Any]) -> None:
            summary = _compact_summary_from_ticks()
            for key, value in summary.items():
                if key not in ("success", "symbol", "count", "timezone"):
                    payload[key] = value

        if output_mode == "summary":
            return _compact_summary_from_ticks()

        # If simplify mode requests approximation or resampling, use shared path
        if simplify_present and simplify_mode in ('approximate', 'resample'):
            df_for_simplify = df_ticks.copy()
            if simplify_mode == "resample":
                trade_mask = df_for_simplify["trade_event"].astype(bool)
                for volume_column in ("volume", "volume_real"):
                    if volume_column in df_for_simplify:
                        df_for_simplify[volume_column] = df_for_simplify[
                            volume_column
                        ].where(trade_mask, 0.0)
            df_out, simplify_meta = _simplify_dataframe_rows_ext(
                df_for_simplify, headers, simplify_used
            )
            rows = df_out[headers].to_numpy(dtype=object).tolist()
            rows = _round_row_price_columns(
                rows,
                headers,
                digits=price_digits,
                price_columns=_TICK_PRICE_COLUMNS,
            )
            table_payload = _table_from_rows(headers, rows)
            payload = {
                "success": True,
                "symbol": symbol,
                "count": len(rows),
            }
            payload.update(table_payload)
            payload["timezone"] = display_timezone_label(
                use_client_tz=_use_ctz,
                client_tz=client_tz,
                fallback="local",
            )
            if price_point is not None:
                payload["price_point"] = price_point
            if price_currency:
                payload["price_currency"] = price_currency
            units = _tick_units_for_headers(headers)
            if units:
                payload["units"] = units
            payload["tick_count"] = int(original_count)
            payload["trade_event_count"] = int(sum(trade_events))
            payload["quote_update_count"] = quote_update_count
            _add_tick_summary_fields(payload)
            if has_flags:
                payload["flags_legend"] = _observed_tick_flags_decoded(flags)
            if simplify_meta is not None and original_count > len(rows):
                payload["simplified"] = True
                meta = dict(simplify_meta)
                meta["columns"] = [
                    c
                    for c in ["bid", "ask"]
                    + (["last"] if has_last else [])
                    + (["volume"] if has_volume else [])
                    + (["volume_real"] if has_real_volume else [])
                ]
                meta["original_rows"] = int(original_count)
                meta["returned_rows"] = int(len(rows))
                if simplify_target_points is not None:
                    meta["points"] = int(simplify_target_points)
                    meta["target_points"] = int(simplify_target_points)
                payload["simplify"] = meta
            _add_tick_data_quality(payload)
            _add_tick_last_quality(payload)
            _add_tick_context_fields(payload)
            return _normalize_tick_missing_values(payload)
        # Optional simplification based on a chosen y-series
        select_indices = list(range(original_count))
        _simp_method_used: Optional[str] = None
        _simp_params_meta: Optional[Dict[str, Any]] = None
        if simplify_present and original_count > 3:
            try:
                # Always represent available bid/ask/last and volume columns.
                cols: List[str] = ['bid', 'ask']
                if has_last:
                    cols.append('last')
                if has_volume:
                    cols.append('volume')
                if has_real_volume:
                    cols.append('volume_real')
                n_out = (
                    simplify_target_points
                    if simplify_target_points is not None
                    else _choose_simplify_points(original_count, simplify_used)
                )
                per = max(3, int(round(n_out / max(1, len(cols)))))
                idx_set: set = set([0, original_count - 1])
                params_accum: Dict[str, Any] = {}
                method_used_overall = None
                extracted_columns: Dict[str, List[float]] = {
                    "bid": bids,
                    "ask": asks,
                    "last": lasts,
                    "volume": volumes,
                    "volume_real": volumes_real,
                }
                series_by_col: Dict[str, List[float]] = {c: extracted_columns[c] for c in cols}
                for c in cols:
                    series = series_by_col[c]
                    sub_spec = dict(simplify)
                    sub_spec['points'] = per
                    idxs, method_used, params_meta = _select_indices_for_timeseries(_epochs, series, sub_spec)
                    method_used_overall = method_used
                    for i in idxs:
                        if 0 <= int(i) < original_count:
                            idx_set.add(int(i))
                    try:
                        if params_meta:
                            for k2, v2 in params_meta.items():
                                params_accum.setdefault(k2, v2)
                    except Exception:
                        pass
                union_idxs = sorted(idx_set)
                # Build composite metric for refinement/top-up
                mins: Dict[str, float] = {}
                ranges: Dict[str, float] = {}
                for c in cols:
                    vals = series_by_col[c]
                    if vals:
                        mn, mx = min(vals), max(vals)
                        ranges[c] = max(1e-12, mx - mn)
                        mins[c] = mn
                    else:
                        ranges[c] = 1.0
                        mins[c] = 0.0
                comp: List[float] = []
                for i in range(original_count):
                    s = 0.0
                    for c in cols:
                        vv = (series_by_col[c][i] - mins[c]) / ranges[c]
                        s += abs(vv)
                    comp.append(s)
                if len(union_idxs) > n_out:
                    refined = _lttb_select_indices(_epochs, comp, n_out)
                    select_indices = sorted(set(int(i) for i in refined if 0 <= i < original_count))
                elif len(union_idxs) < n_out:
                    refined = _lttb_select_indices(_epochs, comp, n_out)
                    merged = sorted(set(union_idxs).union(refined))
                    if len(merged) > n_out:
                        keep = set([0, original_count - 1])
                        candidates = [(comp[i], i) for i in merged if i not in keep]
                        candidates.sort(reverse=True)
                        for _, i in candidates:
                            keep.add(i)
                            if len(keep) >= n_out:
                                break
                        select_indices = sorted(keep)
                    else:
                        select_indices = merged
                else:
                    select_indices = union_idxs
                _simp_method_used = method_used_overall or str((simplify_used or {}).get('method', SIMPLIFY_DEFAULT_METHOD)).lower()
                _simp_params_meta = params_accum
            except Exception:
                select_indices = list(range(original_count))

        rows = []
        for i in select_indices:
            time_value = _format_tick_time(_epochs[i])
            values = [time_value]
            if full_rows:
                epoch_value = _epochs[i]
                values.append(int(epoch_value) if float(epoch_value).is_integer() else float(epoch_value))
            values.extend(
                [
                    _round_price_value(effective_bids[i], price_digits),
                    _round_price_value(effective_asks[i], price_digits),
                ]
            )
            if include_quote_type:
                values.append(quote_types[i])
            if full_rows:
                snapshot_spread_valid = spread_sample_eligible_flags[i]
                values.extend(
                    [
                        quote_update_types[i],
                        bid_changed_flags[i],
                        ask_changed_flags[i],
                        snapshot_spread_valid,
                        "quote_snapshot" if snapshot_spread_valid else "unavailable",
                        spread_sample_eligible_flags[i],
                    ]
                )
                mid = midpoints[i] if snapshot_spread_valid else None
                spread = spreads[i] if snapshot_spread_valid else None
                spread_points = _tick_spread_points(spread, price_point)
                spread_pct = _tick_spread_pct(spread, mid)
                values.extend(
                    [
                        float(mid) if mid is not None else None,
                        _round_price_value(spread, price_digits),
                    ]
                )
                if price_point is not None:
                    values.append(spread_points)
                if points_per_pip is not None:
                    values.append(
                        round(spread_points / points_per_pip, 4)
                        if spread_points is not None
                        else None
                    )
                values.extend([spread_pct, tick_gap_ms[i]])
            values.append(_round_price_value(_finite_or_none(lasts[i]), price_digits))
            values.append(_finite_or_none(volumes[i]))
            values.append(_finite_or_none(volumes_real[i]))
            values.append(int(flags[i]) if flags[i] is not None else 0)
            values.append(tick_flag_names(flags[i]))
            rows.append(values)

        table_payload = _table_from_rows(headers, rows)
        payload = {
            "success": True,
            "symbol": symbol,
            "count": len(rows),
        }
        payload.update(table_payload)
        payload["timezone"] = display_timezone_label(
            use_client_tz=_use_ctz,
            client_tz=client_tz,
            fallback="local",
        )
        if price_point is not None:
            payload["price_point"] = price_point
        if price_currency:
            payload["price_currency"] = price_currency
        units = _tick_units_for_headers(headers)
        if units:
            payload["units"] = units
        payload["tick_count"] = int(original_count)
        payload["trade_event_count"] = int(sum(trade_events))
        payload["quote_update_count"] = quote_update_count
        _add_tick_summary_fields(payload)
        if has_flags:
            payload["flags_legend"] = _observed_tick_flags_decoded(flags)
        _add_tick_data_quality(payload)
        _add_tick_last_quality(payload)
        _add_tick_context_fields(payload)
        if simplify_present and original_count > len(rows):
            payload["simplified"] = True
            meta = {
                "method": (_simp_method_used or str((simplify_used or {}).get('method', SIMPLIFY_DEFAULT_METHOD)).lower()),
                "original_rows": original_count,
                "multi_column": True,
                "columns": [
                    c
                    for c in ["bid", "ask"]
                    + (["last"] if has_last else [])
                    + (["volume"] if has_volume else [])
                    + (["volume_real"] if has_real_volume else [])
                ],
            }
            try:
                if _simp_params_meta:
                    meta.update(_simp_params_meta)
                else:
                    # Return key params if present
                    for key in ("epsilon", "max_error", "segments", "points", "ratio"):
                        if key in (simplify or {}):
                            meta[key] = (simplify or {})[key]
            except Exception:
                pass
            meta["returned_rows"] = int(len(rows))
            if simplify_target_points is not None:
                meta["points"] = int(simplify_target_points)
                meta["target_points"] = int(simplify_target_points)
                meta["per_column_target"] = max(
                    3,
                    int(
                        round(
                            simplify_target_points
                            / max(1, len(meta.get("columns") or []))
                        )
                    ),
                )
            payload["simplify"] = meta
        return _normalize_tick_missing_values(payload)
    except Exception as e:
        return {"error": f"Error getting ticks: {str(e)}"}

