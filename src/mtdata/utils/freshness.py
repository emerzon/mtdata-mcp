from __future__ import annotations

import math
import re
from contextlib import suppress
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, NamedTuple, Optional
from zoneinfo import ZoneInfo

from ..shared.constants import SANITY_BARS_TOLERANCE, TIMEFRAME_SECONDS
from ..shared.market_sessions import (
    MARKET_SESSIONS,
    exchange_holidays,
    is_early_close_session,
)
from ..shared.symbols import (
    EQUITY_BROKER_SUFFIXES,
    is_probably_crypto_symbol,
    is_probably_fx_session_symbol,
)
from .time import as_utc, bar_close_epoch, format_epoch_utc, pc_clock_warning

QUOTE_LIVE_SECONDS = 10
# The oldest quote that an order may use. A price that did not change for half a minute is still the
# current price: a limit of 10 s would refuse 5% of all orders in 15 open markets (24% for TSLA.NAS-24),
# 60 s refuse 0.4% (1.6%), with the same result in both halves of 99,000 M1 bars per symbol.
QUOTE_ORDER_MAX_AGE_SECONDS = 60
QUOTE_STALE_SECONDS = 300
TIMESTAMP_FUTURE_TOLERANCE_SECONDS = 10
_NEW_YORK = ZoneInfo("America/New_York")
_VENUE_BY_SUFFIX = {
    **dict.fromkeys(EQUITY_BROKER_SUFFIXES, "NYSE"),
    "AX": "ASX",
    "DE": "XETRA",
    "L": "LSE",
    "NAS": "NASDAQ",
    "NASDAQ": "NASDAQ",
    "NQ": "NASDAQ",
    "O": "NASDAQ",
    "PA": "EURONEXT",
}
# In Tokyo and Hong Kong the names of stocks are numbers.
_VENUE_BY_NUMBER_SUFFIX = {"HK": "HKEX", "T": "TSE"}
_VENUE_BY_TEXT = {
    "NASDAQ": "NASDAQ",
    "NYSE": "NYSE",
    "NEW YORK STOCK EXCHANGE": "NYSE",
    "LONDON STOCK EXCHANGE": "LSE",
    "LSE": "LSE",
    "XETRA": "XETRA",
    "EURONEXT": "EURONEXT",
    "TOKYO STOCK EXCHANGE": "TSE",
    "TSE": "TSE",
    "HONG KONG": "HKEX",
    "HKEX": "HKEX",
    "SHANGHAI": "SSE",
    "SSE": "SSE",
    "AUSTRALIAN SECURITIES": "ASX",
    "ASX": "ASX",
}
_STOCK_CALC_MODES = {32, 38}  # SYMBOL_CALC_MODE_EXCH_STOCKS and SYMBOL_CALC_MODE_EXCH_STOCKS_MOEX
_STOCK_WORDS = re.compile(r"\b(?:STOCKS?|EQUIT(?:Y|IES)|SHARES?|ETFS?)\b")
_INDEX_WORDS = re.compile(r"\b(?:INDEX|INDEXES|INDICES)\b")
_INDEX_NAME = re.compile(r"\W?[A-Z]{2,7}\d{2,4}(?:\W\w+)?")  # US500, #GER40, NAS100.cash
_ALL_WEEK = re.compile(r"(?<!\d)24\s*[/_\\-]\s*7(?!\d)")

COMPLETED_BAR_FRESHNESS_KEYS = (
    "data_as_of",
    "data_as_of_epoch",
    "data_age_seconds",
    "data_stale",
    "stale_after_seconds",
    "freshness_basis",
    "freshness_age_metric",
    "history_policy_ok",
    "freshness",
    "timestamp_ahead_of_wall_clock",
    "timestamp_in_future",
    "timestamp_skew_seconds",
    "timestamp_skew_tolerance_seconds",
    "timestamp_skew_basis",
    "timestamp_warning",
    "market_status",
    "market_status_reason",
    "market_status_source",
    "market_venue",
    "session_calendar",
    "holiday",
    "freshness_policy_relaxed",
    "assumed_closure_start",
    "assumed_closure_end",
    "assumed_closure_seconds",
    "note",
    "stale_warning",
)


TradingHours = list[tuple[datetime, datetime]]
_FOREX_HOLIDAYS = {(1, 1): "New Year's Day", (12, 25): "Christmas Day"}


def _forex_day(moment: datetime) -> date:
    """Return the forex day of a moment. It starts at 17:00 in New York on the day before."""
    return (moment.astimezone(_NEW_YORK) + timedelta(hours=7)).date()


def _forex_trades_on(day: date) -> bool:
    return day.weekday() < 5 and (day.month, day.day) not in _FOREX_HOLIDAYS


def _forex_hours(first: date, last: date, *, opening: int = 17) -> TradingHours:
    """Return the trading hours of the forex days from ``first`` to ``last``.

    Index CFDs have the same days, but open an hour later, at 18:00 in New York.
    """
    hours = []
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        if _forex_trades_on(day):
            opened = datetime.combine(day - timedelta(days=1), time(opening), tzinfo=_NEW_YORK)
            closed = datetime.combine(day, time(17), tzinfo=_NEW_YORK)
            hours.append((opened.astimezone(timezone.utc), closed.astimezone(timezone.utc)))
    return hours


def _closure_at(moment: datetime, hours: TradingHours) -> Optional[tuple[datetime, datetime]]:
    """Return the pause between two trading periods that contains ``moment``."""
    closes = [closed for _opened, closed in hours if closed <= moment]
    opens = [opened for opened, _closed in hours if opened > moment]
    if not closes or not opens or any(opened <= moment < closed for opened, closed in hours):
        return None
    return max(closes), min(opens)


def _closed_seconds(start: datetime, end: datetime, hours: TradingHours) -> float:
    """Return how many seconds between ``start`` and ``end`` lie outside the trading hours."""
    trading = sum(
        max(0.0, (min(end, closed) - max(start, opened)).total_seconds())
        for opened, closed in hours
    )
    return max(0.0, (end - start).total_seconds() - trading)


def forex_closure_window(now_utc: datetime) -> Optional[tuple[datetime, datetime]]:
    """Return the forex closure that contains ``now_utc``: a weekend, 25 December or 1 January.

    A holiday next to a weekend belongs to the same closure.
    """
    moment = as_utc(now_utc)
    day = _forex_day(moment)
    if _forex_trades_on(day):
        return None
    return _closure_at(moment, _forex_hours(day - timedelta(days=4), day + timedelta(days=4)))


def forex_holiday(now_utc: datetime) -> Optional[str]:
    """Return the name of the forex holiday at ``now_utc``, if there is one."""
    day = _forex_day(as_utc(now_utc))
    return _FOREX_HOLIDAYS.get((day.month, day.day))


def _symbol_detail(symbol_info: Any, field: str) -> Any:
    return symbol_info.get(field) if isinstance(symbol_info, dict) else getattr(symbol_info, field, None)


def _trading_schedule(symbol: Any, symbol_info: Any = None) -> tuple[str, Optional[str]]:
    """Tell which hours a symbol trades: crypto, stock (with its exchange), index or forex.

    A symbol is a stock only if the broker says so. Forex hours also stand for everything unknown: they
    claim no more than that nothing trades on weekends.
    """
    name = str(symbol or "").strip().upper()
    if symbol_info is None:
        from .mt5 import get_symbol_info_cached  # utils.mt5 needs this module

        with suppress(Exception):
            symbol_info = get_symbol_info_cached(str(symbol).strip())
    path, description, exchange = (
        text.upper() if isinstance(text := _symbol_detail(symbol_info, field), str) else ""
        for field in ("path", "description", "exchange")
    )
    details = f"{path} {description} {exchange}"

    def _says(*words: str) -> bool:
        return re.search(rf"\b(?:{'|'.join(words)})\b", details) is not None

    if is_probably_crypto_symbol(name) or "CRYPTO" in details or _ALL_WEEK.search(f"{name} {details}"):
        return "crypto", None
    if re.search(r"[._-]24$", name):
        return "forex", None  # A stock with extended hours on weekdays. Its exact pauses are unknown.
    if _INDEX_WORDS.search(path) or not _STOCK_WORDS.search(path):  # A stock can be described as a metal or index fund.
        if _INDEX_WORDS.search(details) or not path and _INDEX_NAME.fullmatch(name):
            return "index", None
        if is_probably_fx_session_symbol(name, path=path):
            return "forex", None

    venue = next((venue for hint, venue in _VENUE_BY_TEXT.items() if _says(hint)), None)
    if venue is None and (ticker := re.fullmatch(r"(.+)[._-]([A-Z0-9]+)", name)):
        venue = _VENUE_BY_SUFFIX.get(ticker[2])
        if venue is None and ticker[1][0].isdigit():
            venue = _VENUE_BY_NUMBER_SUFFIX.get(ticker[2])
    if venue is None and _says("US", "USA", "UNITED STATES") and (
        _STOCK_WORDS.search(details) or _symbol_detail(symbol_info, "trade_calc_mode") in _STOCK_CALC_MODES
    ):
        venue = "NYSE"
    return ("stock", venue) if venue else ("forex", None)


def _exchange_holiday(
    market: dict[str, Any],
    session_value: Any,
) -> tuple[bool, Optional[str]]:
    exchange = str(market.get("exchange_calendar") or "").strip()
    if not exchange:
        return False, None
    session_date = (
        session_value.date()
        if isinstance(session_value, datetime)
        else session_value
    )
    try:
        calendar = exchange_holidays(exchange, int(session_date.year))
        if session_date in calendar:
            return True, str(calendar[session_date])
    except Exception:
        return False, None
    return False, None


def _market_active_intervals(
    market: dict[str, Any],
    session_date: Any,
) -> list[tuple[datetime, datetime]]:
    if session_date.weekday() >= 5:
        return []
    is_holiday, _ = _exchange_holiday(market, session_date)
    if is_holiday:
        return []

    market_tz = ZoneInfo(str(market["timezone"]))
    session_dt = datetime.combine(session_date, time(12), tzinfo=market_tz)
    early_close = is_early_close_session(
        market,
        str(market.get("country") or ""),
        session_dt,
        holiday_resolver=lambda _country, value, _exchange=None: (
            _exchange_holiday(market, value)
        ),
    )
    open_hour, open_minute = market["open"]
    close_value = (
        market.get("early_close")
        if early_close and market.get("early_close")
        else market["close"]
    )
    close_hour, close_minute = close_value
    opened = datetime.combine(
        session_date,
        time(int(open_hour), int(open_minute)),
        tzinfo=market_tz,
    )
    closed = datetime.combine(
        session_date,
        time(int(close_hour), int(close_minute)),
        tzinfo=market_tz,
    )
    if closed <= opened:
        return []

    lunch_start = market.get("lunch_start")
    lunch_end = market.get("lunch_end")
    if lunch_start and lunch_end:
        pause = datetime.combine(
            session_date,
            time(int(lunch_start[0]), int(lunch_start[1])),
            tzinfo=market_tz,
        )
        resume = datetime.combine(
            session_date,
            time(int(lunch_end[0]), int(lunch_end[1])),
            tzinfo=market_tz,
        )
        if opened < pause < resume < closed:
            return [(opened, pause), (resume, closed)]
    return [(opened, closed)]


def _trading_hours(schedule: str, venue: Optional[str], first: date, last: date) -> TradingHours:
    if schedule != "stock":
        return _forex_hours(first, last, opening=18 if schedule == "index" else 17)
    return [
        (opened.astimezone(timezone.utc), closed.astimezone(timezone.utc))
        for offset in range((last - first).days + 1)
        for opened, closed in _market_active_intervals(MARKET_SESSIONS[venue], first + timedelta(days=offset))
    ]


class _Closure(NamedTuple):
    """A pause in trading, and why there is one."""

    start: datetime
    end: datetime
    reason: str
    source: str
    venue: Optional[str] = None
    holiday: Optional[str] = None


def _closure_now(symbol: Any, moment: datetime, symbol_info: Any) -> Optional[_Closure]:
    """Return the scheduled pause of a symbol that contains ``moment``."""
    schedule, venue = _trading_schedule(symbol, symbol_info)
    if schedule == "crypto":
        return None
    reach = timedelta(days=14 if schedule == "stock" else 5)
    window = _closure_at(moment, _trading_hours(schedule, venue, moment.date() - reach, moment.date() + reach))
    if window is None:
        return None
    if schedule == "stock":
        market = MARKET_SESSIONS[venue]
        local, start, end = (at.astimezone(ZoneInfo(str(market["timezone"]))) for at in (moment, *window))
        holiday, name = _exchange_holiday(market, local)
        if holiday:
            reason = "holiday"
        elif local.weekday() >= 5:
            reason = "weekend"
        else:
            reason = "midday_break" if start.date() == end.date() else "outside_regular_session"
        return _Closure(*window, reason, "exchange_calendar", venue, name)
    day = _forex_day(moment)
    if _forex_trades_on(day):
        # Only index CFDs are closed at the start of a trading day: for an hour, or since the weekend.
        if window[1] - window[0] <= timedelta(hours=1):
            return _Closure(*window, "daily_break", "standard_index_hours")
        day -= timedelta(days=1)
    name = _FOREX_HOLIDAYS.get((day.month, day.day))
    if name:
        return _Closure(*window, "holiday", "standard_forex_holidays", holiday=name)
    return _Closure(*window, "weekend", "standard_weekend_hours")


def freshness_hole_explained_by_session(
    symbol: Any,
    *,
    last_completed_epoch: float,
    cutoff_epoch: float,
    bar_seconds: float,
    symbol_info: Any = None,
) -> bool:
    """True when scheduled closed time explains a latest-bar freshness hole."""
    try:
        last_epoch = float(last_completed_epoch)
        cutoff = float(cutoff_epoch)
        seconds_per_bar = float(bar_seconds)
    except (TypeError, ValueError):
        return False
    if not (
        math.isfinite(last_epoch)
        and math.isfinite(cutoff)
        and math.isfinite(seconds_per_bar)
        and seconds_per_bar > 0
        and cutoff > last_epoch
    ):
        return False

    schedule, venue = _trading_schedule(symbol, symbol_info)
    start = datetime.fromtimestamp(last_epoch, tz=timezone.utc)
    end = datetime.fromtimestamp(cutoff, tz=timezone.utc)
    if schedule == "crypto" or end - start > timedelta(days=62):
        return False
    hours = _trading_hours(schedule, venue, start.date() - timedelta(days=1), end.date() + timedelta(days=1))
    overlap = _closed_seconds(start, end, hours)
    if overlap <= 0:
        return False
    unexplained = cutoff - last_epoch - overlap
    slack = min(3600.0, max(1.0, seconds_per_bar * 0.25))
    return unexplained <= slack


def closed_session_context(
    symbol: Any,
    *,
    now_epoch: Any,
    item: str = "tick",
    data_age_seconds: Any = None,
    symbol_info: Any = None,
) -> Optional[dict[str, Any]]:
    if not str(symbol or "").strip():
        return None
    try:
        now_utc = datetime.fromtimestamp(float(now_epoch), tz=timezone.utc)
    except Exception:
        return None

    closure = _closure_now(symbol, now_utc, symbol_info)
    return None if closure is None else _describe_closure(closure, now_utc, item, data_age_seconds)


def _describe_closure(closure: _Closure, now_utc: datetime, item: str, data_age_seconds: Any) -> dict[str, Any]:
    item_label = str(item or "data").strip() or "data"
    out = {
        "market_status": "closed",
        "market_status_reason": closure.reason,
        "market_status_source": closure.source,
        "note": f"Market is closed; showing the latest completed session {item_label}.",
        "assumed_closure_start": closure.start.isoformat().replace("+00:00", "Z"),
        "assumed_closure_end": closure.end.isoformat().replace("+00:00", "Z"),
        "assumed_closure_seconds": round_age_seconds((closure.end - closure.start).total_seconds()),
    }
    if closure.venue:
        out["market_venue"] = closure.venue
        out["session_calendar"] = MARKET_SESSIONS[closure.venue].get("exchange_calendar") or closure.venue
    if closure.holiday:
        out["holiday"] = closure.holiday
    if data_age_seconds is not None:
        try:
            raw_age_seconds = float(data_age_seconds)
            age_seconds = max(0.0, raw_age_seconds)
        except (TypeError, ValueError):
            raw_age_seconds = float("inf")
            age_seconds = float("inf")
        data_epoch = now_utc.timestamp() - raw_age_seconds
        rounded_age = round_age_seconds(age_seconds)
        out.update(
            {
                "data_age_seconds": rounded_age,
                "freshness_policy_relaxed": (
                    math.isfinite(data_epoch)
                    and raw_age_seconds >= 0
                    and data_epoch
                    >= closure.start.timestamp() - float(QUOTE_STALE_SECONDS)
                ),
            }
        )
    return out


def round_age_seconds(seconds: Any) -> Optional[float]:
    """Round a wall-clock age without IEEE-754 noise.

    Sub-second ages stay at millisecond resolution so live-tick gates can
    still distinguish a 250ms quote from a missing one. Older ages use
    integer seconds.
    """
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if abs(value) < 1.0:
        return round(value, 3)
    return max(0, int(round(value)))


def format_age_seconds(seconds: Any) -> Optional[str]:
    try:
        total = max(0, int(round(float(seconds))))
    except Exception:
        return None
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _clean_status(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", " ")


def _coerce_bool_flag(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, bytes, bytearray, list, tuple, dict, set)):
        return None
    if not hasattr(value, "__bool__"):
        return None
    try:
        return bool(value)
    except Exception:
        return None


def format_freshness_label(
    *,
    data_stale: Any = None,
    market_status: Any = None,
    market_status_reason: Any = None,
    age_seconds: Any = None,
    age_text: Any = None,
    item: str = "data",
    delayed: bool = False,
    delay_minutes: Any = None,
    timestamp_available: bool = True,
) -> Optional[str]:
    if delayed:
        delay = None
        try:
            numeric_delay = float(delay_minutes)
            if math.isfinite(numeric_delay) and numeric_delay > 0:
                delay = int(round(numeric_delay))
        except Exception:
            delay = None
        label = f"delayed {delay}m" if delay else "delayed"
        if not timestamp_available:
            return f"{label}, timestamp unavailable"
        return label

    status = _clean_status(market_status)
    reason = _clean_status(market_status_reason)
    if status == "closed":
        label = "closed"
        if reason:
            label = f"{label} {reason}"
    elif status and status not in {"open", "live"}:
        label = status
    else:
        stale_flag = _coerce_bool_flag(data_stale)
        if stale_flag is True:
            label = "stale"
        elif stale_flag is False:
            label = "fresh"
        else:
            return None

    age = str(age_text or "").strip() or format_age_seconds(age_seconds)
    if age:
        item_label = str(item or "data").strip() or "data"
        return f"{label}, {item_label} {age} ago"
    return label


def completed_bar_freshness_fields(
    symbol: Any,
    timeframe: Any,
    last_bar_epoch: Any,
    *,
    now_epoch: Any = None,
    item: str = "bar",
    tolerance_bars: Any = SANITY_BARS_TOLERANCE,
) -> dict[str, Any]:
    """Build the shared latest-completed-bar freshness contract."""
    from .mt5 import broker_now_epoch  # utils.mt5 needs this module

    timeframe_value = str(timeframe or "").strip().upper()
    try:
        opened_at = float(last_bar_epoch)
        step_seconds = int(TIMEFRAME_SECONDS[timeframe_value])
        observed_at = (
            broker_now_epoch()
            if now_epoch is None
            else float(now_epoch)
        )
        if not all(math.isfinite(value) for value in (opened_at, observed_at)):
            return {}
        completed_at = bar_close_epoch(opened_at, timeframe_value)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return {}

    signed_age_seconds = observed_at - completed_at
    age_seconds = max(0, int(round(signed_age_seconds)))
    future_skew_seconds = max(0.0, -signed_age_seconds)
    timestamp_ahead = future_skew_seconds > 0.0
    timestamp_in_future = (
        future_skew_seconds >= float(TIMESTAMP_FUTURE_TOLERANCE_SECONDS)
    )
    try:
        policy_bars = max(1, int(tolerance_bars))
    except (TypeError, ValueError, OverflowError):
        policy_bars = max(1, int(SANITY_BARS_TOLERANCE))
    stale_after = int(step_seconds * policy_bars)
    data_stale = age_seconds > stale_after or timestamp_in_future
    out: dict[str, Any] = {
        "data_as_of": format_epoch_utc(completed_at),
        "data_as_of_epoch": completed_at,
        "data_age_seconds": age_seconds,
        "data_stale": data_stale,
        "stale_after_seconds": stale_after,
        "freshness_basis": "last_completed_bar_close",
        "freshness_age_metric": "latest_completed_bar_close_age_seconds",
    }
    if timestamp_ahead:
        out["timestamp_ahead_of_wall_clock"] = True
        out["timestamp_skew_seconds"] = round(future_skew_seconds, 3)
        out["timestamp_skew_tolerance_seconds"] = int(
            TIMESTAMP_FUTURE_TOLERANCE_SECONDS
        )
        out["timestamp_skew_basis"] = "latest_completed_bar_close"
    if (clock_warning := pc_clock_warning()) is not None:
        out["timestamp_warning"] = clock_warning
    if timestamp_in_future:
        out["timestamp_in_future"] = True
        out["timestamp_warning"] = (
            f"The latest complete bar ends {future_skew_seconds:.0f} s ahead of the PC clock. "
            "Correct the PC clock before you rely on it."
        )
    now_utc = datetime.fromtimestamp(observed_at, tz=timezone.utc)
    closure = _closure_now(symbol, now_utc, None) if str(symbol or "").strip() else None
    if closure is not None and opened_at >= closure.start.timestamp() and age_seconds <= step_seconds:
        # This bar opened during the pause and has just closed, so the market does trade.
        closure = None
    if closure is not None:
        out.update(_describe_closure(closure, now_utc, item, None if timestamp_in_future else age_seconds))
    out["history_policy_ok"] = not data_stale and closure is None
    policy_relaxed = out.get("freshness_policy_relaxed") is not False
    if timestamp_in_future:
        label = (
            f"clock skew, {item} timestamp "
            f"{format_age_seconds(future_skew_seconds)} ahead of wall clock"
        )
    elif timestamp_ahead:
        label = (
            f"fresh with tolerated clock skew, {item} timestamp "
            f"{format_age_seconds(future_skew_seconds)} ahead of wall clock"
        )
    else:
        label = format_freshness_label(
            data_stale=data_stale,
            market_status=out.get("market_status") if policy_relaxed else None,
            market_status_reason=(
                out.get("market_status_reason") if policy_relaxed else None
            ),
            age_seconds=age_seconds,
            item=item,
        )
    if label:
        out["freshness"] = label
    if data_stale:
        out["stale_warning"] = (
            "Latest completed bar is outside the freshness policy window; "
            "market may be closed or broker data may be stale."
        )
    return out
