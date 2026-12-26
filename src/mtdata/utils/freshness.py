from __future__ import annotations

import math
import re
from contextlib import suppress
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from typing import Any, NamedTuple, Optional
from zoneinfo import ZoneInfo

import numpy as np

from ..shared.constants import (
    CALENDAR_TIMEFRAMES,
    SANITY_BARS_TOLERANCE,
    TIMEFRAME_SECONDS,
)
from ..shared.market_sessions import MARKET_SESSIONS, holiday_name, session_on
from ..shared.symbols import (
    EQUITY_BROKER_SUFFIXES,
    is_probably_crypto_symbol,
    is_probably_forex_symbol,
    is_probably_fx_session_symbol,
)
from .time import (
    as_utc,
    bar_close_epoch,
    format_datetime_utc,
    format_epoch_utc,
    timeframe_bar_open_epoch,
)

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
_STOCK_WORDS = re.compile(r"\b(?:STOCKS?(?! EXCHANGE)|EQUIT(?:Y|IES)|SHARES?|ETFS?)\b")
_INDEX_WORDS = re.compile(r"\b(?:INDEX|INDEXES|INDICES)\b")
_INDEX_NAME = re.compile(r"\W?[A-Z]{2,7}\d{2,4}(?:\W\w+)?")  # US500, #GER40, NAS100.cash
_ALL_WEEK = re.compile(r"(?<!\d)24\s*[/_\\-]\s*7(?!\d)")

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


def forex_opens_again(last: float, now: Optional[float]) -> Optional[float]:
    """When forex opens again, if it is closed ``now`` and has closed within two days after the last bar opened.

    A market can close some hours before that, as gold does on 24 December, or a day, as indices do on Good Friday. If
    the last bar is older, bars are missing.
    """
    closure = None if now is None else forex_closure_window(datetime.fromtimestamp(now, timezone.utc))
    return closure[1].timestamp() if closure and closure[0].timestamp() - last <= 2 * 86_400 else None


@lru_cache(maxsize=50_000)
def _forex_closed_in(hour: float) -> bool:
    """Whether forex rests in an hour since 1970. Its days begin and end with full hours."""
    return not _forex_trades_on(_forex_day(datetime.fromtimestamp(3600 * hour, timezone.utc)))


def forex_is_closed(epochs: np.ndarray, seconds: int = 1) -> np.ndarray:
    """Which bars of so many seconds lie wholly in a weekend, or on 25 December or 1 January, of the forex calendar.

    A closure lasts for a day at least, so it is enough to look at both ends of bars that are not longer.
    """
    epochs = np.asarray(epochs, dtype=float)
    hours, places = np.unique(np.concatenate([epochs, epochs + seconds - 1]) // 3600, return_inverse=True)
    closed = np.array([_forex_closed_in(hour) for hour in hours.tolist()], dtype=bool)[places]
    return closed[:len(epochs)] & closed[len(epochs):]


def forex_holiday(now_utc: datetime) -> Optional[str]:
    """Return the name of the forex holiday at ``now_utc``, if there is one."""
    day = _forex_day(as_utc(now_utc))
    return _FOREX_HOLIDAYS.get((day.month, day.day))


def _symbol_detail(symbol_info: Any, field: str) -> Any:
    return symbol_info.get(field) if isinstance(symbol_info, dict) else getattr(symbol_info, field, None)


def _trading_schedule(symbol: Any, symbol_info: Any = None) -> tuple[str, Optional[str]]:
    """Tell which hours a symbol trades: crypto, stock (with its exchange), index, forex or weekdays.

    A symbol is a stock only if the broker says so. Metals and everything unknown trade on weekdays: they get
    forex hours, which claim no more than that nothing trades on weekends.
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
    in_stock_group = _STOCK_WORDS.search(path) is not None
    is_stock = _STOCK_WORDS.search(details) or _symbol_detail(symbol_info, "trade_calc_mode") in _STOCK_CALC_MODES

    def _says(words: str, text: str) -> bool:
        return re.search(rf"\b(?:{words})\b", text) is not None

    # A stock can be described as a crypto, metal or index fund, and an index as NASDAQ 100.
    if (
        is_probably_crypto_symbol(name) or "CRYPTO" in details and not in_stock_group
        or _ALL_WEEK.search(f"{name} {details}")
    ):
        return "crypto", None
    if re.search(r"[._-]24$", name):
        return "weekdays", None  # A stock with extended hours. Its exact pauses are unknown.
    if _INDEX_WORDS.search(path) or not in_stock_group:
        if _INDEX_WORDS.search(details) or not path and _INDEX_NAME.fullmatch(name):
            return "index", None
        if is_probably_fx_session_symbol(name, path=path):
            return "forex" if is_probably_forex_symbol(name) else "weekdays", None

    home = details if is_stock else f"{path} {exchange}"
    venue = next((venue for hint, venue in _VENUE_BY_TEXT.items() if _says(hint, home)), None)
    if venue is None and (ticker := re.fullmatch(r"(.+)[._-]([A-Z0-9]+)", name)):
        venue = _VENUE_BY_SUFFIX.get(ticker[2])
        if venue is None and ticker[1][0].isdigit():
            venue = _VENUE_BY_NUMBER_SUFFIX.get(ticker[2])
    if venue is None and is_stock and _says("US|USA|UNITED STATES", details):
        venue = "NYSE"
    return ("stock", venue) if venue else ("weekdays", None)


def _trading_hours(schedule: str, venue: Optional[str], first: date, last: date) -> TradingHours:
    if schedule != "stock":
        return _forex_hours(first, last, opening=18 if schedule == "index" else 17)
    hours: TradingHours = []
    for offset in range((last - first).days + 1):
        session = session_on(MARKET_SESSIONS[venue]["exchange_calendar"], first + timedelta(days=offset))
        if session is not None:
            edges = [session.opens, *(session.lunch or ()), session.closes]
            hours += zip(edges[::2], edges[1::2])
    return [(opened.astimezone(timezone.utc), closed.astimezone(timezone.utc)) for opened, closed in hours]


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
        local, start, end = (at.astimezone(ZoneInfo(market["timezone"])) for at in (moment, *window))
        holiday = holiday_name(market["exchange_calendar"], local.date())
        if holiday:
            reason = "holiday"
        elif local.weekday() >= 5:
            reason = "weekend"
        else:
            reason = "midday_break" if start.date() == end.date() else "outside_regular_session"
        return _Closure(*window, reason, "exchange_calendar", venue, holiday)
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


def has_known_hours(symbol: Any, symbol_info: Any = None) -> bool:
    """Whether the hours of a symbol are known. Of metals and everything unknown, only that they rest on weekends."""
    return _trading_schedule(symbol, symbol_info)[0] != "weekdays"


def next_open_or_close(symbol: Any, *, now_epoch: float, symbol_info: Any = None) -> dict[str, str]:
    """Return next_open of a closed market or next_close of an open one, if its exact hours are known."""
    schedule, venue = _trading_schedule(symbol, symbol_info)
    if schedule in {"crypto", "weekdays"}:
        return {}
    now = datetime.fromtimestamp(float(now_epoch), tz=timezone.utc)
    hours = _trading_hours(schedule, venue, now.date() - timedelta(days=14), now.date() + timedelta(days=14))
    if pause := _closure_at(now, hours):
        return {"next_open": format_datetime_utc(pause[1])}
    opens = {opened for opened, _closed in hours}  # A forex day ends when the next one begins. That is no close.
    return {"next_close": format_datetime_utc(min(c for _opened, c in hours if c > now and c not in opens))}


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


def find_holes(
    times: np.ndarray, bar_seconds: float, symbol: Any, symbol_info: Any = None,
) -> list[tuple[int, float, float]]:
    """Return the pauses between bars in which the market was probably open: missing bars, start and end of each.

    No hole are: a weekend; a closing time that the session calendar knows; the daily break of up to 2.5 hours
    around 22:00 UTC; a pause that starts at the same time of day at least three times and is not much longer
    than usual; on daily bars up to two missing days (holidays). Crypto trades on weekends and holidays.
    """
    gaps = np.diff(times)
    pauses = np.flatnonzero(gaps > 1.5 * bar_seconds)
    if not pauses.size:
        return []
    time_of_day = times[pauses] % 86400
    crypto = _trading_schedule(symbol, symbol_info)[0] == "crypto"
    intraday = bar_seconds < 86400
    holes = []
    for pause, start_of_day in zip(pauses, time_of_day):
        gap, start, end = float(gaps[pause]), float(times[pause]), float(times[pause + 1])
        missing = round(gap / bar_seconds) - 1
        if intraday:
            around_rollover = (start + bar_seconds) % 86400 >= 20 * 3600 or end % 86400 <= 2 * 3600
            alike = gaps[pauses[time_of_day == start_of_day]]
            usual = (gap <= 2.5 * 3600 and around_rollover) or (
                alike.size >= 3 and gap <= 1.5 * float(np.median(alike))
            )
        else:
            usual = bar_seconds == 86400 and not crypto and missing <= 2
        weekend = not crypto and gap <= (3.2 if intraday else 4.2) * 86400 and _crosses_weekend(start, end)
        if not (
            usual
            or weekend
            # Of an hour the helper forgives 15 minutes, for brokers that open a little later than the exchange
            or freshness_hole_explained_by_session(
                symbol, last_completed_epoch=start + bar_seconds, cutoff_epoch=end,
                bar_seconds=max(bar_seconds, 3600.0), symbol_info=symbol_info,
            )
        ):
            holes.append((missing, start + bar_seconds, end))
    return holes


def _crosses_weekend(start_epoch: float, end_epoch: float) -> bool:
    """Tell whether a Saturday or Sunday in UTC lies between two times that are less than a week apart."""
    start, end = (datetime.fromtimestamp(epoch, tz=timezone.utc).date() for epoch in (start_epoch, end_epoch))
    return any((start + timedelta(days=offset)).weekday() >= 5 for offset in range((end - start).days + 1))


def quote_beats_calendar(last_quote: Optional[float], closed_at: float, now_epoch: float) -> bool:
    """A quote of the last minute that came during an assumed closure shows that the symbol does trade."""
    return (last_quote or 0.0) > max(closed_at, now_epoch - QUOTE_ORDER_MAX_AGE_SECONDS)


def closed_session_context(
    symbol: Any,
    *,
    now_epoch: Any,
    item: str = "tick",
    data_age_seconds: Any = None,
    symbol_info: Any = None,
    last_quote: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Describe the scheduled closure that a symbol is in, or return None if it trades.

    ``last_quote`` is the time of its last quote, see ``quote_beats_calendar``.
    """
    if not str(symbol or "").strip():
        return None
    try:
        now_utc = datetime.fromtimestamp(float(now_epoch), tz=timezone.utc)
    except Exception:
        return None

    closure = _closure_now(symbol, now_utc, symbol_info)
    if closure is None or quote_beats_calendar(last_quote, closure.start.timestamp(), now_utc.timestamp()):
        return None
    return _describe_closure(closure, now_utc, item, data_age_seconds)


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
        out["session_calendar"] = MARKET_SESSIONS[closure.venue]["exchange_calendar"]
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
                    # Some brokers stop five minutes before the exchange does, and ages are rounded.
                    and data_epoch >= closure.start.timestamp() - QUOTE_STALE_SECONDS - 1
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
    if timeframe_value in CALENDAR_TIMEFRAMES:
        # One missing day, week or month is too much. Less than an hour can come from a wrong time zone.
        stale_after = step_seconds
        is_old = timeframe_bar_open_epoch(observed_at, timeframe_value) - completed_at > 3600
    else:
        stale_after = int(step_seconds * policy_bars)
        is_old = age_seconds > stale_after
    data_stale = is_old or timestamp_in_future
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
    if timestamp_in_future:
        out["timestamp_in_future"] = True
        out["timestamp_warning"] = (
            f"The latest complete bar ends {future_skew_seconds:.0f} s ahead of the PC clock. "
            "Correct the PC clock before you rely on it."
        )
    now_utc = datetime.fromtimestamp(observed_at, tz=timezone.utc)
    has_name = bool(str(symbol or "").strip())
    closure = _closure_now(symbol, now_utc, None) if has_name else None
    if closure is not None and opened_at >= closure.start.timestamp() and age_seconds <= step_seconds:
        # This bar opened during the pause and has just closed, so the market does trade.
        closure = None
    if closure is not None:
        out.update(_describe_closure(closure, now_utc, item, None if timestamp_in_future else age_seconds))
    elif data_stale and has_name and freshness_hole_explained_by_session(
        symbol, last_completed_epoch=completed_at, cutoff_epoch=timeframe_bar_open_epoch(observed_at, timeframe_value),
        bar_seconds=step_seconds,
    ):
        # The market has opened again, but no bar can have closed since then.
        out["data_stale"] = data_stale = False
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
    if data_stale and not (closure is not None and out.get("freshness_policy_relaxed")):
        out["stale_warning"] = (
            "The last complete bar is older than it should be in an open market. "
            "The market may be paused, or newer bars are missing."
        )
    return out
