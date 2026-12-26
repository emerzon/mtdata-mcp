"""Connection to the MT5 terminal, its clock, and low-level data helpers.

MetaTrader stamps quotes, bars, deals and orders with the clock of the broker's server. For most forex brokers that is
New York time plus 7 hours. The adapter converts all times to UTC, and those in requests back. A few terminals keep UTC;
quotes and stored bars show which clock it is.
"""

import heapq
import importlib
import logging
import math
import os
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Iterator, NamedTuple, Optional, Tuple
from zoneinfo import ZoneInfo

from ..bootstrap.settings import NEW_YORK_PLUS_7, load_timezone, mt5_config
from ..shared.constants import (
    DATA_POLL_INTERVAL,
    DATA_READY_TIMEOUT,
    MAX_BARS_PER_READ,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ..shared.request_context import confirm_first_order
from ..shared.symbols import (
    _alnum_upper,
    is_probably_crypto_symbol,
    is_probably_forex_symbol,
)
from .coercion import exact_integer
from .freshness import QUOTE_LIVE_SECONDS, forex_closure_window
from .mt5_enums import account_trade_mode_name
from .quote import positive_quote_value, tick_epoch
from .symbol import symbol_suggestions_from_gateway
from .time import (
    PC_CLOCK_TOLERANCE_SECONDS,
    _broker_calendar_timezone,
    pc_clock_error,
    pc_clock_warning,
    present,
    set_pc_clock_error,
)

logger = logging.getLogger(__name__)

_SYMBOL_INFO_TTL_SECONDS = 5
_SYMBOL_INFO_TTL_MAX_SECONDS = 3600.0
_MT5_CONNECTION_FAILURE_MESSAGE = "Failed to connect to MetaTrader5. Ensure MT5 terminal is running."
_MT5_TIMESTAMP_MODE_NATIVE = "native_utc"
_MT5_TIMESTAMP_MODE_SERVER = "server_clock"
# The clocks that brokers use. The first one that fits the bars counts: if the bars of some weeks are missing,
# Athens looks like New York + 7, and London like UTC.
_BROKER_ZONES = (NEW_YORK_PLUS_7, "Europe/Athens", "UTC", "Europe/London")
_CLOCK_RECHECK_SECONDS = 60.0
_QUOTE_WATCH_SECONDS = 3.0
_QUOTE_WATCH_POLL_SECONDS = 0.1
_FOLLOWED_SYMBOLS = 5  # So many symbols show the present, those that were quoted last.
# A PC clock gains or loses less than this per second, which is 43 s a day. The worst one seen lost 21.
_PC_CLOCK_DRIFT = 0.0005
# The terminal reconnects to its broker by itself, which every call notices. A new login may help if it was logged out,
# but can block for MT5_TIMEOUT.
_BROKER_RETRY_SECONDS = 60.0
# While somebody logs in to another account, the terminal can show none for a moment. mtdata logs in only if that lasts.
_LOGGED_OUT_SECONDS = 10.0
_SYMBOL_VISIBILITY_LOCK_ENV = "MTDATA_SYMBOL_VISIBILITY_LOCK"
_VISIBILITY_LOCK_TIMEOUT = 15.0
# While a hidden symbol is switched on, other processes cannot read, and look 20 times a second whether they can again.
# Without a pause between two hidden symbols, they wait until all are read, or give up.
_PAUSE_FOR_OTHERS = 0.02
# With these codes the package gives up before a request leaves the computer: invalid arguments, automatic trading
# switched off, or no way to reach the terminal.
_NOT_SENT_CODES = frozenset({-2, -8, -10001, -10003, -10004})
_MARKET_ORDERS = {"BUY": 0, "SELL": 1, "CLOSE_BY": 8}
_MARKET_ORDER_SECONDS = 3.0  # Longer than a broker needs for one. That of the tests took 0.25 to 0.9 s.
ORDER_NOT_SENT = 0  # The retcode of such a request. No server uses it.


class MT5ConnectionError(RuntimeError):
    """Raised when the MT5 adapter cannot establish a usable connection."""


class HistoryRequestTooLargeError(ValueError):
    """Raised before the terminal is asked for more bars than it should load at once."""


class MT5TimestampConfigurationError(RuntimeError):
    """Raised when a live MT5 tick contradicts the broker timezone config."""


def _mt5_error_code(error: Any) -> Optional[int]:
    """Return the number from ``last_error``. Its text can hold account details and must not be logged."""
    if isinstance(error, (tuple, list)) and error and isinstance(error[0], int) and not isinstance(error[0], bool):
        return error[0]
    return None


def _data_ready_timing() -> tuple[float, float]:
    return float(DATA_READY_TIMEOUT), float(DATA_POLL_INTERVAL)


def _load_mt5_module() -> Any:
    """Resolve the live MetaTrader5 module on demand.

    Tests frequently replace ``sys.modules['MetaTrader5']`` after imports, so the
    adapter cannot hold a stale module reference.
    """
    return importlib.import_module("MetaTrader5")


# Reentrant lock serialising all MT5 COM calls so that concurrent
# asyncio.to_thread workers (MCP tool dispatch) cannot deadlock the
# single-threaded COM apartment used by the MetaTrader5 library.
# While the terminal is busy, the library also keeps Python's own lock. So no other thread runs then, and none of our
# time limits counts.
_mt5_lock = threading.RLock()


@lru_cache(maxsize=None)
def _visibility_lock(path: str) -> Any:
    """Return the lock that keeps other threads and other mtdata processes out. Its owner may take it again."""
    from filelock import FileLock

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return FileLock(path)


@contextmanager
def _symbol_visibility_snapshot_guard() -> Iterator[None]:
    """Serialize temporary symbol selection with visible-universe snapshots.

    Market Watch belongs to the terminal, so all mtdata processes see its changes.
    """
    lock = _visibility_lock(
        os.getenv(_SYMBOL_VISIBILITY_LOCK_ENV) or os.path.join(tempfile.gettempdir(), "mtdata-symbol-visibility.lock")
    )
    try:
        lock.acquire(timeout=_VISIBILITY_LOCK_TIMEOUT)
    except TimeoutError as exc:
        raise TimeoutError(
            "Another mtdata process has been reading a hidden symbol for more than "
            f"{_VISIBILITY_LOCK_TIMEOUT:.0f} s. Try again, or stop that process if it hangs."
        ) from exc
    try:
        yield
    finally:
        lock.release()


class Account(NamedTuple):
    """An account that the terminal shows. As a text it leaves out the number, which answers must not give away."""

    login: int
    server: str
    kind: Optional[str] = None  # demo, contest or real

    def __str__(self) -> str:
        return ", ".join(filter(None, (self.kind, self.server)))

    def is_same(self, other: "Account") -> bool:
        return self.login == other.login and self.server.casefold() == other.server.casefold()

    def in_words(self) -> str:
        return f"{f'a {self.kind}' if self.kind else 'an'} account at {self.server}"


class AccountChange(NamedTuple):
    """Somebody has logged in to another account in the terminal."""

    before: Account
    now: Account

    def __str__(self) -> str:
        if str(self.before) == str(self.now):
            return f"The terminal is now on another {self.now.in_words().partition(' ')[2]}."
        return f"The terminal is now on {self.now.in_words()}, before it was on {self.before.in_words()}."


def known_account(info: Any) -> Optional[Account]:
    """The account in what ``account_info`` returns, None if the terminal shows none at the moment."""
    try:
        login, server = exact_integer(info.login), str(info.server or "").strip()
    except (AttributeError, ValueError):
        return None
    return Account(login, server, account_trade_mode_name(getattr(info, "trade_mode", None))) if login and server else None


_call_account: ContextVar[Optional[SimpleNamespace]] = ContextVar("mtdata_call_account", default=None)


@contextmanager
def on_one_account() -> Iterator[SimpleNamespace]:
    """Send the orders of this block only to the account on which it began, whatever others log in to meanwhile.

    ``account`` of the result is the one that the first look at the connection finds. If the terminal shows none at that
    moment, it is the one that the clients have seen.
    """
    call = SimpleNamespace(account=None)
    token = _call_account.set(call)
    try:
        yield call
    finally:
        _call_account.reset(token)


class MT5Adapter:
    """Thin dynamic adapter around MetaTrader5.

    Every public method acquires ``_mt5_lock`` so that only one thread
    interacts with the underlying COM bridge at a time.  This prevents
    the deadlocks observed when ``asyncio.to_thread`` dispatches
    concurrent MCP tool calls from different worker threads.
    """

    def _module(self) -> Any:
        return _load_mt5_module()

    def _account_module(self) -> Any:
        """The package, for what reads or changes the account. Raises if MT5_LOGIN names another one."""
        mt5_connection.require_own_account()
        return self._module()

    def __dir__(self) -> list[str]:
        try:
            return sorted(set(object.__dir__(self)) | set(dir(self._module())))
        except Exception:
            return list(object.__dir__(self))

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)

    def initialize(self, *args, **kwargs):
        with _mt5_lock:
            return self._module().initialize(*args, **kwargs)

    def shutdown(self):
        with _mt5_lock:
            try:
                return self._module().shutdown()
            finally:
                clear_mt5_timestamp_mode_cache()

    def last_error(self):
        with _mt5_lock:
            return self._module().last_error()

    def symbol_info(self, symbol):
        return self._read_now("symbol_info", symbol)

    def symbol_select(self, symbol, visible=True):
        with _mt5_lock:
            return self._module().symbol_select(symbol, visible)

    def symbol_info_tick(self, symbol):
        return self._read_now("symbol_info_tick", symbol)

    def _read_now(self, method_name, symbol):
        module = self._module()
        clock = _known_clock(module, symbol).for_now()
        with _mt5_lock:
            found = getattr(module, method_name)(symbol)
        return _with_exact_fields(_normalize_object_times(found, mode=clock.mode, ahead=clock.ahead))

    def order_send(self, request):
        try:
            module = self._account_module()
        except MT5ConnectionError as exc:
            return _not_sent(str(exc))
        expiration = request.get("expiration")
        if expiration:
            clock = _known_clock(module, request.get("symbol")).for_now()
            on_terminal = _to_server_query_dt(expiration, mode=clock.mode) if clock.ahead is None else expiration + clock.ahead
            request = {**request, "expiration": int(on_terminal)}
        with _mt5_lock:
            if change := mt5_connection.moved_during_call():
                return _not_sent(str(change))
            module.terminal_info()  # A call that works clears older errors, so that the error below is of this request.
            cleared = _mt5_error_code(module.last_error()) == 1
            confirm_first_order()
            result = module.order_send(request)
            error = module.last_error() if result is None else None
        if cleared and _mt5_error_code(error) in _NOT_SENT_CODES:
            return _not_sent(str(error[1]))
        return _with_exact_fields(result)

    def order_check(self, request):
        module = self._account_module()
        with _mt5_lock:
            return module.order_check(request)

    def _read_open(self, method_name, filters):
        """Read positions or orders. A wrong time must never keep anybody from seeing and closing them."""
        module = self._account_module()
        clock = _known_clock(module)
        with _mt5_lock:
            rows = getattr(module, method_name)(**filters)
        return _normalize_object_rows(rows, mode=clock.mode, ahead=clock.ahead)

    def positions_get(self, **kwargs):
        return self._read_open("positions_get", kwargs)

    def orders_get(self, **kwargs):
        """Read the orders that wait.

        The terminal also lists a market order while the broker carries it out, such as the one behind a stop. Of these only
        the rest of a partly filled one waits, and one that takes longer: for an auction, or because the broker is slow.
        """
        rows = self._read_open("orders_get", kwargs)
        if not isinstance(rows, (list, tuple)):
            return rows
        module = self._module()
        market = {getattr(module, f"ORDER_TYPE_{name}", number) for name, number in _MARKET_ORDERS.items()}
        partial, just_now = getattr(module, "ORDER_STATE_PARTIAL", 3), present().timestamp() - _MARKET_ORDER_SECONDS
        return type(rows)(
            row for row in rows if getattr(row, "type", None) not in market or getattr(row, "state", None) == partial
            or getattr(row, "time_setup", 0) < just_now
        )

    def _history_get(self, method_name, window, kwargs):
        """Query past deals or orders between two times. No rows means that nothing happened there.

        Without times, ``position`` asks for all that belong to a position, and ``ticket`` for a past order or its deals.
        """
        module = self._account_module()
        mode = _terminal_mode(module)
        with _mt5_lock:
            rows = getattr(module, method_name)(*(_to_server_query_dt(bound, mode=mode) for bound in window), **kwargs)
            # MetaTrader calls the ticket of an order that it does not know, or that is still waiting, invalid (-2).
            if rows is None and "ticket" in kwargs and _mt5_error_code(module.last_error()) == -2:
                rows = ()
        return _normalize_object_rows(rows, mode=mode)

    def history_orders_get(self, *window, **kwargs):
        return self._history_get("history_orders_get", window, kwargs)

    def history_deals_get(self, *window, **kwargs):
        """``ticket`` means the order of the deals, ``deal`` the number of a deal itself."""
        if "deal" in kwargs:  # That is what the package means by ticket, although its documentation speaks of the order.
            return self._history_get("history_deals_get", (), {"ticket": kwargs["deal"]})
        if "ticket" not in kwargs:
            return self._history_get("history_deals_get", window, kwargs)
        # A past order knows its position, and one that has closed two positions by each other knows both.
        ticket = kwargs["ticket"]
        orders = self.history_orders_get(ticket=ticket)
        named = {getattr(order, name, 0) for order in orders or () for name in ("position_id", "position_by_id")}
        answers = [
            self._history_get("history_deals_get", (), {"position": position}) for position in {ticket, *named} - {0}
        ]
        if orders is None or None in answers:
            return None
        return tuple(deal for deals in answers for deal in deals if deal.order == ticket)

    def account_info(self):
        module = self._account_module()
        with _mt5_lock:
            return module.account_info()

    def terminal_info(self):
        with _mt5_lock:
            return self._module().terminal_info()

    def _copy(self, method_name, symbol, arguments, until=None):
        """Read bars or ticks. ``arguments`` gets a function that puts UTC times on the terminal's clock.

        For a time before its history, the terminal returns the oldest bar that it has. With ``until``, such rows are
        left out, so that nobody takes them for what was asked for.
        """
        module = self._module()
        mode = _terminal_mode(module, symbol)
        on_terminal = partial(_to_server_query_dt, mode=mode)
        with _mt5_lock:
            rows = getattr(module, method_name)(symbol, *arguments(on_terminal))
        if until is not None and "time" in (getattr(getattr(rows, "dtype", None), "names", None) or ()):
            rows = rows[rows["time"] <= _epoch_of(on_terminal(until))]
        return _with_exact_prices(_normalize_times_in_struct(rows, mode=mode))

    def _copy_rates(self, method_name, symbol, bars, arguments, attempts=None, until=None):
        """Read bars, and again if that failed but may work now. Callers need not repeat it.

        ``attempts`` is for callers that have other symbols to read, and come back later.
        """
        if bars > MAX_BARS_PER_READ:
            raise HistoryRequestTooLargeError(
                f"This request covers {int(bars):,} bars of {symbol}. mtdata loads at most {MAX_BARS_PER_READ:,} at once, "
                "because the terminal answers no program while it downloads old ones. Use a shorter period, fewer bars, "
                "a shorter indicator or a longer timeframe."
            )
        attempt = 0
        while True:
            attempt += 1
            _known_clock(self._module(), symbol)  # This can take seconds, in which others may use the terminal.
            _enforce_read_spacing()
            with _mt5_lock:
                rows = self._copy(method_name, symbol, arguments, until)
                if rows is not None:
                    return rows
                code = _mt5_error_code(self.last_error())
            logger.warning("event=mt5_read_failed operation=%s symbol=%s error_code=%s", method_name, symbol, code)
            if attempt >= (attempts or _attempts_worth_making(code)):
                return None
            if mt5_connection.connected and not mt5_connection.is_connected():
                mt5_connection._ensure_connection()
            time.sleep(_READ_RETRY_DELAY * attempt)

    def copy_rates_from(self, symbol, timeframe, dt_from, count, *, attempts=None):
        return self._copy_rates(
            "copy_rates_from", symbol, count, lambda raw: (timeframe, raw(dt_from), count), attempts, until=dt_from,
        )

    def copy_rates_range(self, symbol, timeframe, dt_from, dt_to):
        span = _to_utc_history_query_dt(dt_to) - _to_utc_history_query_dt(dt_from)
        seconds = next((TIMEFRAME_SECONDS[name] for name, value in TIMEFRAME_MAP.items() if value == timeframe), math.inf)
        return self._copy_rates(
            "copy_rates_range", symbol, span.total_seconds() / seconds,
            lambda raw: (timeframe, raw(dt_from), raw(dt_to)), until=dt_to,
        )

    def copy_rates_from_pos(self, symbol, timeframe, start_pos, count):
        return self._copy_rates(
            "copy_rates_from_pos", symbol, start_pos + count, lambda _raw: (timeframe, start_pos, count),
        )

    def oldest_bar_after(self, symbol, timeframe, moment) -> Optional[float]:
        """When the oldest bar opened, if all of the history is later than a moment. Not every terminal tells that."""
        rows = self._copy("copy_rates_from", symbol, lambda raw: (timeframe, raw(moment), 1))
        opened = float(rows["time"][0]) if rows is not None and len(rows) else 0.0
        return opened if opened > _epoch_of(moment) else None

    def copy_ticks_from(self, symbol, dt_from, count, flags):
        return self._copy("copy_ticks_from", symbol, lambda raw: (raw(dt_from), count, flags))

    def copy_ticks_range(self, symbol, dt_from, dt_to, flags):
        return self._copy("copy_ticks_range", symbol, lambda raw: (raw(dt_from), raw(dt_to), flags))

    def market_book_add(self, symbol):
        with _mt5_lock:
            return self._module().market_book_add(symbol)

    def market_book_get(self, symbol):
        with _mt5_lock:
            rows = self._module().market_book_get(symbol)
        return _normalize_object_rows(rows, mode=_MT5_TIMESTAMP_MODE_NATIVE)

    def market_book_release(self, symbol):
        with _mt5_lock:
            return self._module().market_book_release(symbol)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._module(), name)
        if callable(attr):
            def _locked(*a, **kw):
                with _mt5_lock:
                    return attr(*a, **kw)
            return _locked
        return attr


def _not_sent(reason: str) -> SimpleNamespace:
    """A reply for a request that did not leave this computer."""
    return SimpleNamespace(
        retcode=ORDER_NOT_SENT, comment=reason, deal=0, order=0, volume=0.0, price=0.0, bid=0.0, ask=0.0, request_id=0,
    )


mt5_adapter = MT5Adapter()
mt5 = mt5_adapter


def _raw_mt5_module() -> Any:
    if isinstance(mt5, MT5Adapter):
        return _load_mt5_module()
    return mt5


def _raw_symbol_info_tick(symbol: str) -> Any:
    with _mt5_lock:
        if isinstance(mt5, MT5Adapter):
            override = vars(mt5).get("symbol_info_tick")
            if callable(override):
                return override(symbol)
        return _raw_mt5_module().symbol_info_tick(symbol)


@lru_cache(maxsize=256)
def _cached_symbol_info(symbol: str, ttl_bucket: int):
    return mt5.symbol_info(symbol)


def _symbol_info_ttl_bucket(ttl_seconds: float) -> Optional[int]:
    try:
        ttl = float(ttl_seconds)
    except Exception:
        return None
    if not math.isfinite(ttl) or ttl <= 0.0:
        return None
    ttl = min(ttl, _SYMBOL_INFO_TTL_MAX_SECONDS)
    ttl_ns = max(int(math.ceil(ttl * 1_000_000_000.0)), 1)
    return time.monotonic_ns() // ttl_ns


def get_symbol_info_cached(symbol: str, ttl_seconds: float = _SYMBOL_INFO_TTL_SECONDS):
    """Fetch symbol info with a short-lived cache to reduce repeated MT5 calls."""
    bucket = _symbol_info_ttl_bucket(ttl_seconds)
    if bucket is None:
        return mt5.symbol_info(symbol)
    return _cached_symbol_info(symbol, bucket)


def clear_symbol_info_cache() -> None:
    """Clear the cached symbol info entries."""
    _cached_symbol_info.cache_clear()


def symbol_price_digits(*infos: Any, default: int = 0) -> int:
    """Return the first valid MT5 ``digits`` value from symbol info objects."""
    for info in infos:
        digits = symbol_price_digits_optional(info)
        if digits is not None:
            return digits
    return int(default)


def price_digits_optional(value: Any, *, max_digits: int = 15) -> Optional[int]:
    """Return exact display precision in a plausible broker range, including zero."""
    try:
        digits = exact_integer(value)
    except ValueError:
        return None
    if digits < 0 or digits > int(max_digits):
        return None
    return digits


def symbol_price_digits_optional(info: Any, *, max_digits: int = 15) -> Optional[int]:
    """Return digits when in a plausible broker range, else None."""
    try:
        return price_digits_optional(info.digits, max_digits=max_digits)
    except Exception:
        return None


def symbol_price_currency(*infos: Any) -> Optional[str]:
    """Return profit/margin currency from the first symbol info that has one."""
    for info in infos:
        for attr in ("currency_profit", "currency_margin"):
            try:
                value = getattr(info, attr, None)
            except Exception:
                value = None
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def money_digits(account: Any) -> int:
    """Decimals of the currency of an account: 2 for most, and 8 for BTC."""
    try:
        digits = exact_integer(getattr(account, "currency_digits", None))
    except ValueError:
        return 2
    return digits if 0 <= digits <= 8 else 2


def account_money_digits(gateway: Any) -> int:
    try:
        return money_digits(gateway.account_info())
    except Exception:
        return 2


def account_currency_from_gateway(gateway: Any) -> Optional[str]:
    """Return the MT5 deposit currency used by tick-value money fields."""
    try:
        account = gateway.account_info()
    except Exception:
        return None
    try:
        value = getattr(account, "currency", None)
    except Exception:
        return None
    if isinstance(value, str):
        currency = value.strip()
        if currency and not currency.startswith("<") and len(currency) <= 16:
            return currency
    return None


def symbol_price_currency_for(symbol: Any) -> Optional[str]:
    """Look up price currency via cached symbol info for a symbol name."""
    symbol_text = str(symbol or "").strip()
    if not symbol_text:
        return None
    try:
        info = get_symbol_info_cached(symbol_text)
    except Exception:
        return None
    return symbol_price_currency(info)


def symbol_price_point(*infos: Any) -> Optional[float]:
    """Return the first positive finite MT5 ``point`` value."""
    for info in infos:
        try:
            point_raw = getattr(info, "point", None)
        except Exception:
            point_raw = None
        if isinstance(point_raw, (int, float)) and not isinstance(point_raw, bool):
            point = float(point_raw)
            if math.isfinite(point) and point > 0.0:
                return point
    return None


def symbol_path(*infos: Any) -> str:
    """Return the first non-empty MT5 symbol path string."""
    for info in infos:
        try:
            path = getattr(info, "path", None)
        except Exception:
            path = None
        if isinstance(path, str) and path.strip():
            return path.strip()
    return ""


def symbol_candle_price_basis(*infos: Any) -> str:
    """Infer candle price basis from MT5 chart mode when available."""
    for info in infos:
        try:
            chart_mode = getattr(info, "chart_mode", None)
        except Exception:
            chart_mode = None
        if isinstance(chart_mode, str):
            normalized = chart_mode.strip().lower()
            if "bid" in normalized:
                return "bid"
            if "last" in normalized:
                return "last_trade"
        if isinstance(chart_mode, (int, float)) and not isinstance(chart_mode, bool):
            if int(chart_mode) == 0:
                return "bid"
            if int(chart_mode) == 1:
                return "last_trade"
    return "broker_chart_price"


def symbol_candle_price_basis_for(symbol: Any) -> str:
    """Look up candle price basis via cached symbol info for a symbol name."""
    symbol_text = str(symbol or "").strip()
    if not symbol_text:
        return "broker_chart_price"
    try:
        info = get_symbol_info_cached(symbol_text)
    except Exception:
        return "broker_chart_price"
    return symbol_candle_price_basis(info)


@dataclass(frozen=True)
class _TerminalClock:
    """The clock that the terminal keeps, and what shows it."""

    mode: str
    basis: str  # quotes, last_forex_quote, bars or assumed
    contradiction: Optional[str] = None
    ahead: Optional[float] = None  # If the setting is wrong: how far a quote that has just arrived is ahead of the PC clock
    settled: bool = False
    without_quotes: bool = False
    checked_at: float = 0.0

    def for_now(self) -> "_TerminalClock":
        """Return the clock for quotes and orders. They need no right setting while quotes arrive."""
        if self.contradiction and self.ahead is None:
            raise MT5TimestampConfigurationError(self.contradiction)
        return self


class _PcClock:
    """Measures how wrong the PC clock is with the newest quotes, because they carry the time of the broker.

    No quote comes from the future, so the present is at least the time of the newest one. If that has come since the last
    look, the present is at most as much later as that look is ago.
    """

    def __init__(self) -> None:
        self.quotes: Dict[str, float] = {}  # The symbols that were quoted last, and when. 0 if nobody has looked yet.
        self.looked_at = self.doubtful = -math.inf
        self.note(0.0, proven=False)

    def note(self, error: float, *, proven: bool = True) -> None:
        set_pc_clock_error(error)
        self.minus_steady = time.time() - time.monotonic()
        self.proven_at = time.monotonic() if proven else -math.inf

    def change(self) -> float:
        """How far the PC clock has been set ahead since its error was noted."""
        return time.time() - time.monotonic() - self.minus_steady

    def was_set(self) -> bool:
        """Tell whether somebody has set the PC clock by more than a second since its error was noted."""
        change, error = self.change(), pc_clock_error()
        if abs(change) > 0.05:
            # That makes a clock better, so its error shrinks by as much, at most to zero. The next quote shows it exactly.
            self.note(sorted((0.0, error, error - change))[1], proven=False)
        return abs(change) > 1.0

    def measure(self, module: Any, ahead: float) -> None:
        """Look for new quotes, which takes 0.1 ms. The terminal's clock is ``ahead`` seconds ahead of UTC."""
        began, before = time.monotonic(), self.quotes
        self.quotes = quotes = {name: _raw_quote_time(module, name) or quoted for name, quoted in before.items()}
        # The terminal can be busy with other programs for seconds, so what is new can be as old as the last look's begin.
        now = time.monotonic()
        since, self.looked_at = now - self.looked_at, began
        error = pc_clock_error() - self.change()  # Windows can also correct the PC clock little by little.
        leads = {name: quoted - ahead - time.time() for name, quoted in quotes.items() if quoted != before[name]}
        leads = {name: lead for name, lead in leads.items() if abs(lead - error) <= QUOTE_LIVE_SECONDS}
        # A single quote can be wrong. Something else has to show its time within a second: what is known already, another
        # symbol, the quote right before it, or the next one.
        shown = [self.doubtful, *leads.values()]
        sure = {
            name: lead for name, lead in leads.items()
            if lead <= error + 1.0 or sum(abs(lead - other) <= 1.0 for other in shown) > 1
            or _has_tick_right_before(module, name, quotes[name])
        }
        if not sure:
            self.doubtful = max(leads.values(), default=self.doubtful)
            return
        self.doubtful, newest = -math.inf, max(sure.values())
        arrived = max((lead for name, lead in sure.items() if 0 < before[name] < quotes[name]), default=math.inf)
        if arrived + since + 0.5 < error:  # A quote needs up to half a second to get here.
            error = arrived  # The PC clock is fast.
        # What was known already gets less certain with time. A PC clock that nothing has proven may be a second fast.
        self.note(max(newest, error - min(1.0, (now - self.proven_at) * _PC_CLOCK_DRIFT)))


def _has_tick_right_before(module: Any, symbol: str, quoted: float) -> bool:
    """Tell whether the symbol had another tick in the second before this quote. MetaTrader searches by whole seconds."""
    second = int(quoted)
    with suppress(Exception), _mt5_lock:
        ticks = module.copy_ticks_range(symbol, second - 1, second + 1, module.COPY_TICKS_ALL)
        return any(0 < round(quoted * 1000) - at <= 1000 for at in ticks["time_msc"].tolist())
    return False


_terminal_clock: Optional[_TerminalClock] = None
_pc_clock = _PcClock()


def clear_mt5_timestamp_mode_cache() -> None:
    """Forget what the terminal showed, because the terminal, server or setting has changed."""
    global _terminal_clock, _pc_clock
    _terminal_clock, _pc_clock = None, _PcClock()
    if mt5_config.server_tz_detected:
        mt5_config.server_tz_name, mt5_config.server_tz_detected = None, False


def _configured_server_offset_seconds(at_epoch: float) -> int:
    try:
        at_time = datetime.fromtimestamp(float(at_epoch), tz=timezone.utc)
        return int(mt5_config.get_time_offset_seconds(at_time))
    except Exception:
        return 0


def _possible_clocks(at_epoch: float) -> Dict[str, int]:
    """Return how many seconds the terminal can be ahead of UTC: as the setting says, or not at all.

    While that is the same, as with London in winter, the setting counts, because times from the summer need it.
    """
    offset, in_half_a_year = (_configured_server_offset_seconds(at_epoch + days * 86_400.0) for days in (0, 182))
    clocks = {_MT5_TIMESTAMP_MODE_SERVER: offset} if offset or in_half_a_year else {}
    if offset or not clocks:
        clocks[_MT5_TIMESTAMP_MODE_NATIVE] = 0
    return clocks


def _raw_quote_time(module: Any, symbol: str) -> Optional[float]:
    with suppress(Exception), _mt5_lock:
        return tick_epoch(module.symbol_info_tick(symbol))
    return None


def _visible_quotes(module: Any) -> Dict[str, float]:
    """Return when visible symbols were last quoted, on the terminal's clock. One list holds them all."""
    quotes: Dict[str, float] = {}
    with suppress(Exception), _mt5_lock:
        for row in module.symbols_get() or ():
            quoted = positive_quote_value(getattr(row, "time", None))
            # The times of a custom symbol come from the program that makes it, and can lie hours ahead.
            if quoted is not None and getattr(row, "visible", False) and getattr(row, "custom", False) is not True:
                quotes[str(row.name)] = quoted
    return quotes


def _quotes_are_due(names: Iterable[str], forex_is_open: bool) -> bool:
    """Crypto is quoted at any time and forex outside its closures. Other symbols may pause."""
    return any(
        is_probably_crypto_symbol(name) or (forex_is_open and is_probably_forex_symbol(name))
        for name in names
    )


def _wait_for_quote(module: Any, quotes: Dict[str, float]) -> Optional[float]:
    """Wait for the next quote and return how far its time is ahead of the PC clock.

    Unlike the time of an older quote, that of a quote that has just arrived is the terminal's present.
    """
    deadline = time.monotonic() + _QUOTE_WATCH_SECONDS
    while time.monotonic() < deadline:
        time.sleep(_QUOTE_WATCH_POLL_SECONDS)
        arrived = {name: quoted for name, quoted in _visible_quotes(module).items() if quoted > quotes.get(name, quoted)}
        if arrived:
            name = max(arrived, key=arrived.__getitem__)
            return (_raw_quote_time(module, name) or arrived[name]) - time.time()
    return None


def _week_openings(module: Any, symbol: str) -> list[int]:
    """Return when some weeks of a forex pair opened, on the terminal's clock.

    They are the newest ones in winter, in summer, and between the days on which New York and Europe change their
    clocks. Only together do they tell New York + 7, Athens, London and clocks without summer time apart.
    """
    new_york, athens = (load_timezone(zone) for zone in _BROKER_ZONES[:2])
    now = present().replace(hour=22, minute=0, second=0, microsecond=0)
    sunday = now - timedelta(days=(now.weekday() + 1) % 7 or 7)
    weeks: Dict[Any, datetime] = {}
    for weeks_ago in range(53):
        opening = sunday - timedelta(weeks=weeks_ago)
        weeks.setdefault(tuple(opening.astimezone(zone).utcoffset() for zone in (new_york, athens)), opening)
    openings: list[int] = []
    half_a_day = timedelta(hours=12)
    for opening in weeks.values():
        with suppress(Exception), _mt5_lock:
            until = opening + half_a_day
            bars = module.copy_rates_range(symbol, module.TIMEFRAME_H1, opening - half_a_day, until)
            # For a week before its history, the terminal returns the oldest bar that it has. That says nothing.
            openings += [int(bar["time"]) for bar in bars[:1] if bar["time"] <= until.timestamp()]
    return openings


def _zone_in_bars(module: Any, names: Iterable[str]) -> Optional[str]:
    """Find the broker's clock in the bars: forex weeks open on Sunday at 17:00 in New York.

    Two pairs have to agree. None means that the bars do not show it.
    """
    majors = ("EURUSD", "GBPUSD", "USDJPY")
    pairs = sorted(filter(is_probably_forex_symbol, names), key=lambda name: (not name.startswith(majors), name))[:2]

    def _fits(zone: str, opening: int) -> bool:
        local = datetime(1970, 1, 1, tzinfo=load_timezone(zone)) + timedelta(seconds=opening)
        in_new_york = local.astimezone(ZoneInfo("America/New_York"))
        return (in_new_york.weekday(), in_new_york.hour) == (6, 17)

    found = set()
    for symbol in pairs:
        openings = _week_openings(module, symbol)
        fitting = (zone for zone in _BROKER_ZONES if openings and all(_fits(zone, opening) for opening in openings))
        found.add(next(fitting, None))
    return found.pop() if len(pairs) == 2 and len(found) == 1 else None


def _clock_contradiction(evidence: str, zone_in_bars: Optional[str]) -> str:
    """Say what is wrong with the clocks, and what to do. The stored bars can acquit the setting."""
    if zone_in_bars is not None and zone_in_bars == _configured_clock():
        return (
            f"{evidence}, but it should be {_configured_server_offset_seconds(time.time()) // 60} minutes ahead: the "
            f"stored bars show that MT5 keeps {zone_in_bars}. So the PC clock is wrong. Correct it. (Right after New York "
            "has changed its clocks, wait some minutes until the broker has done so, too.)"
        )
    fitting = (
        f"MT5_SERVER_TZ={zone_in_bars}, which fits the stored bars"
        if zone_in_bars
        else f"for most forex brokers MT5_SERVER_TZ={NEW_YORK_PLUS_7}"
    )
    if mt5_config.time_offset_minutes:
        fitting += "; remove MT5_TIME_OFFSET_MINUTES, which overrides it"
    return (
        f"{evidence}, so it cannot be right that MT5 keeps {_configured_clock()}. Either the broker's clock is not set "
        f"or wrong, or the PC clock is wrong. Set the broker's clock in .env ({fitting}) and restart mtdata, or "
        "correct the PC clock."
    )


def _clock_shown_by(
    quotes: Dict[str, float], lead: float, clocks: Dict[str, int], closure: Optional[Tuple[datetime, datetime]]
) -> Optional[_TerminalClock]:
    """Tell the terminal's clock from the times of its last quotes, if they show it.

    No quote comes from the future. So a quote that is ahead of UTC proves a broker clock, but one that
    is not proves nothing: on a broker clock it may be as old as the offset.
    """
    possible = [mode for mode, ahead in clocks.items() if lead <= ahead + PC_CLOCK_TOLERANCE_SECONDS]
    if len(possible) == 1 < len(clocks):
        return _TerminalClock(possible[0], "quotes", settled=True)
    if closure is not None:
        # The last forex quotes came right before the close, on whatever clock. Clocks may have changed since then.
        last = max((quoted for name, quoted in quotes.items() if is_probably_forex_symbol(name)), default=0.0)
        late = last - closure[0].timestamp()
        mode = _clock_at(late, _possible_clocks(closure[0].timestamp()))
        if mode is not None:
            return _TerminalClock(mode, "last_forex_quote", settled=True)
        if len(clocks) == 1 and late > 0 and _clock_at(lead, clocks) is None:
            evidence = f"The last forex quote seems to come {round(late / 60)} minutes after the close"
            return _TerminalClock(next(iter(clocks)), "assumed", _clock_contradiction(evidence, None))
    return None


def _clock_at(lead: float, clocks: Dict[str, int]) -> Optional[str]:
    return next((mode for mode, ahead in clocks.items() if abs(lead - ahead) <= PC_CLOCK_TOLERANCE_SECONDS), None)


def _look_at_quotes(module: Any, symbol: str, known: Optional[_TerminalClock]) -> _TerminalClock:
    """Find out which clock the terminal keeps, and which symbols show the present best."""
    quotes = _visible_quotes(module)
    own_quote = _raw_quote_time(module, symbol) if symbol else None
    if own_quote is not None:
        quotes[symbol] = own_quote
    if known is not None and not known.settled:
        known = None
    if known is None and not mt5_config.server_tz_name and not mt5_config.time_offset_minutes:
        zone = _zone_in_bars(module, quotes)
        if zone == "UTC":
            known = _TerminalClock(_MT5_TIMESTAMP_MODE_NATIVE, "bars", settled=True)
        elif zone is not None:
            mt5_config.server_tz_name, mt5_config.server_tz_detected = zone, True
            known = _TerminalClock(_MT5_TIMESTAMP_MODE_SERVER, "bars", settled=True)
            logger.info("The stored bars show that MT5 keeps broker time. To skip this check, set MT5_SERVER_TZ=%s.", zone)

    now = time.time()
    clocks = _possible_clocks(now)
    clock = known or _TerminalClock(next(iter(clocks)), "assumed", without_quotes=not quotes)
    if not quotes:
        return clock

    latest = now + max(clocks.values()) + PC_CLOCK_TOLERANCE_SECONDS
    possible = (name for name, quoted in quotes.items() if quoted <= latest)
    followed = heapq.nlargest(_FOLLOWED_SYMBOLS, possible, key=quotes.__getitem__)
    _pc_clock.quotes = {name: _pc_clock.quotes.get(name, 0.0) for name in followed}
    lead = max(quotes.values()) - now
    closure = forex_closure_window(datetime.fromtimestamp(now, tz=timezone.utc))
    if not clock.settled:
        clock = _clock_shown_by(quotes, lead, clocks, closure) or clock
    # What the terminal's clock leaves of the lead is an error of the PC clock or the age of the newest quote.
    error = lead - clocks.get(clock.mode, 0)
    early = error - pc_clock_error()
    due = _quotes_are_due(quotes, closure is None)
    if early > QUOTE_LIVE_SECONDS or due and (early < -QUOTE_LIVE_SECONDS or clock.basis == "assumed"):
        arrived = _wait_for_quote(module, quotes)
        mode = None
        if arrived is not None:
            lead = arrived
            mode = _clock_at(arrived, {clock.mode: clocks.get(clock.mode, 0), **clocks})
        if mode == _MT5_TIMESTAMP_MODE_NATIVE and len(clocks) > 1 and _zone_in_bars(module, quotes) == _configured_clock():
            mode = None  # The terminal does keep broker time. It looks like UTC because the PC clock is hours fast.
        if mode is not None:
            _pc_clock.note(arrived - clocks.get(mode, 0))
            return _TerminalClock(mode, "quotes", settled=True)
        if arrived is not None or early > PC_CLOCK_TOLERANCE_SECONDS:
            evidence = f"The newest MT5 quote is {round(abs(lead) / 60)} minutes {'ahead of' if lead > 0 else 'behind'}"
            return _TerminalClock(
                next(iter(clocks)), "assumed",
                _clock_contradiction(f"{evidence} the PC clock", _zone_in_bars(module, quotes)), ahead=arrived,
            )
    return clock


def _known_clock(module: Any, symbol: str = "") -> _TerminalClock:
    """Return the clock that the terminal keeps. The quotes of all symbols are checked once a minute."""
    global _terminal_clock
    clock, was_set = _terminal_clock, _pc_clock.was_set()
    if clock is None or was_set or time.monotonic() - clock.checked_at >= _CLOCK_RECHECK_SECONDS:
        clock = _terminal_clock = replace(_look_at_quotes(module, symbol, clock), checked_at=time.monotonic())
        _measure_pc_clock(module, clock)
    return clock


def _measure_pc_clock(module: Any, clock: _TerminalClock) -> None:
    if not clock.contradiction:
        with _mt5_lock:  # Two threads that look at once would take each other's last look for their own.
            _pc_clock.measure(module, _possible_clocks(time.time()).get(clock.mode, 0))


def _terminal_mode(module: Any, symbol: str = "") -> str:
    """Return the clock to read the past with: bars, ticks and deals.

    Raises MT5TimestampConfigurationError if quotes contradict the setting.
    """
    clock = _known_clock(module, symbol)
    if clock.contradiction:
        raise MT5TimestampConfigurationError(clock.contradiction)
    return clock.mode


def broker_now_epoch() -> float:
    """Return the present time in UTC. The quotes correct the PC clock if it is wrong.

    A process that has just started has to connect for that. If it cannot, the PC clock counts.
    """
    if not mt5_connection.connected:
        mt5_connection._ensure_connection()
    with suppress(ImportError):
        module = _raw_mt5_module()
        _measure_pc_clock(module, _known_clock(module))
    return time.time() + pc_clock_error()


def broker_now() -> datetime:
    """Return the present time in UTC as a datetime, corrected like ``broker_now_epoch``."""
    return datetime.fromtimestamp(broker_now_epoch(), tz=timezone.utc)


def newest_quote_epoch() -> float:
    """Return when a symbol in Market Watch was last quoted, in UTC, or 0 if nothing shows it.

    The broker's clock has reached this time for sure. A PC clock that is up to ``QUOTE_LIVE_SECONDS`` fast looks right,
    because a quote may be that old.
    """
    module = _raw_mt5_module()
    clock, newest = _known_clock(module), max(_visible_quotes(module).values(), default=0.0)
    return 0.0 if clock.contradiction or not newest else _mt5_epoch_to_utc(newest, mode=clock.mode)


def get_mt5_timestamp_mode() -> str:
    """Return the clock that times from the terminal are read with at present."""
    return _terminal_clock.mode if _terminal_clock is not None else _MT5_TIMESTAMP_MODE_NATIVE


def _server_epoch_to_utc(epoch_seconds: float) -> Tuple[float, bool]:
    """Convert broker time to UTC, and tell whether the result may be off by an hour.

    When clocks go back, one hour occurs twice. When they go forward, one hour does not exist, but brokers
    that change a few minutes late still use it. Both are read as standard time, unless that is yet to come.
    """
    local = datetime(1970, 1, 1) + timedelta(seconds=float(epoch_seconds))
    zone = _broker_calendar_timezone(local.replace(tzinfo=timezone.utc))
    offsets = [local.replace(tzinfo=zone, fold=fold).utcoffset().total_seconds() for fold in (0, 1)]
    standard, summer = (epoch_seconds - pick(offsets) for pick in (min, max))
    latest = present().timestamp() + QUOTE_LIVE_SECONDS
    return (summer if summer <= latest < standard else standard), standard != summer


def _server_times_to_utc(seconds: Any, *, in_order: bool) -> Tuple[Any, Any]:
    """Convert an array of whole seconds by the rule of ``_server_epoch_to_utc``.

    ``in_order`` is for bars: if both passes of a repeated hour are there, their order tells them apart.
    """
    import numpy as np
    import pandas as pd

    zone, hour = _broker_calendar_timezone(present()), pd.Timedelta(hours=1)

    def _read(local: Any, ambiguous: Any, nonexistent: Any) -> Any:
        times = pd.to_datetime(local.astype(np.int64), unit="s")
        return times.tz_localize(zone, ambiguous=ambiguous, nonexistent=nonexistent).as_unit("s").asi8.astype(float)

    # Looking up 100,000 times takes 0.2 s. Clocks change on quarter hours, so one time in each is enough.
    quarters, places = np.unique(seconds // 900 * 900, return_inverse=True)
    standard, summer = (
        seconds + (_read(quarters, np.full(len(quarters), is_summer), shift) - quarters)[places]
        for is_summer, shift in ((False, hour), (True, -hour))
    )
    uncertain = standard != summer
    if in_order and uncertain.any() and not (np.diff(seconds) > 0).all():
        with suppress(Exception):
            return _read(seconds, "infer", hour), uncertain
    latest = present().timestamp() + QUOTE_LIVE_SECONDS
    return np.where((summer <= latest) & (standard > latest), summer, standard), uncertain


def _mt5_epoch_to_utc(
    epoch_seconds: float,
    *,
    mode: Optional[str] = None,
) -> float:
    """Convert an MT5 epoch to UTC according to the detected terminal mode."""
    resolved = mode or get_mt5_timestamp_mode()
    if str(resolved) != _MT5_TIMESTAMP_MODE_SERVER:
        return float(epoch_seconds)
    return _server_epoch_to_utc(float(epoch_seconds))[0]


def _configured_clock() -> str:
    """Name the configured broker clock, for texts."""
    if mt5_config.time_offset_minutes:
        return f"UTC{mt5_config.time_offset_minutes / 60:+g} h"
    return str(mt5_config.server_tz_name or "UTC")


def terminal_clock_warning() -> Optional[str]:
    """Say so if the times rest on an assumption, or if the quotes even contradict it."""
    clock, zone = _terminal_clock, mt5_config.server_tz_name
    if clock is not None and clock.contradiction:
        return clock.contradiction
    if clock is None or clock.basis != "assumed":
        return None
    if _configured_clock() != "UTC":
        return (
            f"No quote shows at present which clock MT5 keeps. All times assume broker time ({_configured_clock()}); "
            "they are wrong by that offset if this terminal keeps UTC."
        )
    return None if zone or clock.without_quotes else (
        "The broker's clock is not set, and nothing shows at present which one MT5 keeps. All times assume UTC. With most "
        f"forex brokers they are 2 or 3 hours late then, until you set MT5_SERVER_TZ={NEW_YORK_PLUS_7}."
    )


def terminal_warnings() -> list[Dict[str, str]]:
    """Say what is wrong at present: no broker, an assumed or a wrong clock of the terminal, or a wrong PC clock."""
    refuted = _terminal_clock is not None and _terminal_clock.contradiction
    texts = {
        "mt5_broker_connection_error": broker_connection_warning(),
        "mt5_clock_error" if refuted else "mt5_clock_assumed": terminal_clock_warning(),
        "pc_clock_wrong": pc_clock_warning(),
    }
    return [{"code": code, "message": text} for code, text in texts.items() if text]


def describe_mt5_time_normalization() -> Dict[str, Any]:
    """Describe the clock that the last times from the terminal were read with."""
    timestamp_mode = get_mt5_timestamp_mode()
    server_clock_mode = timestamp_mode == _MT5_TIMESTAMP_MODE_SERVER
    metadata: Dict[str, Any] = {
        "raw_time_basis": (
            "mt5_server_clock_epoch" if server_clock_mode else "mt5_utc_epoch"
        ),
        "time_basis": "utc",
        "time_normalization": (
            "server_clock_to_utc" if server_clock_mode else "mt5_utc_native"
        ),
        "timestamp_mode": timestamp_mode,
    }
    if _terminal_clock is not None:
        metadata["clock_basis"] = _terminal_clock.basis
    if mt5_config.server_tz_name:
        metadata["broker_server_tz"] = mt5_config.server_tz_name
    elif mt5_config.time_offset_minutes:
        metadata["session_utc_offset_seconds"] = mt5_config.time_offset_minutes * 60
    if server_clock_mode:
        metadata["broker_utc_offset_seconds"] = _configured_server_offset_seconds(time.time())
        keeps = "is assumed to keep" if metadata.get("clock_basis") == "assumed" else "keeps"
        metadata["timezone_note"] = f"MT5 {keeps} broker time ({_configured_clock()}). All times are converted to UTC."
    else:
        metadata["timezone_note"] = (
            f"MT5 keeps UTC. Trading days and sessions follow {_configured_clock()}."
        )
    return metadata


def _rates_to_df(rates: Any):
    """Convert MT5 rates into a DataFrame.

    Low-level MT5 copy helpers already normalize their timestamp fields to UTC,
    so this function must not apply another broker timezone offset.
    """
    import pandas as pd

    return pd.DataFrame(rates)


def _to_server_query_dt(dt: Any, *, mode: str) -> Any:
    """Return an MT5 query bound on the terminal's detected clock axis."""
    if isinstance(dt, (int, float)) and not isinstance(dt, bool):
        epoch = float(dt)
        if str(mode) == _MT5_TIMESTAMP_MODE_SERVER:
            epoch += float(_configured_server_offset_seconds(epoch))
        return epoch
    utc_dt = _to_utc_history_query_dt(dt)
    if str(mode) != _MT5_TIMESTAMP_MODE_SERVER:
        return utc_dt
    offset_seconds = _configured_server_offset_seconds(utc_dt.timestamp())
    return datetime.fromtimestamp(
        utc_dt.timestamp() + float(offset_seconds),
        tz=timezone.utc,
    )


def _epoch_of(moment: Any) -> float:
    return moment.timestamp() if isinstance(moment, datetime) else float(moment)


def _to_utc_history_query_dt(dt: Any) -> datetime:
    """Convert a datetime to a UTC-aware instant for MT5 history_* queries."""
    if isinstance(dt, (int, float)) and not isinstance(dt, bool):
        return datetime.fromtimestamp(float(dt), tz=timezone.utc)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_PRICES_IN_ROWS = ("open", "high", "low", "close", "bid", "ask", "last")
_PRICES_IN_OBJECTS = (
    "bid", "ask", "last", "price", "price_open", "price_current", "price_stoplimit", "sl", "tp", "session_close",
)
_EXACT_DIGITS = 15  # So many decimal digits of a number can be trusted.


def _with_exact_prices(rows: Any) -> Any:
    """Take the rounding error out of the prices of bars or ticks.

    The terminal returns some prices as 1.1160700000000001 instead of 1.11607: 3% of those of EURUSD, and 14% in some
    hours of GBPUSD. A bar with such a low would seem not to touch a stop at 1.11607.
    """
    names = getattr(getattr(rows, "dtype", None), "names", None) or ()
    fields = [field for field in _PRICES_IN_ROWS if field in names]
    if not fields:
        return rows
    import numpy as np

    out = rows if rows.flags.writeable else rows.copy()
    for field in fields:
        prices = np.asarray(out[field], dtype=float)
        largest = np.abs(prices[np.isfinite(prices)]).max(initial=0.0)
        if largest > 0:
            exact = np.round(prices, min(22, _EXACT_DIGITS - 1 - math.floor(math.log10(largest))))
            # Next to a price of a wholly different size, too few digits are left for the others. These stay as they are.
            out[field] = np.where(np.isclose(exact, prices, rtol=1e-15, atol=0), exact, prices)
    return out


def _with_exact_fields(obj: Any) -> Any:
    """Take the rounding error out of the prices of a quote, deal, order, position, level of the book or reply."""
    changes = {}
    for field in _PRICES_IN_OBJECTS:
        price = getattr(obj, field, None)
        if isinstance(price, float) and math.isfinite(price):
            exact = float(f"{price:.{_EXACT_DIGITS}g}")
            if exact != price:
                changes[field] = exact
    return _with_changes(obj, changes) if changes else obj


def _fields_of(obj: Any) -> Optional[Dict[str, Any]]:
    """The values of an object that the terminal or a test has made."""
    if hasattr(obj, "_asdict"):
        return dict(obj._asdict())
    if hasattr(obj, "__dict__"):
        return {key: value for key, value in vars(obj).items() if not key.startswith("_") and not callable(value)}
    return None


def _with_changes(obj: Any, changes: Dict[str, Any]) -> Any:
    return obj._replace(**changes) if hasattr(obj, "_replace") else SimpleNamespace(**{**(_fields_of(obj) or {}), **changes})


_MT5_TIME_FIELDS = (
    "time",
    "time_msc",
    "time_setup",
    "time_setup_msc",
    "time_done",
    "time_done_msc",
    "time_update",
    "time_update_msc",
    "time_expiration",
    "expiration",
)


def _normalize_times_in_struct(arr: Any, *, mode: str) -> Any:
    """Convert the times of bars or ticks to UTC. Ticks with a doubtful hour get a field time_ambiguous."""
    names = getattr(getattr(arr, "dtype", None), "names", None) or ()
    fields = [field for field in _MT5_TIME_FIELDS if field in names]
    if str(mode) != _MT5_TIMESTAMP_MODE_SERVER or not fields:
        return arr
    import numpy as np
    from numpy.lib.recfunctions import append_fields

    out = arr if arr.flags.writeable else arr.copy()
    bars = "close" in names
    ambiguous = np.zeros(len(out), dtype=bool)
    for field in fields:
        values = np.asarray(out[field], dtype=float)
        valid = np.isfinite(values) & (values > 0.0)
        if not valid.any():
            continue
        # Convert whole seconds, so that no rounding can touch the milliseconds of a tick.
        scale = 1000.0 if field.endswith("_msc") else 1.0
        seconds, remainder = np.divmod(values[valid], scale)
        utc, uncertain = _server_times_to_utc(seconds, in_order=bars)
        converted = values.copy()
        converted[valid] = utc * scale + remainder
        out[field] = converted
        ambiguous[valid] |= uncertain
    if ambiguous.any():
        logger.warning("%d times may be off by an hour, because %s changed its clock.", ambiguous.sum(), _configured_clock())
        if not bars:
            out = append_fields(out, "time_ambiguous", ambiguous, usemask=False)
    return out


def _normalize_object_times(obj: Any, *, mode: str, ahead: Optional[float] = None) -> Any:
    """Convert the times of a quote, deal, order or position to UTC. A doubtful hour adds time_ambiguous.

    ``ahead`` replaces a setting that is wrong: the terminal is ahead of the PC clock by so many seconds.
    """
    if obj is None or ahead is None and str(mode) != _MT5_TIMESTAMP_MODE_SERVER:
        return obj
    data = _fields_of(obj)
    if data is None:
        return obj
    times: Dict[str, float] = {}
    ambiguous = False
    for field in _MT5_TIME_FIELDS:
        value = positive_quote_value(data.get(field))
        if value is None:
            continue
        scale = 1000.0 if field.endswith("_msc") else 1.0
        seconds, remainder = divmod(value, scale)
        utc, uncertain = _server_epoch_to_utc(seconds) if ahead is None else (seconds - ahead, False)
        times[field] = utc * scale + remainder
        ambiguous |= uncertain
    if not times:
        return obj
    if ambiguous:
        return SimpleNamespace(**{**data, **times, "time_ambiguous": True})
    return _with_changes(obj, times)


def _normalize_object_rows(rows: Any, *, mode: str, ahead: Optional[float] = None) -> Any:
    """Give a list of deals, orders, positions or levels of the book UTC times and exact prices."""
    if rows is None:
        return None
    return (list if isinstance(rows, list) else tuple)(
        _with_exact_fields(_normalize_object_times(row, mode=mode, ahead=ahead)) for row in rows
    )


_READ_RETRY_DELAY = 0.5
# Seconds between two reads of bars. The terminal also serves live programs, but no limit of it is documented, and
# 0.05 s let a scan see only 600 symbols in 30 s.
_MT5_READ_MIN_SPACING = 0.01
_mt5_last_read_ts: float = 0.0  # monotonic timestamp of last read call
_spacing_lock = threading.Lock()


def _enforce_read_spacing() -> None:
    """Sleep if needed to honour minimum spacing between MT5 read calls.

    Call it without ``_mt5_lock``. During the pause others may use the terminal, orders above all.
    """
    global _mt5_last_read_ts
    with _spacing_lock:
        gap = _MT5_READ_MIN_SPACING - (time.monotonic() - _mt5_last_read_ts)
        if gap > 0:
            time.sleep(gap)
        _mt5_last_read_ts = time.monotonic()


def _terminal_was_unreachable(error_code: Optional[int]) -> bool:
    """Tell whether a read failed because the terminal gave no answer. It may have the data."""
    return error_code is not None and error_code <= -10_000


def _attempts_worth_making(error_code: Optional[int]) -> int:
    """Tell how often to try a read that failed with this code of MetaTrader."""
    if _terminal_was_unreachable(error_code):
        return 3  # It may come back.
    if error_code in {-2, -3, -5, -6, -7}:
        return 1  # Wrong parameters, memory, version, login, unsupported: it would fail again.
    return 2  # The cause is unclear. The terminal may have started to download the history.


def _mt5_copy_rates_from(symbol: str, timeframe, to_dt_utc: datetime, count: int, **options):
    return mt5.copy_rates_from(symbol, timeframe, to_dt_utc, count, **options)


def _mt5_copy_rates_range(symbol: str, timeframe, from_dt_utc: datetime, to_dt_utc: datetime):
    return mt5.copy_rates_range(symbol, timeframe, from_dt_utc, to_dt_utc)


def _mt5_copy_rates_from_pos(symbol: str, timeframe, start_pos: int, count: int):
    return mt5.copy_rates_from_pos(symbol, timeframe, start_pos, count)


def _forget_terminal() -> None:
    """Drop everything that was learned about a terminal, because another one may answer now."""
    clear_symbol_info_cache()
    clear_mt5_time_alignment_cache()
    clear_mt5_timestamp_mode_cache()


class MT5Connection:
    """The one connection of this process, and the account that it works with.

    ``account`` is the one that the clients of this process have seen. If another one is logged in, live requests are
    refused until somebody has seen that, see ``account_change``.
    """

    _failures = 0

    def __init__(self):
        self._lock = threading.RLock()
        self.connected = False
        self._connection_identity: Optional[tuple[Optional[int], Optional[str]]] = None
        self.last_error: Optional[str] = None
        self.broker_lost_at: Optional[float] = None
        self._next_attempt = 0.0
        self.account: Optional[Account] = None
        self._shown: Optional[Account] = None  # by the terminal, the last time that it showed one
        self._present: Optional[Account] = None  # None if it showed none at the last look
        self._logged_out_since: Optional[float] = None

    @staticmethod
    def _same_server(configured: Optional[str], connected: Optional[str]) -> bool:
        configured_name = str(configured or "").strip().casefold()
        connected_name = str(connected or "").strip().casefold()
        return bool(configured_name and connected_name == configured_name)

    def _notice(self, info: Any) -> Optional[Account]:
        """Remember the account that the terminal shows. A moment without one is no change."""
        self._present = account = known_account(info)
        if (call := _call_account.get()) is not None and call.account is None:
            call.account = account or self.account  # While somebody logs in, only the last one is known.
        if account is None:
            return None
        if self._shown is not None and not account.is_same(self._shown):
            logger.warning("%s", AccountChange(self._shown, account))
        self._shown, self.account = account, self.account or account
        return account

    def _look_at_account(self) -> Optional[Account]:
        """The account that the terminal shows now, whichever MT5_LOGIN names."""
        info = None
        with _mt5_lock, suppress(Exception):
            info = _raw_mt5_module().account_info()
        return self._notice(info)

    @property
    def account_change(self) -> Optional[AccountChange]:
        """The account that was seen last by a client and the one that the terminal shows now.

        None if it is the same, or the one that the settings name: mtdata works on no other then.
        """
        before, now = self.account, self._shown
        if before is None or now is None or now.is_same(before) or self._is_configured(now):
            return None
        return AccountChange(before, now)

    def accept(self, account: Optional[Account]) -> None:
        """Go on with an account whose name a client has just seen."""
        if account is not None:
            self.account = self._shown = account

    def moved_during_call(self) -> Optional[AccountChange]:
        """The change if the terminal has moved to another account since the present call began."""
        began = getattr(_call_account.get(), "account", None)
        now = self._look_at_account() if began is not None else None
        return None if now is None or now.is_same(began) else AccountChange(began, now)

    @staticmethod
    def _is_configured(account: Account) -> bool:
        return account.is_same(Account(mt5_config.get_login() or 0, str(mt5_config.get_server() or "").strip()))

    @staticmethod
    def _other_account(account: Account) -> str:
        return (
            f"The terminal is on {account.in_words()}, and not on the account that MT5_LOGIN and MT5_SERVER name, so mtdata "
            "leaves it alone. Log in to that account in MetaTrader, or change these settings and restart mtdata."
        )

    def require_own_account(self) -> None:
        """Raise if MT5_LOGIN and MT5_SERVER name another account than the terminal shows, and there is no password to log in."""
        if mt5_config.credential_state() == "no_password":
            account = self._look_at_account()
            if account is not None and not self._is_configured(account):
                raise MT5ConnectionError(self._other_account(account))

    def _reject_connection(self, public_error: str) -> bool:
        try:
            mt5.shutdown()
        except Exception:
            pass
        self.connected = False
        self._connection_identity = None
        self.last_error = public_error
        _forget_terminal()
        return False

    def _read_connection_identity(self) -> tuple[Optional[int], Optional[str]]:
        login: Optional[int] = None
        server: Optional[str] = None
        account_info = None
        with _mt5_lock, suppress(Exception):
            account_info = _raw_mt5_module().account_info()
        self._notice(account_info)
        if account_info is not None:
            try:
                login_value = getattr(account_info, "login", None)
                if login_value is not None:
                    login = int(login_value)
            except Exception:
                login = None
            try:
                server_value = getattr(account_info, "server", None)
                if server_value:
                    server = str(server_value)
            except Exception:
                server = None
        if server is None:
            try:
                terminal_info = mt5.terminal_info()
            except Exception:
                terminal_info = None
            if terminal_info is not None:
                try:
                    server_value = getattr(terminal_info, "server", None)
                    if server_value:
                        server = str(server_value)
                except Exception:
                    server = None
        return login, server

    def _refresh_connection_identity(self) -> None:
        current_identity = self._read_connection_identity()
        if self._connection_identity != current_identity:
            _forget_terminal()
            self._connection_identity = current_identity

    def _initialize_failed(self) -> bool:
        """Go on with what the terminal has stored if it answers and only its broker cannot be reached."""
        self.is_connected()
        if self.broker_lost_at is None or self._logged_out_since is not None:  # Without an account, it has nothing.
            self.last_error = _MT5_CONNECTION_FAILURE_MESSAGE
            return False
        self._next_attempt = time.monotonic() + _BROKER_RETRY_SECONDS
        return self._ensure_connection()

    def _ensure_connection(self) -> bool:
        failures = self._failures
        with self._lock:
            # An attempt can take half a minute. Callers that waited for one share its failure instead of repeating it.
            if self._failures == failures and not self._connect():
                self._failures += 1
            return self._failures == failures

    def _connect(self) -> bool:
        with self._lock:
            try:
                credential_state = mt5_config.credential_state()
            except Exception as exc:
                logger.error(
                    "Error reading MT5 connection configuration (exception_type=%s)",
                    type(exc).__name__,
                )
                self.last_error = _MT5_CONNECTION_FAILURE_MESSAGE
                return False
            if credential_state == "invalid":
                return self._reject_connection(str(mt5_config.problem))
            if credential_state == "partial":
                problem = (
                    "Incomplete MT5 credentials: set MT5_LOGIN and MT5_SERVER together, and MT5_PASSWORD as well if mtdata "
                    "shall log in itself. Or unset all three to use the login of the terminal."
                )
                logger.error(problem)
                return self._reject_connection(problem)
            online = self.is_connected()
            answers = online or self.broker_lost_at is not None
            if answers:
                self._refresh_connection_identity()
            if answers and credential_state == "complete" and (problem := self._wrong_account()):
                if self.last_error != problem:
                    logger.error(problem)
                self.last_error = problem
                return False
            if self._logged_out_since is None and (online or answers and time.monotonic() < self._next_attempt):
                self.last_error = None
                return True
            try:
                timeout_ms = mt5_config.get_timeout_milliseconds()
                # Without a path, MetaTrader's package looks for a terminal itself.
                where = (mt5_config.terminal_path,) if mt5_config.terminal_path else ()
                if credential_state == "complete":
                    login = mt5_config.get_login()
                    password = mt5_config.get_password()
                    server = mt5_config.get_server()
                    if not mt5.initialize(
                        *where,
                        login=login,
                        password=password,
                        server=server,
                        timeout=timeout_ms,
                    ):
                        logger.error(
                            "Failed to initialize MT5 with configured credentials "
                            "(error_code=%s)",
                            _mt5_error_code(mt5.last_error()),
                        )
                        return self._initialize_failed()
                    connected_login, connected_server = self._read_connection_identity()
                    if (
                        connected_login is None
                        or int(connected_login) != int(login)
                        or not self._same_server(server, connected_server)
                    ):
                        logger.error(
                            "Connected MT5 login/server does not match the configured account."
                        )
                        return self._reject_connection(
                            "The active MT5 login/server does not match the configured account."
                        )
                    else:
                        logger.debug("Connected to the configured MT5 account")
                else:
                    if not mt5.initialize(*where, timeout=timeout_ms):
                        logger.error(
                            "Failed to initialize MT5 (error_code=%s)",
                            _mt5_error_code(mt5.last_error()),
                        )
                        return self._initialize_failed()
                    else:
                        logger.debug("Connected to MT5 using terminal's current login")
                self.connected, self._logged_out_since = True, None
                if not self.is_connected():
                    self._next_attempt = time.monotonic() + _BROKER_RETRY_SECONDS
                self._refresh_connection_identity()
                self.last_error = None
                return True
            except Exception as exc:
                logger.error(
                    "Error connecting to MT5 (exception_type=%s)",
                    type(exc).__name__,
                )
                self.last_error = _MT5_CONNECTION_FAILURE_MESSAGE
                return False

    def _wrong_account(self) -> Optional[str]:
        """Why mtdata does nothing at the moment although it has a password.

        If somebody has logged in to another account by hand, a new login would take the terminal away from them. mtdata
        logs in only if the terminal is gone, or shows no account for a while.
        """
        if self._present is None:
            self._logged_out_since = self._logged_out_since or time.monotonic()
            is_new = time.monotonic() - self._logged_out_since < _LOGGED_OUT_SECONDS
            return "The terminal shows no account at the moment. Try again in some seconds." if is_new else None
        self._logged_out_since = None
        return None if self._is_configured(self._present) else self._other_account(self._present)

    def disconnect(self):
        with self._lock:
            if self.connected:
                mt5.shutdown()
                self.connected = False
                self._connection_identity = None
                self.last_error = None
                _forget_terminal()
                logger.debug("Disconnected from MetaTrader5")

    def is_connected(self) -> bool:
        """Tell whether the terminal answers and is connected to its broker."""
        with self._lock:
            info = mt5.terminal_info() if self.connected else None
            if info is None or info.connected:
                self.broker_lost_at = None
            elif self.broker_lost_at is None:
                self.broker_lost_at = time.time()
                logger.warning("The MT5 terminal has no connection to the broker.")
            return info is not None and bool(info.connected)


mt5_connection = MT5Connection()


def account_change() -> Optional[AccountChange]:
    """What has changed if somebody has logged in to another account since a client last saw which one it is."""
    return mt5_connection.account_change


def accept_account(account: Optional[Account]) -> None:
    """Work with this account from now on. Call it when an answer has shown the account to a client."""
    mt5_connection.accept(account)


def require_own_account() -> None:
    """Raise MT5ConnectionError if the settings name another account than the terminal shows."""
    mt5_connection.require_own_account()


def moved_during_call() -> Optional[AccountChange]:
    """The change if the terminal has moved to another account since the block of ``on_one_account`` began."""
    return mt5_connection.moved_during_call()


def broker_connection_warning() -> Optional[str]:
    """Say so if the terminal had no connection to its broker when a tool last checked it.

    Such a terminal goes on to answer, but with the prices, bars and positions that it has stored.
    """
    lost_at = mt5_connection.broker_lost_at
    if lost_at is None:
        return None
    return (
        "The MT5 terminal has no connection to the broker (first noticed at "
        f"{datetime.fromtimestamp(lost_at, timezone.utc):%Y-%m-%d %H:%M} UTC). "
        "Prices, bars and positions may be outdated, and orders cannot be sent."
    )


def terminal_is_running() -> bool:
    """Whether a MetaTrader 5 terminal runs on this computer. Its package cannot tell, because asking it starts one.

    Every terminal opens a pipe with a name of this kind for programs such as mtdata. To list the names takes 2 ms.
    """
    with suppress(OSError):
        return any(name.startswith("MT5.Terminal.") for name in os.listdir(r"\\.\pipe"))
    return False


class MT5Service:
    """Thin wrapper to group MT5 connection state for easier testing/injection."""

    def __init__(self, connection: Optional[MT5Connection] = None):
        self.connection = connection or MT5Connection()

    def ensure_connected(self) -> bool:
        return self.connection._ensure_connection()

    def disconnect(self) -> None:
        self.connection.disconnect()


mt5_service = MT5Service(mt5_connection)


def ensure_mt5_connection_or_raise(*, service: Optional[MT5Service] = None) -> None:
    """Ensure MT5 is connected or raise a typed adapter error."""
    svc = service or mt5_service
    try:
        connected = bool(svc.ensure_connected())
    except MT5ConnectionError:
        raise
    except Exception as exc:
        raise MT5ConnectionError(_MT5_CONNECTION_FAILURE_MESSAGE) from exc
    if not connected:
        connection = getattr(svc, "connection", None)
        detail = getattr(connection, "last_error", None)
        message = detail.strip() if isinstance(detail, str) and detail.strip() else None
        raise MT5ConnectionError(message or _MT5_CONNECTION_FAILURE_MESSAGE)


def resolve_broker_symbol_name(symbol: str, *, gateway: Any = None) -> str:
    """Find the broker's spelling of a symbol, such as EURUSD for eur/usd."""
    query = str(symbol or "").strip()
    if not query:
        return query
    symbol_source = gateway if gateway is not None else mt5
    # An exact name doesn't need the list of all symbols, which takes about 0.1 s to read.
    with suppress(Exception):
        if symbol_source.symbol_info(query).name == query:
            return query
    try:
        names = [
            str(getattr(info, "name", "") or "").strip()
            for info in (symbol_source.symbols_get() or [])
        ]
    except Exception:
        return query
    return match_symbol_name(query, names) or query


def match_symbol_name(query: str, names: Iterable[str]) -> Optional[str]:
    """The one name that a text means, without regard to case, or else to separators. None if several fit."""
    names = {name for name in names if name}
    for spelled in (str.casefold, _alnum_upper):
        wanted = spelled(query)
        found = [name for name in names if wanted and spelled(name) == wanted]
        if len(found) == 1:
            return found[0]
    return None


def resolve_public_symbol(
    symbol: str,
    *,
    gateway: Any = None,
) -> Tuple[str, Optional[str]]:
    """Map public aliases such as EUR/USD to the canonical broker name.

    Returns ``(canonical, symbol_input_or_none)``. ``symbol_input`` is the
    trimmed caller input when it differed from the canonical broker name.
    """
    requested = str(symbol or "").strip()
    if not requested:
        return requested, None
    try:
        canonical = str(
            resolve_broker_symbol_name(requested, gateway=gateway) or ""
        ).strip()
    except Exception:
        canonical = ""
    if not canonical:
        canonical = requested
    if canonical == requested:
        return canonical, None
    return canonical, requested


def _symbol_suggestion_suffix(symbol: str, *, gateway: Any = None) -> str:
    suggestions = symbol_suggestions_from_gateway(gateway or mt5, symbol)
    names = [str(item.get("symbol") or "").strip() for item in suggestions]
    names = [name for name in names if name]
    if not names:
        return ""
    return " Closest broker symbols: " + ", ".join(names) + "."


def _symbol_info_from_source(symbol_source: Any, symbol: str) -> Any:
    symbol_info = getattr(symbol_source, "symbol_info", None)
    if callable(symbol_info):
        return symbol_info(symbol)
    symbols_get = getattr(symbol_source, "symbols_get", None)
    if not callable(symbols_get):
        return None
    target = str(symbol).casefold()
    return next(
        (
            item
            for item in (symbols_get() or [])
            if str(getattr(item, "name", "") or "").casefold() == target
        ),
        None,
    )


def _ensure_symbol_ready(symbol: str, *, gateway: Any = None, require_tick: bool = True) -> Optional[str]:
    """Ensure a symbol is selected and, when needed, its tick data is initialized.

    Returns an error string if selection or data readiness fails, else None.
    """
    try:
        symbol_source = gateway if gateway is not None else mt5
        data_ready_timeout, data_poll_interval = _data_ready_timing()
        info_before = _symbol_info_from_source(symbol_source, symbol)
        was_visible = (
            bool(getattr(info_before, "visible", False))
            if info_before is not None
            and getattr(info_before, "visible", None) is not None
            else None
        )
        select_symbol = getattr(symbol_source, "symbol_select", None)
        if not callable(select_symbol):
            if info_before is None:
                return (
                    f"Symbol '{symbol}' was not found in MT5. "
                    f"Use symbols_list(search_term='{symbol}') to find broker-specific names and suffixes."
                    f"{_symbol_suggestion_suffix(symbol, gateway=symbol_source)}"
                )
            # Lightweight injected analysis gateways may be read-only and omit
            # symbol selection. Catalog membership is their readiness contract.
            return None
        elif not select_symbol(symbol, True):
            if info_before is None:
                return (
                    f"Symbol '{symbol}' was not found in MT5. "
                    f"Use symbols_list(search_term='{symbol}') to find broker-specific names and suffixes."
                    f"{_symbol_suggestion_suffix(symbol, gateway=symbol_source)}"
                )
            last_error = getattr(symbol_source, "last_error", lambda: None)()
            return (
                f"Symbol '{symbol}' exists but could not be selected in MT5. "
                f"MT5 error: {last_error}"
            )
        if not require_tick:
            return None
        # If we just made it visible, wait briefly for fresh tick data
        if was_visible is False and callable(select_symbol):
            deadline = time.time() + data_ready_timeout
            while time.time() < deadline:
                tick = (
                    _raw_symbol_info_tick(symbol)
                    if gateway is None
                    else symbol_source.symbol_info_tick(symbol)
                )
                if tick and (getattr(tick, 'time', 0) or getattr(tick, 'bid', 0) or getattr(tick, 'ask', 0)):
                    break
                time.sleep(data_poll_interval)
        # Final check
        tick = symbol_source.symbol_info_tick(symbol)
        if tick is None:
            last_error = getattr(symbol_source, "last_error", lambda: None)()
            return (
                f"Symbol '{symbol}' was selected but no tick data is available. "
                f"The market may be closed or the broker may not be streaming this symbol. "
                f"MT5 error: {last_error}"
            )
        return None
    except Exception as e:
        return f"Error ensuring symbol readiness: {e}"


@contextmanager
def _symbol_ready_guard(
    symbol: str,
    info_before: Optional[Any] = None,
    *,
    gateway: Any = None,
    require_tick: bool = True,
) -> Iterator[Tuple[Optional[str], Optional[Any]]]:
    """Make a symbol readable for a while, and hide it again if it was hidden.

    Other mtdata processes have to wait only as long as a hidden symbol is switched on.
    """
    symbol_source = gateway if gateway is not None else mt5
    with ExitStack() as afterwards, ExitStack() as lock:
        try:
            lock.enter_context(_symbol_visibility_snapshot_guard())
        except TimeoutError as exc:
            yield str(exc), info_before
            return
        # Without the lock, a symbol that another process has just switched on would look visible.
        info = _symbol_info_from_source(symbol_source, symbol) or info_before
        hidden = getattr(info, "visible", None) is False
        err = _ensure_symbol_ready(symbol, gateway=gateway, require_tick=require_tick)
        if hidden:
            afterwards.callback(time.sleep, _PAUSE_FOR_OTHERS)
        else:
            lock.close()
        try:
            yield err, info
        finally:
            if hidden:
                with suppress(Exception):
                    symbol_source.symbol_select(symbol, False)


# A missing current tick does not determine whether history is available.
symbol_history_guard = partial(_symbol_ready_guard, require_tick=False)


def inspect_mt5_time_alignment(
    symbol: str = "EURUSD",
    probe_timeframe: str = "M1",
    *,
    max_future_seconds: int = 90,
    max_tick_age_seconds: int = 180,
    stale_bar_tolerance: int = 3,
) -> Dict[str, Any]:
    """Inspect freshness and plausibility of normalized MT5 ticks and bars.

    The check is intentionally best-effort:
    - detect the terminal timestamp mode from the latest raw tick
    - compare the normalized tick epoch to the current UTC instant
    - fetch the latest bars for ``probe_timeframe`` and verify the bar open
      is not in the future relative to UTC and is not implausibly stale
    """
    from .time import format_epoch_utc, timeframe_bar_open_epoch

    out: Dict[str, Any] = {
        "symbol": str(symbol),
        "probe_timeframe": str(probe_timeframe),
        "status": "unavailable",
        "timestamp_contract": "mt5_utc_native",
    }

    try:
        ensure_mt5_connection_or_raise()
    except Exception as exc:
        out["reason"] = "connection_failed"
        out["error"] = str(exc)
        return out

    try:
        from ..shared.constants import TIMEFRAME_MAP, TIMEFRAME_SECONDS
    except Exception as exc:
        out["reason"] = "timeframe_constants_unavailable"
        out["error"] = str(exc)
        return out

    tf_name = str(probe_timeframe or "M1").upper()
    mt5_tf = TIMEFRAME_MAP.get(tf_name)
    tf_secs = TIMEFRAME_SECONDS.get(tf_name)
    if mt5_tf is None or not tf_secs:
        out["reason"] = "unsupported_timeframe"
        out["error"] = f"Unsupported probe timeframe: {tf_name}"
        return out

    try:
        err = _ensure_symbol_ready(symbol)
        if err:
            out["reason"] = "symbol_not_ready"
            out["error"] = str(err)
            return out
    except Exception as exc:
        out["reason"] = "symbol_ready_check_failed"
        out["error"] = str(exc)
        return out

    raw_tick_epoch: Optional[float] = None
    timestamp_mode = _MT5_TIMESTAMP_MODE_NATIVE
    try:
        timestamp_mode = _terminal_mode(_raw_mt5_module(), symbol)
        raw_tick_epoch = tick_epoch(_raw_symbol_info_tick(symbol))
    except MT5TimestampConfigurationError as exc:
        out["status"] = "misaligned"
        out["reason"] = "broker_timezone_configuration_error"
        out["error"] = str(exc)
        out["warning"] = str(exc)
        return out
    except Exception:
        raw_tick_epoch = None

    now_utc_epoch = broker_now_epoch()
    out["now_utc_epoch"] = now_utc_epoch
    out["now_utc_time"] = format_epoch_utc(now_utc_epoch)
    out.update(describe_mt5_time_normalization())
    if timestamp_mode == _MT5_TIMESTAMP_MODE_SERVER:
        out["timestamp_contract"] = "mt5_server_clock_normalized"

    tick_age_seconds: Optional[float] = None
    if raw_tick_epoch and raw_tick_epoch > 0:
        normalized_tick_epoch = _mt5_epoch_to_utc(
            raw_tick_epoch,
            mode=timestamp_mode,
        )
        tick_age_seconds = float(now_utc_epoch - normalized_tick_epoch)
        out["raw_tick_epoch"] = raw_tick_epoch
        out["raw_tick_time"] = format_epoch_utc(raw_tick_epoch)
        out["normalized_tick_epoch"] = normalized_tick_epoch
        out["normalized_tick_time"] = format_epoch_utc(normalized_tick_epoch)
        out["tick_age_seconds"] = tick_age_seconds

    current_bar_open_epoch: Optional[float] = None
    last_closed_bar_open_epoch: Optional[float] = None
    try:
        rates = _mt5_copy_rates_from_pos(symbol, mt5_tf, 0, 3)
        if rates is None or len(rates) < 2:
            out["reason"] = "insufficient_bar_samples"
            out["error"] = f"Not enough {tf_name} bars returned for MT5 UTC freshness check"
            return out
        import pandas as pd

        # The adapter normalizes MT5 rate epochs to UTC.
        df = pd.DataFrame(rates)
        if "time" not in df.columns or len(df) < 2:
            out["reason"] = "missing_bar_times"
            out["error"] = f"{tf_name} rates did not include usable time values"
            return out
        bar_times = sorted(float(t) for t in df["time"].tolist())
        current_bar_open_epoch = float(bar_times[-1])
        last_closed_bar_open_epoch = float(bar_times[-2])
    except Exception as exc:
        out["reason"] = "bar_fetch_failed"
        out["error"] = str(exc)
        return out

    expected_current_bar_open_epoch = timeframe_bar_open_epoch(now_utc_epoch, tf_name)
    expected_last_closed_bar_open_epoch = timeframe_bar_open_epoch(expected_current_bar_open_epoch - 1.0, tf_name)
    current_bar_delta_seconds = float(current_bar_open_epoch - expected_current_bar_open_epoch)
    last_closed_bar_delta_seconds = float(last_closed_bar_open_epoch - expected_last_closed_bar_open_epoch)

    out.update(
        {
            "current_bar_open_utc_epoch": current_bar_open_epoch,
            "current_bar_open_utc_time": format_epoch_utc(current_bar_open_epoch),
            "expected_current_bar_open_utc_epoch": expected_current_bar_open_epoch,
            "expected_current_bar_open_utc_time": format_epoch_utc(expected_current_bar_open_epoch),
            "current_bar_delta_seconds": current_bar_delta_seconds,
            "last_closed_bar_open_utc_epoch": last_closed_bar_open_epoch,
            "last_closed_bar_open_utc_time": format_epoch_utc(last_closed_bar_open_epoch),
            "expected_last_closed_bar_open_utc_epoch": expected_last_closed_bar_open_epoch,
            "expected_last_closed_bar_open_utc_time": format_epoch_utc(expected_last_closed_bar_open_epoch),
            "last_closed_bar_delta_seconds": last_closed_bar_delta_seconds,
            "bar_boundary_server_utc_offset_seconds": _configured_server_offset_seconds(now_utc_epoch),
        }
    )

    stale_threshold_seconds = max(int(stale_bar_tolerance) * int(tf_secs), int(max_future_seconds))
    tick_stale = tick_age_seconds is not None and tick_age_seconds > float(max_tick_age_seconds)
    tick_future = tick_age_seconds is not None and tick_age_seconds < -float(max_future_seconds)
    future_bar = current_bar_delta_seconds > float(max_future_seconds)
    stale_bar = current_bar_delta_seconds < -float(stale_threshold_seconds)

    if future_bar or tick_future:
        parts = []
        if tick_future and tick_age_seconds is not None:
            parts.append(f"latest tick is {int(round(-tick_age_seconds))}s in the future")
        if future_bar:
            parts.append(
                f"latest {tf_name} bar opens {int(round(current_bar_delta_seconds))}s in the future"
            )
        out["status"] = "misaligned"
        out["reason"] = "timestamp_in_future"
        out["warning"] = "MT5 UTC timestamp sanity check failed: " + "; ".join(parts)
        return out

    if tick_stale or stale_bar:
        parts = []
        if tick_stale and tick_age_seconds is not None:
            parts.append(f"latest tick is {int(round(tick_age_seconds))}s old")
        if stale_bar:
            parts.append(
                f"latest {tf_name} bar lags expected current bar by {int(round(-current_bar_delta_seconds))}s"
            )
        out["status"] = "stale"
        out["reason"] = "market_data_stale"
        out["warning"] = "MT5 UTC freshness check found stale data: " + "; ".join(parts)
        return out

    out["status"] = "ok"
    out["reason"] = None
    return out


@lru_cache(maxsize=256)
def _cached_mt5_time_alignment(
    symbol: str,
    probe_timeframe: str,
    ttl_bucket: int,
    max_future_seconds: int,
    max_tick_age_seconds: int,
    stale_bar_tolerance: int,
) -> Dict[str, Any]:
    return inspect_mt5_time_alignment(
        symbol=symbol,
        probe_timeframe=probe_timeframe,
        max_future_seconds=max_future_seconds,
        max_tick_age_seconds=max_tick_age_seconds,
        stale_bar_tolerance=stale_bar_tolerance,
    )


def clear_mt5_time_alignment_cache() -> None:
    """Clear cached broker/server time-alignment diagnostics."""
    _cached_mt5_time_alignment.cache_clear()


def get_cached_mt5_time_alignment(
    symbol: str = "EURUSD",
    probe_timeframe: str = "M1",
    *,
    ttl_seconds: int = 60,
    max_future_seconds: int = 90,
    max_tick_age_seconds: int = 180,
    stale_bar_tolerance: int = 3,
) -> Dict[str, Any]:
    """Return broker/server time-alignment diagnostics with an optional TTL cache."""
    try:
        ttl = int(ttl_seconds)
    except Exception:
        ttl = 60
    if ttl <= 0:
        return inspect_mt5_time_alignment(
            symbol=symbol,
            probe_timeframe=probe_timeframe,
            max_future_seconds=max_future_seconds,
            max_tick_age_seconds=max_tick_age_seconds,
            stale_bar_tolerance=stale_bar_tolerance,
        )
    bucket = int(time.time() / ttl)
    cached = _cached_mt5_time_alignment(
        str(symbol),
        str(probe_timeframe),
        bucket,
        int(max_future_seconds),
        int(max_tick_age_seconds),
        int(stale_bar_tolerance),
    )
    return dict(cached)
