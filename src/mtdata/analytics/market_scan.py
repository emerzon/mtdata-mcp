"""Reads, filters and ranks symbols for market_scan and symbols_top_markets. The two tools differ only in their answers."""

from __future__ import annotations

import logging
import operator
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from ..shared.market_units import forex_points_per_pip
from ..shared.symbol_catalog import (
    _clean_broker_text,
    _extract_group_path,
    _symbol_category,
    market_watch_visibility,
)
from ..utils.coercion import finite_real, observed_bar_count
from ..utils.freshness import QUOTE_STALE_SECONDS, format_age_seconds, round_age_seconds
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import (
    MT5ConnectionError,
    MT5TimestampConfigurationError,
    _symbol_ready_guard,
    broker_now_epoch,
    mt5,
    symbol_candle_price_basis,
    symbol_path,
    symbol_price_currency,
    symbol_price_digits_optional,
    symbol_price_point,
)
from ..utils.mt5_enums import allowed_direction
from ..utils.quote import (
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    positive_quote_value,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ..utils.time import bar_close_epoch, broker_date, format_observation_utc

logger = logging.getLogger(__name__)

# What is usual for a symbol: its mean absolute change in the 100 bars before, if there are at least 30. Among 14 markets,
# 70% and 72% (in two halves of the data) of the unusual H1 moves of forex pairs are in the first three places if ranked
# in units of it, but 26% if ranked by percent. Windows of 50 and 200 bars do about as well.
USUAL_BARS = 100
_FEWEST_USUAL_BARS = 30
# Wilder's average never forgets, but after 25 times its length nothing is left of the first bar.
_RSI_WARMUP = 25
# MetaTrader downloads missing bars after the first request for them, mostly within 0.2 s.
_PAUSES_FOR_LATE_BARS = (0.2, 0.8)
# While a hidden symbol is switched on, other programs cannot read, and look 20 times a second whether they can again.
# Without a pause between two hidden symbols, they wait until the whole scan is over.
_PAUSE_FOR_OTHERS = 0.02


@dataclass(frozen=True)
class ScanPlan:
    """What to read of each symbol. Without a timeframe no bars, and without a length no indicator."""

    timeframe: Optional[str] = None
    quote: bool = True
    gap: bool = False
    rsi_length: int = 0
    sma_period: int = 0
    account_currency: Optional[str] = None

    @property
    def bars(self) -> int:
        return max(USUAL_BARS + 2, self.sma_period, _RSI_WARMUP * self.rsi_length + 1)


@dataclass
class Reading:
    """What is known of a symbol. ``missing`` gives the reason for each part that is not: quote, bars or gap."""

    row: Dict[str, Any]
    missing: Dict[str, str] = field(default_factory=dict)
    late: bool = False  # MetaTrader may still be loading bars.


class ScanRun(NamedTuple):
    readings: List[Reading]
    unreached: List[str]
    started_at: float
    finished_at: float
    seconds: float


def return_pct(price: Optional[float], previous: Optional[float]) -> Optional[float]:
    """Change in percent, exact in decimals, so that a limit such as 0.15 is met by a change of 0.15."""
    price, previous = positive_quote_value(price), positive_quote_value(previous)
    if price is None or previous is None:
        return None
    base = Decimal(str(previous))
    return finite_real((Decimal(str(price)) - base) * 100 / base)


def quote_age_fields(quoted_at: float, *, symbol: str, symbol_info: Any) -> Dict[str, Any]:
    """Say how old a quote is, and whether its market is open."""
    now = broker_now_epoch()
    fields = build_tick_freshness_context(symbol, tick_epoch=quoted_at, now_epoch=now, symbol_info=symbol_info)
    age = now - quoted_at
    fields["data_age"] = format_age_seconds(age) if age >= 0 else f"{format_age_seconds(-age)} ahead of wall clock"
    if fields.get("timestamp_in_future"):
        fields["warning"] = fields["timestamp_warning"]
    elif fields.get("data_stale"):
        fields["warning"] = f"Live quote timestamp is older than {QUOTE_STALE_SECONDS} seconds."
    return fields


_NAMES_OF_QUOTE_FIELDS = {
    "data_age_seconds": "quote_age_seconds",
    "data_age_anchor": "quote_age_anchor",
    "data_age_metric": "quote_age_metric",
    "stale_after_seconds": "quote_stale_after_seconds",
    "data_stale": "quote_stale",
    "freshness_reason": "quote_freshness_reason",
    "timestamp_ahead_of_wall_clock": "quote_timestamp_ahead_of_wall_clock",
    "timestamp_in_future": "quote_timestamp_in_future",
    "timestamp_skew_seconds": "quote_timestamp_skew_seconds",
    "timestamp_skew_tolerance_seconds": "quote_timestamp_skew_tolerance_seconds",
    "timestamp_warning": "quote_timestamp_warning",
    "warning": "quote_warning",
    "freshness": "quote_freshness",
    "usable_for_live_trading": "quote_usable_for_live_trading",
    "usable_for_live_trading_basis": "quote_usable_for_live_trading_basis",
}


def _describe(symbol: Any) -> Dict[str, Any]:
    row = {
        "symbol": _clean_broker_text(symbol.name),
        "group": _clean_broker_text(_extract_group_path(symbol)),
        "asset_class": _symbol_category(symbol),
        "description": _clean_broker_text(getattr(symbol, "description", None)),
        "_price_digits": symbol_price_digits_optional(symbol),
    }
    direction = allowed_direction(mt5, getattr(symbol, "trade_mode", None))
    return row if direction == "both" else {**row, "allowed_direction": direction}


def _add_quote(reading: Reading, symbol: Any, plan: ScanPlan, gateway: Any) -> None:
    tick, source = resolve_quote_tick(gateway, symbol.name, now_epoch=broker_now_epoch(), refresh_policy="if_needed")
    if tick is None:
        raise RuntimeError("MetaTrader did not return a quote.")  # For a symbol without quotes, it returns an empty one.
    row, digits = reading.row, reading.row["_price_digits"]
    bid, ask, last = (positive_quote_value(tick_value(tick, side)) for side in ("bid", "ask", "last"))
    quoted_at, point = tick_epoch(tick), symbol_price_point(symbol) or 0.0
    age = {} if quoted_at is None else quote_age_fields(quoted_at, symbol=symbol.name, symbol_info=symbol)
    age.update(source)
    enforce_quote_execution_readiness(age, bid=bid, ask=ask, quote_source_conflict=source.get("quote_source_conflict"))
    spread = compute_spread_metrics(
        bid, ask,
        point=point,
        points_per_pip=forex_points_per_pip(symbol.name, path=symbol_path(symbol), point=point, digits=digits or 0),
        tick_size=getattr(symbol, "trade_tick_size", None),
        tick_value_money=getattr(symbol, "trade_tick_value", None),
        account_currency=plan.account_currency,
    )
    row.update({"bid": bid, "ask": ask, "last": last, "quote_as_of": quoted_at and format_observation_utc(quoted_at)})
    row.update({_NAMES_OF_QUOTE_FIELDS.get(name, name): value for name, value in age.items()})
    row.update(spread)
    if spread["spread_cost_per_lot"] is not None:
        row["spread_cost_currency"] = plan.account_currency


def _load_bars(name: str, timeframe: str, count: int, **options: Any) -> Tuple[Any, Optional[str]]:
    """Ask once for the newest bars, and tell whether "few", "many" or "all" are missing.

    No change or average may bridge a bar without valid prices, so only the bars after the last one of these count.
    """
    from ..services.data_service import (  # Loading them takes a while.
        NoHistory,
        fetch_history_frame,
    )

    try:
        frame = fetch_history_frame(name, timeframe, count, retry=False, **options)
    except NoHistory:
        return (), "all"
    if frame.empty:
        return (), "all"
    usable = frame[frame["time"] > max(frame.attrs.get("invalid_candle_epochs") or (0.0,))]
    return usable, frame.attrs["newest_bars_missing"]


def _usual_change_pct(closes: np.ndarray) -> Optional[float]:
    """Mean absolute change of the last bars in percent, or None if there are too few to know."""
    changes = np.abs(np.diff(closes) / closes[:-1])[-USUAL_BARS:]
    return float(changes.mean()) * 100 if len(changes) >= _FEWEST_USUAL_BARS else None


def _rsi(closes: Any, length: int) -> Optional[float]:
    if len(closes) <= length:
        return None
    if (closes if length > 1 else closes.tail(2)).nunique() == 1:
        return 50.0  # The library would call a market without any move oversold.
    import pandas_ta_classic

    return float(pandas_ta_classic.rsi(closes, length=length).iloc[-1])


def _add_bars(reading: Reading, symbol: Any, plan: ScanPlan, _gateway: Any) -> None:
    bars, newer_missing = _load_bars(symbol.name, plan.timeframe, plan.bars)
    if len(bars) < 2:
        reading.missing["bars"] = f"MetaTrader has fewer than two complete {plan.timeframe} bars with valid prices."
    if not len(bars):
        reading.late = True
        return
    row, closes, latest = reading.row, bars["close"], {name: bars[name].iloc[-1] for name in bars}
    close, previous = float(latest["close"]), float(closes.iloc[-2]) if len(bars) > 1 else None
    usual, change = _usual_change_pct(closes.to_numpy()[:-1]), return_pct(close, previous)
    # A history that is too short may still be loading, like one that lacks its newest bars.
    needed = max(_FEWEST_USUAL_BARS + 2, plan.rsi_length + 1, plan.sma_period)
    reading.late |= newer_missing is not None or len(bars) < needed
    row.update({
        "timeframe": plan.timeframe,
        "time": format_observation_utc(latest["time"]),
        "bar_age_seconds": round_age_seconds(max(0.0, broker_now_epoch() - bar_close_epoch(latest["time"], plan.timeframe))),
        "bar_stale": newer_missing == "many",
        "previous_close": previous,
        "open": float(latest["open"]),
        "close": close,
        "bar_close": close,
        "price_currency": symbol_price_currency(symbol),
        "price_point": symbol_price_point(symbol),
        "price_change_pct": change,
        "usual_change_pct": usual,
        "move_vs_usual": abs(change) / usual if usual and change is not None else None,
        "tick_volume": observed_bar_count(latest.get("tick_volume")),
        "real_volume": observed_bar_count(latest.get("real_volume")),
    })
    if plan.rsi_length:
        row["rsi"] = _rsi(closes, plan.rsi_length)
    if plan.sma_period:
        average = float(closes.tail(plan.sma_period).mean()) if len(bars) >= plan.sma_period else None
        row.update(sma_value=average, sma_distance_pct=return_pct(close, average))
    # Bars consist of bid prices, or of trades. A midpoint would add half the spread to the change of every symbol.
    of_trades = symbol_candle_price_basis(symbol) == "last_trade" and row.get("last") is not None
    side = "last" if of_trades else "bid"
    if (change := return_pct(row.get(side), close)) is not None:
        row.update(live_price_change_pct=change, live_price_change_basis=f"latest_completed_close_to_live_{side}")


def _add_gap(reading: Reading, symbol: Any, _plan: ScanPlan, _gateway: Any) -> None:
    """Compare the open of the newest day with the close before it. The open is final with the first quote of the day."""
    days, newer_missing = _load_bars(symbol.name, "D1", USUAL_BARS + 2, include_incomplete=True)
    reading.late |= newer_missing is not None or len(days) < _FEWEST_USUAL_BARS + 2
    if len(days) < 2:
        reading.missing["gap"] = "MetaTrader has fewer than two daily bars with valid prices."
        return
    closes, today = days["close"].to_numpy(), days.iloc[-1]
    gap, usual = return_pct(today["open"], closes[-2]), _usual_change_pct(closes[:-1])
    reading.row.update({
        "gap_pct": gap,
        "gap_vs_usual": gap / usual if usual else None,
        "gap_date": broker_date(today["time"]).isoformat(),
        "bar_stale": reading.row.get("bar_stale", False) or newer_missing == "many",
    })


def _without_name(reason: str, name: str) -> str:
    """Make the reasons of different symbols equal, so that they can be counted."""
    return re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "the symbol", reason)


def read_symbol(symbol: Any, plan: ScanPlan, gateway: Any) -> Reading:
    """Read a visible symbol. What fails is noted, but stops nothing else."""
    reading = Reading(_describe(symbol))
    parts = (("quote", plan.quote, _add_quote), ("bars", plan.timeframe, _add_bars), ("gap", plan.gap, _add_gap))
    for part, _wanted, add in filter(operator.itemgetter(1), parts):
        try:
            add(reading, symbol, plan, gateway)
        except (MT5ConnectionError, MT5TimestampConfigurationError):
            raise  # Every symbol would fail with it.
        except Exception as exc:
            reading.late |= part != "quote"
            if isinstance(exc, (RuntimeError, ValueError)):
                reading.missing[part] = _without_name(str(exc), symbol.name)
            else:
                logger.exception("Reading the %s of %s failed", part, symbol.name)
                reading.missing[part] = f"Reading the {part} failed ({type(exc).__name__})."
    return reading


def _read_even_if_hidden(symbol: Any, plan: ScanPlan, gateway: Any) -> Reading:
    """Switch a hidden symbol on for a moment, if its visibility is known and can be restored."""
    visible = market_watch_visibility(symbol)
    if visible:
        return read_symbol(symbol, plan, gateway)
    if visible is None:
        return _unread(symbol, "Market Watch visibility is unknown.")
    try:
        with _symbol_ready_guard(symbol.name, info_before=symbol) as (error, _info):
            return _unread(symbol, _without_name(error, symbol.name)) if error else read_symbol(symbol, plan, gateway)
    except (MT5ConnectionError, MT5TimestampConfigurationError):
        raise
    except Exception as exc:
        logger.exception("Failed to scan hidden symbol %s", symbol.name)
        return _unread(symbol, f"Hidden symbol scan failed ({type(exc).__name__}).")
    finally:
        time.sleep(_PAUSE_FOR_OTHERS)


def _unread(symbol: Any, reason: str) -> Reading:
    return Reading(_describe(symbol), dict.fromkeys(("quote", "bars", "gap"), reason))


def scan_symbols(symbols: Sequence[Any], plan: ScanPlan, gateway: Any, *, budget_seconds: float) -> ScanRun:
    """Read symbols one after another, until the time is up. A budget of 0 sets no limit.

    Nobody waits for the bars of one symbol while others can be read. If bars are missing, MetaTrader is asked again
    for all of them at the end.
    """
    started, started_at = time.monotonic(), broker_now_epoch()

    def _time_is_up() -> bool:
        return budget_seconds > 0 and time.monotonic() - started >= budget_seconds

    readings: Dict[str, Reading] = {}
    for symbol in symbols:
        if readings and _time_is_up():
            break
        readings[symbol.name] = _read_even_if_hidden(symbol, plan, gateway)
    for pause in _PAUSES_FOR_LATE_BARS:
        late = [symbol for symbol in symbols if symbol.name in readings and readings[symbol.name].late]
        if not late or _time_is_up():
            break
        time.sleep(pause)
        for symbol in late:
            if _time_is_up():
                break
            readings[symbol.name] = _read_even_if_hidden(symbol, plan, gateway)
    return ScanRun(
        list(readings.values()), [symbol.name for symbol in symbols if symbol.name not in readings],
        started_at, broker_now_epoch(), time.monotonic() - started,
    )


class Ranking(NamedTuple):
    """The field by which a ranking sorts, and how."""

    field: str
    absolute: bool = False
    ascending: bool = False


RANKINGS = {
    "abs_price_change_pct": Ranking("price_change_pct", absolute=True),
    "price_change_pct": Ranking("price_change_pct"),
    "move_vs_usual": Ranking("move_vs_usual"),
    "abs_live_price_change_pct": Ranking("live_price_change_pct", absolute=True),
    "live_price_change_pct": Ranking("live_price_change_pct"),
    "gap_pct": Ranking("gap_pct"),
    "tick_volume": Ranking("tick_volume"),
    "rsi": Ranking("rsi"),
    "spread_pct": Ranking("spread_pct", ascending=True),
}
# Limits by the name of their parameter: the field, how it is compared, and how that is written.
LIMITS: Dict[str, Tuple[str, Callable[[Any, Any], bool], str]] = {
    "min_price_change_pct": ("price_change_pct", operator.ge, ">="),
    "max_price_change_pct": ("price_change_pct", operator.le, "<="),
    "min_gap_vs_usual": ("gap_vs_usual", operator.ge, ">="),
    "max_gap_vs_usual": ("gap_vs_usual", operator.le, "<="),
    "max_spread_pct": ("spread_pct", operator.le, "<="),
    "min_tick_volume": ("tick_volume", operator.ge, ">="),
    "rsi_below": ("rsi", operator.lt, "<"),
    "rsi_above": ("rsi", operator.gt, ">"),
    "above_sma": ("sma_distance_pct", operator.gt, ">"),
    "below_sma": ("sma_distance_pct", operator.lt, "<"),
}
# The parts of a reading that a field comes from. All others come from the bars.
_PARTS_OF_FIELDS = {
    "spread_pct": ("quote",), "live_price_change_pct": ("quote", "bars"), "gap_pct": ("gap",), "gap_vs_usual": ("gap",),
}
_WHY_MISSING = {
    "rsi": "There are too few complete bars for this RSI.",
    "sma_distance_pct": "There are too few complete bars for this average.",
    "gap_vs_usual": "There are too few daily bars to know how far the symbol usually moves in a day.",
    "tick_volume": "The last complete bar has no valid tick count.",
}


def quote_problem(row: Mapping[str, Any]) -> Optional[str]:
    """Say why the quote of a row is no basis for a ranking, or return None.

    A calm market sends no quotes for a while, and its last one still holds. So they may be older here than for orders,
    up to QUOTE_STALE_SECONDS.
    """
    if row.get("bid") is None and row.get("ask") is None:
        return "no_quote"
    conflict = row.get("quote_source_conflict")
    if isinstance(conflict, dict) and conflict.get("material") is not False:
        return "quote_source_conflict"
    reason = row.get("quote_freshness_reason") or "quote_without_time"
    if reason not in {"live_quote", "recent_quote", "quote_age_exceeds_live_threshold", "clock_skew_within_tolerance"}:
        return reason
    return None if row["spread_valid"] else f"quote_{row['spread_quality']}"


def _why_missing(reading: Reading, name: str) -> Optional[str]:
    """Say why a field has no value. None means that the broker sends no such quote, which is no failure."""
    parts = _PARTS_OF_FIELDS.get(name, ("bars",))
    reason = next((reading.missing[part] for part in parts if part in reading.missing), None)
    if reason is None and "quote" not in parts:
        reason = _WHY_MISSING.get(name, "The prices of the last bars are not valid.")
    return reason


@dataclass
class Board:
    """The symbols of a ranking in their order, and why others are not among them."""

    rank_by: str
    order: str
    rows: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)  # Symbols that could not be judged, and why.
    without_quote: List[Tuple[str, str]] = field(default_factory=list)  # Symbols without a usable quote, and why.
    beyond_limits: Counter = field(default_factory=Counter)  # How many symbols each limit has stopped.
    stopped: int = 0

    @property
    def judged(self) -> int:
        return len(self.rows) + len(self.without_quote) + self.stopped

    def rank(self, row: Mapping[str, Any]) -> Tuple[bool, float]:
        """Lower is better. Rows without a value come last."""
        ranking = RANKINGS[self.rank_by]
        value = row.get(ranking.field)
        if value is None:
            return True, 0
        value = abs(value) if ranking.absolute else value
        return False, value if self.order == "asc" else -value

    def hides_better_rows(self, end: int) -> bool:
        """Whether a row after the first ``end`` ones has a better value, and is there only because its data are old."""
        shown, hidden = ([self.rank(row) for row in rows] for rows in (self.rows[:end], self.rows[end:]))
        return bool(shown and hidden) and min(hidden) < max(shown)


def rank_symbols(
    readings: Iterable[Reading],
    rank_by: str,
    *,
    order: Optional[str] = None,
    limits: Optional[Mapping[str, float]] = None,
    usable_quotes_only: Optional[bool] = None,
) -> Board:
    """Sort the symbols that meet all limits. Those with old bars come last, or in rankings by quotes with old quotes.

    Rankings by quotes leave out symbols without a usable one, unless ``usable_quotes_only`` is False.
    """
    ranking, limits = RANKINGS[rank_by], limits or {}
    parts = _PARTS_OF_FIELDS.get(ranking.field, ("bars",))
    usable_only = "quote" in parts if usable_quotes_only is None else usable_quotes_only
    board = Board(rank_by, order or ("asc" if ranking.ascending else "desc"))
    # A symbol with too few bars to know what is usual is no failure. It comes last.
    needed = ["price_change_pct" if rank_by == "move_vs_usual" else ranking.field, *(LIMITS[name][0] for name in limits)]
    ranked = []
    for reading in readings:
        row, symbol, problem = reading.row, reading.row["symbol"], quote_problem(reading.row)
        lacking = [name for name in needed if row.get(name) is None]
        failure = next(filter(None, (_why_missing(reading, name) for name in lacking)), None)
        if failure is None and usable_only:
            failure = reading.missing.get("quote")
        if failure is not None:
            board.failures.append((symbol, failure))
        elif lacking or usable_only and problem is not None:
            board.without_quote.append((symbol, problem or "no_quote"))
        elif broken := [name for name, limit in limits.items() if not LIMITS[name][1](row[LIMITS[name][0]], limit)]:
            board.beyond_limits.update(broken)
            board.stopped += 1
        else:
            is_old = "quote" in parts and problem is not None, parts != ("quote",) and row["bar_stale"]
            ranked.append((*is_old, *board.rank(row), symbol, row))
    board.rows = [entry[-1] for entry in sorted(ranked, key=lambda entry: entry[:-1])]
    return board
