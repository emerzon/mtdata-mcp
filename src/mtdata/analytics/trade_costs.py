"""What simulated trades would have cost: spread, slippage, commission and financing.

Costs are basis points of the entry price. They are positive when the trader
pays; a negative financing cost means that the broker paid the trader.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..shared.constants import DEFAULT_SLIPPAGE_BPS
from ..shared.market_units import account_currency_notional
from ..utils.coercion import finite_real
from ..utils.mt5 import mt5, resolve_broker_symbol_name
from ..utils.quote import quote_spread_bps
from ..utils.strategy_execution import SimulatedTrade
from ..utils.time import _broker_calendar_timezone, bar_close_epoch

logger = logging.getLogger(__name__)

COMMISSION_HISTORY_DAYS = 365
# Fewer quotes than this say little about the usual spread, unless they cover half of the trades.
_MIN_QUOTES = 10
# A position cannot lose more than this share of the account.
_LARGEST_LOSS = 0.999


class SpreadUnavailable(ValueError):
    """Neither past quotes nor a current one exist to charge a spread from."""

    def __init__(self, symbol: str):
        super().__init__(
            f"No bid/ask spread is available for {symbol}, so the results after "
            "costs would be wrong."
        )
        self.payload = {
            "success": False,
            "error": str(self),
            "error_code": "cost_model_unavailable",
            "symbol": symbol,
            "remediation": "Set spread_bps to the round-trip spread that you expect to pay.",
        }


@dataclass(frozen=True)
class PricedTrades:
    """Simulated trades with what each of them cost."""

    trades: Sequence[SimulatedTrade]
    spread_bps: np.ndarray
    # Whether the spread comes from a quote at the fill.
    quoted: np.ndarray
    financing_bps: np.ndarray
    nights: np.ndarray
    # Slippage and commission of a round trip, the same for every trade.
    fixed_bps: float

    @property
    def cost_bps(self) -> np.ndarray:
        return self.spread_bps + self.financing_bps + self.fixed_bps

    def only(self, chosen: np.ndarray) -> "PricedTrades":
        """Some of the trades, with what they cost."""
        arrays = {name: getattr(self, name)[chosen] for name in ("spread_bps", "quoted", "financing_bps", "nights")}
        return replace(self, trades=[trade for trade, wanted in zip(self.trades, chosen, strict=True) if wanted], **arrays)

    @cached_property
    def gross_returns(self) -> np.ndarray:
        return np.array([trade.gross_return for trade in self.trades], dtype=float)

    @cached_property
    def net_returns(self) -> np.ndarray:
        return np.maximum(self.gross_returns - self.cost_bps / 10_000.0, -_LARGEST_LOSS)

    def equity_at_closes(self, closes: np.ndarray, first_bar: int = 0) -> np.ndarray:
        """Value the account at every bar's close from ``first_bar``, starting from 1.

        The whole account goes into each trade. An open trade is valued at the
        close, less its costs and the financing for the time held so far. A
        missing close keeps the previous value.
        """
        equity = np.ones(len(closes) - first_bar)
        value = 1.0
        entry_costs = (self.spread_bps + self.fixed_bps) / 10_000.0
        financing = self.financing_bps / 10_000.0
        for trade, paid, financed, net in zip(self.trades, entry_costs, financing, self.net_returns, strict=True):
            start, end = trade.entry_idx - first_bar, trade.exit_idx - first_bar
            held = end - start
            if held > 0:
                moves = closes[trade.entry_idx:trade.exit_idx] / trade.entry_price - 1.0
                accrued = financed * np.arange(1, held + 1) / (held + 1)
                result = np.maximum(trade.direction * moves - paid - accrued, -_LARGEST_LOSS)
                equity[start:end] = value * pd.Series(1.0 + result).ffill().fillna(1.0).to_numpy()
            value *= 1.0 + net
            equity[end:] = value
        return equity


class TradeCostModel:
    """Prices simulated trades on the bars of one symbol."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        bars: pd.DataFrame,
        *,
        spread_bps: Optional[float] = None,
        slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
        commission_bps_per_side: Optional[float] = None,
        include_financing: bool = True,
        gateway: Any = None,
    ) -> None:
        self.timeframe = timeframe
        self._bars = bars
        self._times = bars["time"].to_numpy(dtype=float)
        self._source = mt5 if gateway is None else gateway
        self.symbol = resolve_broker_symbol_name(symbol, gateway=self._source)
        try:
            self.symbol_info = self._source.symbol_info(self.symbol)
        except Exception:
            self.symbol_info = None
        self.spread_bps = None if spread_bps is None else float(spread_bps)
        self.slippage_bps = float(slippage_bps)
        if commission_bps_per_side is not None:
            self.commission_bps_per_side = float(commission_bps_per_side)
            self.commission_source = "explicit"
        else:
            charged = account_commission_bps(self.symbol, self.symbol_info, self._source)
            self.commission_bps_per_side = charged or 0.0
            self.commission_source = "none_found" if charged is None else "account_deals"
        self.include_financing = bool(include_financing)
        self.financing_bps_per_night = (
            nightly_financing_bps(self.symbol_info, self._price_today())
            if self.include_financing
            else {"long": 0.0, "short": 0.0}
        )
        self.spread_source = "explicit" if self.spread_bps is not None else "real_quotes"
        self._estimate: Optional[float] = None

    def _tick(self) -> Any:
        try:
            return self._source.symbol_info_tick(self.symbol)
        except Exception:
            return None

    def _price_today(self) -> float:
        """Brokers set swaps in points or money for the present price. That of an old period can be a tenth of it."""
        for source in (self.symbol_info, self._tick()):
            bid = finite_real(getattr(source, "bid", None))
            if bid and bid > 0:
                return bid
        from ..services.data_service import fetch_history_frame

        try:
            newest = fetch_history_frame(self.symbol, self.timeframe, 1, gateway=self._source)
        except (RuntimeError, ValueError):
            newest = self._bars
        return float(newest["close"].iloc[-1])

    def price(self, *batches: Sequence[SimulatedTrade]) -> List[PricedTrades]:
        """Add the costs to one or more lists of trades on these bars.

        Price everything that will be compared in one call: the trades then
        share the quotes that could be read in time, and their average.
        """
        quotes = self._read_quotes([trade for trades in batches for trade in trades])
        average = float(np.mean(list(quotes.values()))) if quotes else None
        return [self._price(trades, quotes, average) for trades in batches]

    def _price(
        self, trades: Sequence[SimulatedTrade], quotes: Dict[float, float], average: Optional[float]
    ) -> PricedTrades:
        nights = nights_held(
            np.array([self._times[trade.entry_idx] for trade in trades], dtype=float),
            np.array([self._exit_epoch(trade) for trade in trades], dtype=float),
            finite_real(getattr(self.symbol_info, "swap_rollover3days", None)),
        )
        rates = self.financing_bps_per_night or {"long": 0.0, "short": 0.0}
        long = np.array([trade.direction > 0 for trade in trades], dtype=bool)
        spread = np.array([quotes.get(self._quote_window(trade)[0], math.nan) for trade in trades], dtype=float)
        quoted = np.isfinite(spread)
        if not quoted.all():
            # The average keeps the mean result right; the usual spread would not.
            spread[~quoted] = self._estimated_spread_bps() if average is None else average
        return PricedTrades(
            trades=trades,
            spread_bps=spread,
            quoted=quoted,
            financing_bps=nights * np.where(long, rates["long"], rates["short"]),
            nights=nights,
            fixed_bps=2.0 * (self.slippage_bps + self.commission_bps_per_side),
        )

    def _middle(self, bar: int) -> float:
        opened = float(self._times[bar])
        return (opened + bar_close_epoch(opened, self.timeframe)) / 2.0

    def _exit_epoch(self, trade: SimulatedTrade) -> float:
        opened = float(self._times[trade.exit_idx])
        if trade.exit_at == "inside":
            return self._middle(trade.exit_idx)
        # A trade closed at the end of a bar has not crossed into the next day yet.
        return bar_close_epoch(opened, self.timeframe) - 1.0 if trade.exit_at == "close" else opened

    def _quote_window(self, trade: SimulatedTrade) -> Tuple[float, float]:
        """Time span whose first quote shows the spread that the trade paid.

        Bars hold bid prices: a long trade pays the spread when it buys, a short
        trade when it buys back. The time of an exit inside a bar is unknown, so
        the middle of the bar stands in for it.
        """
        bar = trade.entry_idx if trade.direction > 0 else trade.exit_idx
        opened = float(self._times[bar])
        closed = bar_close_epoch(opened, self.timeframe)
        if trade.direction < 0 and trade.exit_at == "inside":
            return self._middle(bar), closed
        follows = bar + 1 < len(self._times) and self._times[bar + 1] == closed
        if trade.direction < 0 and trade.exit_at == "close" and follows:
            return closed, bar_close_epoch(closed, self.timeframe)
        return opened, closed

    def _read_quotes(self, trades: Sequence[SimulatedTrade]) -> Dict[float, float]:
        """Spread in basis points by the start of each trade's quote window."""
        if self.spread_bps is not None or not trades:
            return {}
        from ..services.data_service import (  # trade_risk_analyze needs the commission only, and this takes a while.
            fetch_first_quotes,
        )

        try:
            quotes = fetch_first_quotes(
                self.symbol, {self._quote_window(trade) for trade in trades}, gateway=self._source
            )
        except Exception as exc:
            logger.debug("Past quotes for %s are unavailable: %s", self.symbol, exc)
            return {}
        return {start: (ask - bid) / bid * 10_000.0 for start, (bid, ask) in quotes.items()}

    def _estimated_spread_bps(self) -> float:
        """The given spread, or the best guess for a broker without past quotes."""
        if self.spread_bps is not None:
            return self.spread_bps
        candidates: List[Tuple[float, str]] = []
        tick = self._tick()
        current = quote_spread_bps(getattr(tick, "bid", None), getattr(tick, "ask", None))
        if current is not None:
            candidates.append((float(current), "current_quote"))
        point = finite_real(getattr(self.symbol_info, "point", None))
        if point and "spread" in self._bars:
            # A bar stores its lowest spread, so the average is a lower bound.
            lowest = self._bars["spread"].astype(float) * point / self._bars["close"].astype(float)
            average = finite_real(float(lowest.mean()) * 10_000.0)
            if average:
                candidates.append((average, "average_bar_spread"))
        if not candidates:
            raise SpreadUnavailable(self.symbol)
        self._estimate, self.spread_source = max(candidates)
        return self._estimate

    def describe(self, *batches: PricedTrades) -> Dict[str, Any]:
        """Report what was charged on average and where the numbers come from."""
        spread, financing, total, quoted = (
            np.concatenate([getattr(batch, name) for batch in batches] or [np.empty(0)])
            for name in ("spread_bps", "financing_bps", "cost_bps", "quoted")
        )
        out: Dict[str, Any] = {
            "spread_source": self.spread_source,
            "spread_bps_round_trip": _average(spread),
        }
        priced = int(quoted.sum())
        if priced:
            out["trades_priced_from_quotes"] = priced
            out["trades_at_average_spread"] = len(quoted) - priced
        out["slippage_bps_per_side"] = self.slippage_bps
        out["commission_bps_per_side"] = round(self.commission_bps_per_side, 4)
        out["commission_source"] = self.commission_source
        if not self.include_financing:
            out["financing_source"] = "excluded"
        elif self.financing_bps_per_night is None:
            out["financing_source"] = "unavailable"
        else:
            out["financing_source"] = "current_broker_rates"
            out["financing_bps_per_night"] = {
                side: round(rate, 4) for side, rate in self.financing_bps_per_night.items()
            }
            out["financing_bps_per_trade"] = _average(financing)
        out["round_trip_cost_bps"] = _average(total)
        out["complete"] = self.complete(*batches)
        return out

    def complete(self, *batches: PricedTrades) -> bool:
        """Whether every kind of cost is known that these trades pay."""
        return self.commission_source != "none_found" and self._financing_is_known(batches)

    def _financing_is_known(self, batches: Sequence[PricedTrades]) -> bool:
        return self.financing_bps_per_night is not None or not any(batch.nights.any() for batch in batches)

    def quality(self, *batches: PricedTrades) -> str:
        """How well the charged spread is known."""
        if self.spread_bps is not None:
            return "user_assumption"
        quoted, total = _quoted_count(batches)
        if quoted == total and total:
            return "observed"
        return "estimated" if quoted < min(_MIN_QUOTES, total / 2) or not quoted else "mixed"

    def warnings(self, *batches: PricedTrades) -> List[Any]:
        """What to know before trusting the costs."""
        notes: List[str] = []
        if not any(len(batch.trades) for batch in batches):
            return notes
        if self._estimate is not None:
            basis = "the current quote" if self.spread_source == "current_quote" else "the bars' average lowest spread"
            notes.append(
                f"The broker has no past quotes for these bars, so trades are charged a spread of "
                f"{self._estimate:.2g} bps from {basis}. Set spread_bps to use your own figure."
            )
        elif self.quality(*batches) == "estimated":
            quoted, total = _quoted_count(batches)
            notes.append(
                f"Past quotes could be read for only {quoted} of {total} trades. The others are charged "
                "the same average spread. Set spread_bps to use your own figure."
            )
        if self.commission_source == "none_found":
            notes.append({"code": "commission_unavailable", "message": commission_unknown(self.symbol)})
        if not self._financing_is_known(batches):
            notes.append(
                "The broker's overnight rates are unavailable, so trades held overnight "
                "are charged no financing."
            )
        return notes


def _quoted_count(batches: Sequence[PricedTrades]) -> Tuple[int, int]:
    return sum(int(batch.quoted.sum()) for batch in batches), sum(len(batch.quoted) for batch in batches)


def _average(values: np.ndarray) -> Optional[float]:
    return round(float(values.mean()), 4) if values.size else None


def share_in_bps(amounts: Iterable[float], values: Iterable[float]) -> Optional[float]:
    """Costs as a share of the value traded, in basis points.

    An average over fills would count a small one as much as a large one, and a minimum fee weighs most on small ones.
    """
    traded = math.fsum(values)
    return math.fsum(amounts) / traded * 10_000.0 if traded > 0 else None


def account_commission_bps(symbol: str, info: Any, source: Any) -> Optional[float]:
    """Average commission and fees per fill on the account's own deals in a symbol."""
    now = datetime.now(timezone.utc)
    try:
        deals = source.history_deals_get(
            now - timedelta(days=COMMISSION_HISTORY_DAYS), now + timedelta(days=1), group=symbol
        )
    except Exception:
        return None
    paid, traded = [], []
    for deal in deals or ():
        if getattr(deal, "symbol", None) != symbol or getattr(deal, "type", None) not in (0, 1):
            continue
        volume, price, commission, fee = (
            finite_real(getattr(deal, name, None)) or 0.0 for name in ("volume", "price", "commission", "fee")
        )
        value = account_currency_notional(volume=volume, price=price, symbol_info=info)
        if value:
            traded.append(value)
            paid.append(-(commission + fee))
    share = share_in_bps(paid, traded)
    return None if share is None else max(0.0, share)


_learned_commissions: Dict[Tuple[Any, Any, str], Tuple[float, float]] = {}


def learned_commission_bps(account: Any, symbol: str, info: Any, source: Any) -> Optional[float]:
    """The same, but what was learned counts for an hour, because it takes a while to read the deals of a year."""
    key = getattr(account, "login", None), getattr(account, "server", None), symbol
    bps, learned_at = _learned_commissions.get(key, (None, 0.0))
    if bps is None or time.monotonic() - learned_at > 3_600:
        bps = account_commission_bps(symbol, info, source)
        if bps is not None:
            _learned_commissions[key] = bps, time.monotonic()
    return bps


def commission_unknown(symbol: str) -> str:
    """What to say if nothing could be learned, mostly because there are no such deals."""
    return (
        f"No commission is charged, because none could be learned from past deals in {symbol} on this account. Set "
        "commission_bps_per_side to what your broker charges, or to 0 if that is nothing."
    )


def round_trip_commission(
    account: Any, symbol: str, info: Any, price: float, source: Any, bps: Optional[float] = None,
) -> Optional[float]:
    """Commission and fees for opening and closing one lot, or None if the account has no past deals in the symbol.

    ``bps`` per fill replaces those of the past deals.
    """
    if bps is None:
        bps = learned_commission_bps(account, symbol, info, source)
    value = account_currency_notional(volume=1.0, price=price, symbol_info=info)
    return None if bps is None or value is None else 2 * bps / 10_000 * value


def nightly_financing_bps(info: Any, price: float) -> Optional[Dict[str, float]]:
    """Cost of holding a position for one night at the broker's current rates."""
    mode = finite_real(getattr(info, "swap_mode", None))
    if mode == 0:
        return {"long": 0.0, "short": 0.0}
    contract = finite_real(getattr(info, "trade_contract_size", None))
    unit = None
    if mode in (1, 7, 8):  # points
        unit = (finite_real(getattr(info, "point", None)) or math.nan) / price
    elif mode in (2, 3) and contract:  # base or margin currency per lot
        currency = getattr(info, "currency_base" if mode == 2 else "currency_margin", None)
        if currency == getattr(info, "currency_profit", None):
            unit = 1.0 / (contract * price)
        elif currency == getattr(info, "currency_base", None):
            unit = 1.0 / contract
    elif mode == 4:  # account currency per lot
        unit = 1.0 / (account_currency_notional(volume=1.0, price=price, symbol_info=info) or math.nan)
    elif mode in (5, 6):  # percent per year of 360 days
        unit = 1.0 / 100.0 / 360.0
    rates = [finite_real(getattr(info, name, None)) for name in ("swap_long", "swap_short")]
    if unit is None or not math.isfinite(unit) or None in rates:
        return None
    return {side: -rate * unit * 10_000.0 for side, rate in zip(("long", "short"), rates)}


def nights_held(entries: np.ndarray, exits: np.ndarray, triple_day: Optional[float]) -> np.ndarray:
    """Count the broker's midnights between two UTC times the way they are charged.

    The nights from Monday to Friday count once and the triple day (0 is Sunday)
    three times, which pays for the weekend. Brokers that name no such day charge
    all seven nights.
    """
    if not len(entries):
        return np.zeros(0)
    zone = _broker_calendar_timezone(datetime.fromtimestamp(float(exits[-1]), tz=timezone.utc))
    first, last = (
        pd.to_datetime(epochs, unit="s", utc=True).tz_convert(zone).tz_localize(None).to_numpy().astype("datetime64[D]")
        for epochs in (entries, exits)
    )
    if triple_day is None or not 0 <= triple_day <= 6:
        return (last - first).astype(float)
    triple = int(triple_day + 6) % 7  # numpy begins the week on Monday.
    weekdays = np.busday_count(first, last)
    triples = np.busday_count(first, last, weekmask=[day == triple for day in range(7)])
    return (weekdays + triples * (2 if triple < 5 else 3)).astype(float)
