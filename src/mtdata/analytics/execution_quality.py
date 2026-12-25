"""trade_execution_quality: what the fills of the past cost, compared with the prices that they could have had."""

from __future__ import annotations

import math
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from mtdata.analytics.requests import TradeExecutionQualityRequest

from ..core.trading.book import EndCall
from ..core.trading.requests import TradeHistoryRequest
from ..core.trading.sizing import broker_pnl
from ..core.trading.use_cases.history import (
    PastTrades,
    _ask_terminal,
    plain_records,
    read_past_trades,
)
from ..core.trading.validation import _trade_history_action, order_type_name
from ..services.data_service import TicksUnavailable, fetch_tick_frame
from ..shared.market_units import account_currency_notional
from ..shared.symbols import is_probably_crypto_symbol, is_probably_fx_session_symbol
from ..utils.coercion import finite_real, round_significant
from ..utils.mt5 import account_currency_from_gateway, broker_now_epoch
from ..utils.mt5_enums import trade_direction
from ..utils.quote import tick_epoch
from ..utils.sessions import market_session_label, session_definition_for_clock
from ..utils.statistics import mean_confidence_interval
from .engine_common import _mapping
from .trade_costs import share_in_bps

# What a fill was, if a stop, a target or the broker closed the position. All others are orders of the trader.
_KINDS = {
    "SL": "stop", "TP": "target",
    **dict.fromkeys(("SO", "rollover", "variation_margin", "split", "corporate_action"), "forced"),
}
_WAITING = ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "BUY_STOP_LIMIT", "SELL_STOP_LIMIT")
_QUOTE_CHUNK = 300
# On a real terminal, 200 fills took 1.6 to 2.8 s, and 610 fills 6.4 s. Ticks that it has to download take longer.
_QUOTE_SECONDS = 15.0
# Brokers keep ticks for a limited time, and remove symbols. After so many chunks in a row without any quote of a symbol,
# the terminal is not asked for older ones.
_MOST_MISSES = 5
_DEFINITIONS = {
    "kind": (
        "market: orders at the market price, against the quote when they were sent. pending: against the price of the "
        "order. stop and target: exits, against their level. forced: closed by the broker, against the quote."
    ),
    "slippage": (
        "How much worse the fills were. Below zero they were better. amount is in the currency of the account, the others "
        "are basis points of the price. A mean counts every fill the same, while the costs weigh them by their value."
    ),
    "mean_range_95": "Where the true mean lies in 95 of 100 cases, if the fills are independent of each other.",
    "costs": (
        "In the currency of the account, at the present rates. spread is half the spread of the quote, which every "
        "fill pays against the middle of bid and ask. bps is the share of the value that these fills traded."
    ),
    "market_order_latency_ms": "From the arrival of the order at the broker to the fill, by the clock of the broker.",
    "markouts": (
        "Where the middle of bid and ask was some seconds after a fill. Above zero, it went the way of the trade."
    ),
}


class _Quote(NamedTuple):
    bid: float
    ask: float
    age: float  # in seconds

    @property
    def mid(self) -> float:
        return self.bid + (self.ask - self.bid) / 2.0


class _Quotes:
    """The quotes in force at moments of the past, read in chunks of five minutes that nearby fills share."""

    def __init__(self, gateway: Any, max_age: float) -> None:
        self.gateway, self.max_age = gateway, max_age
        self.now, self.deadline = broker_now_epoch(), time.monotonic() + _QUOTE_SECONDS
        self.failed: set[str] = set()  # symbols with quotes that MetaTrader did not return
        self.out_of_time = False
        self._chunks: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
        self._misses: Counter[str] = Counter()  # by symbol, in a row

    def at(self, symbol: str, moment: float) -> Optional[_Quote]:
        """The last quote before a moment. In MetaTrader a quote counts until the next one, but not for ever."""
        chunk = int(moment // _QUOTE_CHUNK)
        while moment <= self.now and (chunk + 1) * _QUOTE_CHUNK > moment - self.max_age:
            quotes = self._read(symbol, chunk)
            if quotes is None:
                return None  # Quotes of the chunk before would look like the last ones.
            epochs, bids, asks = quotes
            place = int(np.searchsorted(epochs, moment, side="right")) - 1
            if place >= 0:
                age = float(moment - epochs[place])
                return _Quote(float(bids[place]), float(asks[place]), age) if age <= self.max_age else None
            chunk -= 1
        return None

    def _read(self, symbol: str, chunk: int) -> Optional[np.ndarray]:
        """Times, bids and asks of a chunk, or None if they are unknown."""
        if (symbol, chunk) in self._chunks:
            return self._chunks[symbol, chunk]
        self.out_of_time = self.out_of_time or time.monotonic() > self.deadline
        if self.out_of_time or self._misses[symbol] >= _MOST_MISSES:
            return None
        start, end = (datetime.fromtimestamp(edge * _QUOTE_CHUNK, timezone.utc) for edge in (chunk, chunk + 1))
        try:
            ticks, _ = fetch_tick_frame(
                symbol, start, end, 1_000_000, gateway=self.gateway, retry=not self._misses[symbol],
            )
            found = ticks.loc[ticks["spread_valid"].astype(bool), ["epoch", "bid", "ask"]].to_numpy(dtype=float).T
        except TicksUnavailable:
            self.failed.add(symbol)
            found = None
        self._chunks[symbol, chunk] = found
        self._misses[symbol] = 0 if found is not None and found.size else self._misses[symbol] + 1
        return found


def analyze_execution_quality(request: TradeExecutionQualityRequest, gateway: Any) -> Dict[str, Any]:
    wanted = {name: getattr(request, name) for name in ("start", "end", "symbol", "side", "magic")}
    if "minutes_back" in request.model_fields_set:
        wanted["minutes_back"] = request.minutes_back
    try:
        past = read_past_trades(TradeHistoryRequest(**wanted), gateway=gateway)
        orders = {row["ticket"]: row for row in map(_mapping, _ask_terminal(gateway, "orders", *past.period.epochs))}
    except EndCall as end:
        return end.answer
    deals, skipped = _fills([] if past.message else plain_records(past.rows))
    examined = deals[-request.limit:][::-1]  # the newest first, because the broker may have no quotes of the old ones
    answer: Dict[str, Any] = {"success": True, **past.period.describe()}
    if past.symbol:
        answer["symbol"] = past.symbol
        if past.symbol.casefold() != request.symbol.casefold():
            answer["symbol_input"] = request.symbol
    answer.update({name: wanted[name] for name in ("side", "magic") if wanted[name] is not None})
    answer.update(currency=account_currency_from_gateway(gateway), fills=len(examined))
    if len(deals) > len(examined):
        answer["fills_in_period"] = len(deals)
    if skipped:
        answer["skipped"] = skipped
    if not examined:
        chosen = any(getattr(request, name) is not None for name in ("symbol", "side", "magic"))
        text = "There are no fills that match in this period." if chosen else "There are no fills in this period."
        return {**answer, "status": "no_fills", "message": text}
    quotes = _Quotes(gateway, request.quote_window_seconds)
    infos = {symbol: gateway.symbol_info(symbol) for symbol in {deal["symbol"] for deal in examined}}
    frame = pd.DataFrame([
        _examine(deal, orders.get(deal.get("order")) or {}, infos[deal["symbol"]], request, quotes) for deal in examined
    ])
    numbers = ["duration_ms", "slippage_bps", "quote_age_seconds", "spread_cost", "slippage_cost", "fees", "value"]
    numbers += [name for name in frame if name.startswith("markout_")]
    frame[numbers] = frame[numbers].astype(float)
    answer.update(_summary(frame, orders, request, past.digits))
    if request.detail in ("standard", "full"):
        answer.update(_breakdowns(frame, past.digits))
    if request.detail == "full":
        answer.update(_everything(frame))
    if notes := _warnings(frame, request, quotes, past, len(deals)):
        answer["warnings"] = notes
    return answer


# --- the fills


def _fills(rows: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    """The deals that took place at a price of the market, the oldest first, and how many others there are."""
    fills, skipped = [], Counter()
    for row in rows:
        if trade_direction(row.get("type")) is None:
            continue  # a deposit, a commission in a deal of its own, and so on
        if _trade_history_action(row, history_kind="deals") == "close_by":
            skipped["close_by"] += 1  # Two positions cancel each other out, at the prices where they were opened.
        elif row.get("timestamp_anomaly") is True:
            skipped["future_time"] += 1
        elif row["at"] is None or not all((finite_real(row.get(name)) or 0.0) > 0 for name in ("volume", "price")):
            skipped["invalid"] += 1
        else:
            fills.append(row)
    return fills, dict(skipped)


def _examine(
    deal: Dict[str, Any], order: Dict[str, Any], info: Any, request: TradeExecutionQualityRequest, quotes: _Quotes,
) -> Dict[str, Any]:
    """What kind of fill it was, the price that it should have had, the prices that followed, and what it cost."""
    symbol, side, at = deal["symbol"], trade_direction(deal["type"]), deal["at"]
    price, volume = float(deal["price"]), float(deal["volume"])
    order_type = order_type_name(order["type"]) if order else None
    own = "pending" if order_type in _WAITING else "market" if order_type in ("BUY", "SELL") else "unknown"
    kind = _KINDS.get(deal["exit_trigger"], own)
    sent = tick_epoch({"time_msc": order.get("time_setup_msc"), "time": order.get("time_setup")})
    if sent is not None and sent > at:
        sent = None  # One of the two times is wrong, so the quote that the order met is unknown.
    arrival = quotes.at(symbol, sent) if sent is not None and kind in ("market", "forced") else None
    quote = arrival or quotes.at(symbol, at)
    asked = finite_real(order.get("price_open")) or None
    if kind in ("stop", "target"):  # MetaTrader stores the level as the price of the order.
        basis, benchmark = "level", asked or deal["exit_trigger_price"]
    elif kind == "pending" or "order_price" in (request.benchmark, None if arrival else request.benchmark_fallback):
        basis, benchmark = "order_price", asked
    else:
        basis, benchmark = "arrival_quote", arrival and (arrival.ask if side == "BUY" else arrival.bid)

    value = account_currency_notional(volume=volume, price=price, symbol_info=info)

    def move(start: float, end: float) -> float:
        """How far the price went in the direction of the fill, as a share."""
        return (end - start) / start * (1.0 if side == "BUY" else -1.0)

    def money(start: float, end: float) -> Optional[float]:
        amount = broker_pnl(quotes.gateway, symbol, info, side=side, volume=volume, opened=start, closed=end)
        # The calculator of MetaTrader may have no answer for symbols that are not in Market Watch.
        return value * move(start, end) if amount is None and value is not None else amount

    charges = [deal.get(name) or 0.0 for name in ("commission", "fee")]
    wrong = {"commission", "fee"}.intersection(deal.get("invalid_money_fields") or ())
    fill = {
        "fill_time": deal["time"], "symbol": symbol, "side": side, "volume": volume, "price": price,
        "kind": kind, "order_type": order_type, "benchmark": basis if benchmark else None, "benchmark_price": benchmark,
        "slippage_bps": move(benchmark, price) * 10_000.0 if benchmark else None,
        "spread_cost": money(quote.mid, quote.ask if side == "BUY" else quote.bid) if quote else None,
        "slippage_cost": money(benchmark, price) if benchmark else None,
        "fees": None if wrong else -math.fsum(charges),
        "rebate": math.fsum(charge for charge in charges if charge > 0),
        "value": value,
        "duration_ms": None if sent is None else round((at - sent) * 1000.0),
        "quote_age_seconds": quote and round(quote.age), "session": _session(symbol, info, at), "at": at,
        "deal_ticket": deal["ticket"], "order_ticket": deal.get("order"), "position_ticket": deal.get("position_id"),
    }
    for seconds in request.markout_seconds:
        later = quotes.at(symbol, at + seconds) if quote else None
        fill[f"markout_{seconds}s_bps"] = move(price, later.mid) * 10_000.0 if later else None
    return fill


def _session(symbol: str, info: Any, at: float) -> Optional[str]:
    """Where in the world trading takes place, for currencies. Other markets have no such sessions."""
    path = str(getattr(info, "path", None) or "")
    if is_probably_crypto_symbol(symbol) or not is_probably_fx_session_symbol(symbol, path=path):
        return None
    return market_session_label(datetime.fromtimestamp(at, timezone.utc), session_calendar="fx")


# --- the answer


def _summary(
    frame: pd.DataFrame, orders: Dict[Any, Dict[str, Any]], request: TradeExecutionQualityRequest, digits: int,
) -> Dict[str, Any]:
    market = frame[frame["kind"] == "market"]
    measured = market["slippage_bps"].dropna()
    out: Dict[str, Any] = {}
    if missing := int(frame["quote_age_seconds"].isna().sum()):
        out["fills_without_quote"] = missing
        if missing == len(frame):
            out["status"] = "no_quotes_for_fills"
            unknown = "the spread" if len(measured) == len(market) else "the spread and the slippage of market orders"
            out["message"] = (
                f"No quotes were found for these {missing} fills, so {unknown} cannot be told. Their fees count all the same."
            )
    out["costs"] = _costs(frame, digits)
    if rebates := _sum(frame["rebate"], digits):
        out["rebates_in_fees"] = rebates
    out["slippage"] = [
        {
            "kind": kind, "fills": len(rows), "amount": _sum(rows["slippage_cost"], digits),
            **_distribution(rows["slippage_bps"]),
        }
        for kind in ("market", "pending", "stop", "target", "forced", "unknown")
        if len(rows := frame[frame["kind"] == kind])
    ]
    if len(measured):
        out["price_improvement_pct"] = round(100.0 * float((measured < 0).mean()), 1)
    if len(latency := market["duration_ms"].dropna()):
        out["market_order_latency_ms"] = _median_to_max(latency, 0)
    markouts = {seconds: frame[f"markout_{seconds}s_bps"].dropna() for seconds in request.markout_seconds}
    if any(map(len, markouts.values())):
        out["markouts"] = [
            {"seconds": seconds, "fills": len(values), **_mean_and_median(values)}
            for seconds, values in markouts.items()
        ]
    partly = [
        ticket for ticket in frame["order_ticket"].dropna().unique()
        if (finite_real(orders.get(ticket, {}).get("volume_current")) or 0.0) > 0
    ]
    if partly:
        out["partly_filled_orders"] = len(partly)
    return out


def _bps(value: float) -> float:
    return round_significant(round(float(value), 3), 3) + 0.0  # never -0.0


def _sum(amounts: pd.Series, digits: int) -> Optional[float]:
    known = amounts.dropna()
    return round(math.fsum(known), digits) + 0.0 if len(known) else None


def _mean_and_median(values: pd.Series) -> Dict[str, Any]:
    if not len(values):
        return {}
    out: Dict[str, Any] = {"mean_bps": _bps(values.mean())}
    if interval := mean_confidence_interval(values):
        out["mean_range_95"] = [_bps(edge) for edge in interval]
    return {**out, "median_bps": _bps(values.median())}


def _distribution(values: pd.Series) -> Dict[str, Any]:
    known = values.dropna()
    out: Dict[str, Any] = {} if len(known) == len(values) else {"measured": len(known)}
    if len(known):
        out.update(_mean_and_median(known), p90_bps=_bps(known.quantile(0.9)), worst_bps=_bps(known.max()))
    if len(known) >= 100:
        out["p99_bps"] = _bps(known.quantile(0.99))
    return out


def _median_to_max(values: pd.Series, digits: int) -> Dict[str, Any]:
    figures = {"median": values.median(), "p90": values.quantile(0.9), "max": values.max()}
    return {name: round(float(value), digits or None) for name, value in figures.items()}


def _costs(frame: pd.DataFrame, digits: int) -> List[Dict[str, Any]]:
    """Spread, slippage and fees in money. They only add up to a total if they are known for all fills."""
    parts = {"spread": frame["spread_cost"], "slippage": frame["slippage_cost"], "commission_and_fees": frame["fees"]}
    if frame[["spread_cost", "slippage_cost", "fees"]].notna().all(axis=None):
        parts["total"] = sum(parts.values())
    return [{"part": name, **_paid(costs, frame, digits)} for name, costs in parts.items() if costs.notna().any()]


def _paid(costs: pd.Series, frame: pd.DataFrame, digits: int) -> Dict[str, Any]:
    known = costs.notna()
    share = share_in_bps(costs[known & frame["value"].notna()], frame["value"][known].dropna())
    return {
        "fills": int(known.sum()), "amount": _sum(costs, digits), "bps": None if share is None else _bps(share),
    }


def _breakdowns(frame: pd.DataFrame, digits: int) -> Dict[str, Any]:
    market, pending = (frame[(frame["kind"] == kind) & frame["slippage_bps"].notna()] for kind in ("market", "pending"))

    def table(rows: pd.DataFrame, *keys: str) -> List[Dict[str, Any]]:
        return [
            {**dict(zip(keys, group)), "fills": len(items), **_distribution(items["slippage_bps"])}
            for group, items in rows.groupby(list(keys))
        ]

    tables = {
        "market_orders_by_symbol_and_side": table(market, "symbol", "side"),
        "market_orders_by_session": table(market, "session"),
        "market_orders_by_hour_utc": table(market.assign(hour_utc=(market["at"] // 3600 % 24).astype(int)), "hour_utc"),
        "pending_orders_by_type": table(pending, "order_type"),
    }
    if frame["fees"].fillna(0.0).ne(0.0).any():
        tables["fees_by_symbol"] = [_fees_of(symbol, rows, digits) for symbol, rows in frame.groupby("symbol")]
    out: Dict[str, Any] = {"breakdowns": {name: rows for name, rows in tables.items() if rows}}
    if len(waits := pending["duration_ms"].dropna()):
        out["pending_wait_seconds"] = _median_to_max(waits / 1000.0, 1)
    if len(ages := frame["quote_age_seconds"].dropna()):
        out["quote_age_seconds"] = _median_to_max(ages, 0)
    return out


def _fees_of(symbol: str, rows: pd.DataFrame, digits: int) -> Dict[str, Any]:
    """All fees of a symbol, and how much those of single fills differ. A minimum fee weighs most on small ones."""
    known = rows[rows["fees"].notna()]
    out = {"symbol": symbol, **_paid(known["fees"], known, digits)}
    if len(single := (known["fees"] / known["value"] * 10_000.0).dropna()):
        out.update(median_fill_bps=_bps(single.median()), p90_fill_bps=_bps(single.quantile(0.9)))
    if lots := math.fsum(known["volume"]):
        out.update(lots=round_significant(lots), per_lot=round_significant(math.fsum(known["fees"]) / lots, 4) + 0.0)
    return out


def _everything(frame: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"definitions": dict(_DEFINITIONS)}
    if frame["session"].notna().any():
        out["session_definition"] = session_definition_for_clock("UTC", "fx")
    exact = ("volume", "price", "benchmark_price")
    out["items"] = [
        {
            name: round_significant(value) if isinstance(value, float) and name not in exact else value
            for name, value in fill.items() if value is not None
        }
        for fill in plain_records(frame.drop(columns=["at", "rebate"]))
    ]
    return out


def _warnings(
    frame: pd.DataFrame, request: TradeExecutionQualityRequest, quotes: _Quotes, past: PastTrades, fills: int,
) -> List[str]:
    """Only what weakens the result."""
    notes = []
    if fills > len(frame):
        notes.append(
            f"Only the newest {len(frame)} of {fills} fills are examined, those since {frame['fill_time'].iloc[-1]}. "
            "Raise the limit for more, or ask for a shorter period."
        )
    missing = int(frame["quote_age_seconds"].isna().sum())
    if len(frame) * 0.05 < missing < len(frame):
        notes.append(
            f"{missing} of {len(frame)} fills have no quote, so spread and slippage leave them out. Quotes are rare in "
            "quiet hours, when spreads are wide, so trading may have cost more than it seems."
        )
    if quotes.failed:
        notes.append(
            f"MetaTrader did not return all quotes of {', '.join(sorted(quotes.failed))}. Perhaps the broker no longer lists "
            "the symbol. The fees count all fills in any case."
        )
    if quotes.out_of_time:
        notes.append(
            f"Quotes were read for {_QUOTE_SECONDS:.0f} s and no longer, because other programs need the terminal too. "
            "Ask for a shorter period, or for one symbol."
        )
    asked = int(((frame["kind"] == "market") & (frame["benchmark"] == "order_price")).sum())
    if asked and request.benchmark == "arrival_quote":
        notes.append(f"{asked} market orders without a quote are compared with the price that they asked for.")
    if invalid := int(frame["fees"].isna().sum()):
        notes.append(
            f"MetaTrader gives no valid commission or fee for {invalid} of {len(frame)} fills. The sum leaves them out."
        )
    if apart := past.charges.get("commission"):
        notes.append(
            f"The broker also booked {-apart:.{past.digits}f} of commission for the whole account in this period. "
            "Nothing says to which fills it belongs, so it is not in these costs."
        )
    measured = int(frame.loc[frame["kind"] == "market", "slippage_bps"].notna().sum())
    if 0 < measured < request.min_sample:
        notes.append(
            f"Only {measured} market orders could be measured. Averages of fewer than {request.min_sample} say little."
        )
    return notes
