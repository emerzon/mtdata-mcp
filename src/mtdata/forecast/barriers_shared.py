"""Bars, quotes, names and seeds that the barrier tools share."""

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..analytics.trade_costs import commission_unknown, learned_commission_bps
from ..shared.constants import DEFAULT_SLIPPAGE_BPS
from ..utils.barriers import get_pip_size as _get_pip_size
from ..utils.barriers import get_tick_size as _get_tick_size
from ..utils.coercion import coerce_finite_float
from ..utils.coercion import safe_float as _safe_float
from ..utils.freshness import (
    completed_bar_freshness_fields,
    format_age_seconds,
)
from ..utils.market_metadata import build_tick_freshness_context
from ..utils.mt5 import broker_now_epoch
from ..utils.quote import (
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    resolve_quote_tick,
    tick_epoch,
    tick_value,
)
from ..utils.time import _format_time_minimal
from .barrier_calibration import BarHistory
from .barrier_constants import AUTO_BARRIER_METHOD, BARRIER_MONTE_CARLO_METHODS
from .barrier_costs import TradeCosts, quoted_costs, with_given_costs
from .barrier_entries import BarrierEntry, assumed_quotes
from .barrier_model import BarrierModel
from .barrier_paths import normalize_seed
from .barrier_settings import MOST_PATHS
from .common import fetch_history as _fetch_history
from .common import resolve_forecast_symbol

_DEFAULT_PATHS = 10_000
SAME_BAR_NOTE = (
    "same_bar_policy had no effect, because the model knows which level comes first. It matters for past bars, "
    "for example in forecast_barrier_backtest."
)


def request_seed(params: Dict[str, Any], *request: Any) -> int:
    """The user's seed, or one that stays the same for the same request."""
    if params.get("seed") is not None:
        return normalize_seed(params["seed"])
    text = json.dumps(request, sort_keys=True, default=str, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") >> 1


def requested_paths(params: Dict[str, Any], default: int = _DEFAULT_PATHS) -> int:
    value = params.get("n_sims", params.get("sims"))
    try:
        count = default if value is None else int(value)
    except (TypeError, ValueError):
        count = 0
    if not 1 <= count <= MOST_PATHS:
        raise ValueError(f"Invalid n_sims: {value}. It must be from 1 to {MOST_PATHS:,}.")
    return count


def calculation_answer(model: BarrierModel, params: Dict[str, Any], *, n_sims: int, seed: int) -> Dict[str, Any]:
    """How the numbers were found, and what limits them."""
    if model.exact:
        ignored = [name for name in ("n_sims", "sims", "seed") if params.get(name) is not None]
        note = f"{' and '.join(ignored)} had no effect, because {model.method} is calculated exactly."
        return {"calculation": "exact", **({"warnings": [note]} if ignored else {})}
    answer: Dict[str, Any] = {"calculation": "simulated", "n_sims": n_sims, "seed": seed}
    warnings = []
    if model.sample.sigma is None:
        warnings.append(
            "Except mc_gbm_bb, methods only check simulated closes. They miss touches inside a bar, so both levels are "
            "reached somewhat more often than they say."
        )
    first = model.runs[0]
    states, fitted = first.get("requested_n_states"), first.get("fitted_n_states")
    if states is not None:
        answer["n_states"] = fitted
        if fitted < states:
            warnings.append(f"The history shows only {fitted} of the {states} regimes that were asked for.")
    if "model_summary" in first:
        answer["model_summary"] = str(first["model_summary"])
    if "params" in first:
        answer["model_parameters"] = first["params"]
    return {**answer, **({"warnings": warnings} if warnings else {})}


def normalize_barrier_method(
    method: Any,
    *,
    allow_closed_form: bool = False,
    allow_ensemble: bool = False,
) -> Optional[str]:
    method_key = str(method or "").strip().lower()
    allowed = set(BARRIER_MONTE_CARLO_METHODS)
    if allow_closed_form:
        allowed.add("closed_form")
    if allow_ensemble:
        allowed.add("ensemble")
    return method_key if method_key in allowed else None


def resolve_barrier_prob_method(method: Any, barrier_kind: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Method for the kind of barrier, what was asked for, and the reason if that was ``auto``.

    ``auto`` stays as it is for a TP/SL pair, where it can still compare models.
    """
    requested = str(method).strip().lower() if method else None
    if barrier_kind == "single_price" and requested in (None, "auto"):
        return "closed_form", requested, requested and "auto: the only method for a single price"
    return requested or AUTO_BARRIER_METHOD, requested, None


def barrier_method_error(
    method: Any,
    *,
    allow_closed_form: bool = False,
    allow_ensemble: bool = False,
) -> str:
    allowed = list(BARRIER_MONTE_CARLO_METHODS)
    if allow_closed_form:
        allowed.append("closed_form")
    if allow_ensemble:
        allowed.append("ensemble")
    return f"Unsupported barrier method: {method}. Use one of: {', '.join(allowed)}."


class MissingPrices(ValueError):
    """The market data that a request needs is not there."""


def refusal(exc: ValueError) -> Dict[str, Any]:
    """Answer to a request that cannot be met."""
    code = "insufficient_data" if isinstance(exc, MissingPrices) else "invalid_input"
    return {"success": False, "error": str(exc), "error_code": code}


def barrier_anchor_is_unbreached(*, anchor_price: float, dir_long: bool, tp_price: float, sl_price: float) -> bool:
    """Whether the price at which a trade is closed still lies between its levels.

    Levels are measured from the entry side of the quote and reached by the other side,
    so a level inside the spread would end the trade at once.
    """
    return sl_price < anchor_price < tp_price if dir_long else tp_price < anchor_price < sl_price


def barrier_anchor_breach_error(
    *, anchor_price: float, dir_long: bool, tp_price: float, sl_price: float,
) -> Dict[str, Any]:
    stop = anchor_price <= sl_price if dir_long else anchor_price >= sl_price
    breached = "stop_loss" if stop else "take_profit"
    side, quote = ("long", "bid") if dir_long else ("short", "ask")
    return {
        "success": False,
        "error": (
            f"The {breached} level is inside the spread. A {side} trade is closed at the {quote} "
            f"({anchor_price:g}), which is already beyond it, so the trade would end at once."
        ),
        "error_code": "barrier_inside_spread",
        "breached_barrier": breached,
        "simulation_reference_price": anchor_price,
        "tp_price": tp_price,
        "sl_price": sl_price,
        "remediation": "Move the level beyond the current spread.",
    }


def _format_barrier_epoch(epoch: float) -> str:
    return _format_time_minimal(float(epoch))


def _coerce_epoch(value: Any) -> Optional[float]:
    epoch = coerce_finite_float(value)
    if epoch is None or epoch <= 0.0:
        return None
    if epoch > 10_000_000_000:
        epoch /= 1000.0
    return epoch


def _positive_price(value: Any) -> Optional[float]:
    price = coerce_finite_float(value)
    return price if price is not None and price > 0 else None


def _history_freshness_context(
    df: Any,
    timeframe: str,
    *,
    symbol: Optional[str] = None,
    now_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """Describe whether the model's latest completed bar is execution-current."""
    out: Dict[str, Any] = {"history_bars_used": int(len(df))}
    try:
        first_epoch = _coerce_epoch(df["time"].iloc[0])
        last_epoch = _coerce_epoch(df["time"].iloc[-1])
    except Exception:
        first_epoch = None
        last_epoch = None
    if last_epoch is None:
        out["history_policy_ok"] = False
        return out

    observed_epoch = (
        broker_now_epoch()
        if now_epoch is None
        else float(now_epoch)
    )
    freshness = completed_bar_freshness_fields(
        symbol,
        timeframe,
        last_epoch,
        now_epoch=observed_epoch,
        item="data",
        tolerance_bars=1,
    )
    if not freshness:
        out["history_policy_ok"] = False
        return out
    completed_bar_end = float(freshness["data_as_of_epoch"])
    last_bar_open = _format_barrier_epoch(last_epoch)
    out.update(
        {
            "history_last_bar_open": last_bar_open,
            "history_last_bar_open_epoch": float(last_epoch),
            "last_bar_open": last_bar_open,
            "data_as_of": _format_barrier_epoch(completed_bar_end),
            "data_as_of_epoch": float(completed_bar_end),
            "last_observation_close_time": _format_barrier_epoch(completed_bar_end),
            "last_observation_close_epoch": float(completed_bar_end),
            "data_freshness_seconds": freshness["data_age_seconds"],
            "data_stale": freshness["data_stale"],
            "stale_after_seconds": freshness["stale_after_seconds"],
            "freshness_basis": freshness["freshness_basis"],
            "freshness_age_metric": freshness["freshness_age_metric"],
            "bar_timestamp_basis": "mt5_bar_open",
            "input_bar_policy": "closed_bars_only",
            "timezone": "UTC",
        }
    )
    if first_epoch is not None:
        out["history_window"] = {
            "start": _format_barrier_epoch(first_epoch),
            "end": _format_barrier_epoch(completed_bar_end),
            "bars_used": int(len(df)),
            "timezone": "UTC",
            "input_bar_policy": "closed_bars_only",
        }
    for key, value in freshness.items():
        if key not in {
            "data_as_of",
            "data_as_of_epoch",
            "data_age_seconds",
            "data_stale",
            "stale_after_seconds",
            "freshness_basis",
            "freshness_age_metric",
        }:
            out[key] = value
    return out


def _live_reference_time_context(symbol: str, *, now_epoch: Optional[float] = None) -> Dict[str, Any]:
    """Both sides of the current MT5 quote and its age."""
    try:
        from ..utils.mt5 import mt5 as _mt5
    except Exception:
        return {"reference_usable_for_live": False}
    try:
        raw_tick = _mt5.symbol_info_tick(symbol)
    except Exception:
        raw_tick = None
    if now_epoch is None:
        now_epoch = broker_now_epoch()
    tick, quote_source = resolve_quote_tick(
        _mt5,
        symbol,
        raw_tick,
        now_epoch=now_epoch,
    )
    if tick is None:
        return {"reference_usable_for_live": False}

    epoch = tick_epoch(tick)
    if epoch is None:
        return {"reference_usable_for_live": False}

    freshness = build_tick_freshness_context(
        symbol,
        tick_epoch=epoch,
        now_epoch=now_epoch,
        item="reference price",
    )
    freshness.update(quote_source)
    bid = tick_value(tick, "bid")
    ask = tick_value(tick, "ask")
    spread = compute_spread_metrics(bid, ask)
    enforce_quote_execution_readiness(
        freshness,
        bid=bid,
        ask=ask,
        quote_source_conflict=freshness.get("quote_source_conflict"),
    )
    age_seconds = freshness.get("data_age_seconds")
    out = {
        "reference_price_time": _format_barrier_epoch(epoch),
        "reference_price_time_epoch": float(epoch),
        "reference_price_age_seconds": age_seconds,
        "reference_price_age": format_age_seconds(age_seconds),
        "reference_price_stale": freshness.get("data_stale"),
        "reference_freshness_state": freshness.get("freshness_state"),
        "reference_live_max_age_seconds": freshness.get("live_max_age_seconds"),
        "reference_usable_for_live": freshness.get("usable_for_live_trading"),
        "reference_spread_quality": freshness.get("spread_quality"),
        "reference_quote_source": freshness.get("quote_source"),
        "reference_quote_source_state": freshness.get("quote_source_state"),
        "reference_bid": _positive_price(bid),
        "reference_ask": _positive_price(ask),
        "reference_spread": _safe_float(spread.get("spread")),
        "reference_spread_pct": _safe_float(spread.get("spread_pct")),
    }
    for source_key, output_key in (
        ("symbol_info_tick_time_epoch", "reference_symbol_info_tick_time_epoch"),
        ("stream_tick_time_epoch", "reference_stream_tick_time_epoch"),
        ("quote_source_conflict", "reference_quote_source_conflict"),
        ("warning", "reference_quote_warning"),
    ):
        if freshness.get(source_key) is not None:
            out[output_key] = freshness[source_key]
    for key in (
        "market_status",
        "market_status_reason",
        "market_status_source",
        "freshness_policy_relaxed",
    ):
        if freshness.get(key) is not None:
            out[key] = freshness[key]
    return out


def _learned_commission(symbol: str) -> Optional[float]:
    """What this account has paid per fill in the symbol, in basis points. None if it has never traded it."""
    from ..utils.mt5 import _symbol_ready_guard, mt5

    with _symbol_ready_guard(symbol):  # MetaTrader may not know what a hidden symbol is worth before its first quote.
        return learned_commission_bps(mt5.account_info(), symbol, mt5.symbol_info(symbol), mt5)


def _symbol_price_precision(symbol: str) -> Optional[int]:
    try:
        from ..utils.mt5 import get_symbol_info_cached

        info = get_symbol_info_cached(symbol)
    except Exception:
        return None
    if info is None:
        return None
    try:
        digits = int(info.digits)
    except Exception:
        return None
    return max(0, digits)


@dataclass(frozen=True)
class Market:
    """Closed bars to learn from, and the prices at which a trade starts and could be closed right away."""

    symbol: str
    symbol_requested: Optional[str]
    timeframe: str
    frame: pd.DataFrame
    costs: TradeCosts
    # Where the entry price comes from, and the age of the quote if there is one.
    source: str
    quote: Dict[str, Any]
    live_wanted: bool
    tick_size: Optional[float]
    pip_size: Optional[float]
    # An assumed fill or an order that waits. If nobody named a spread, a waiting order gets the present one.
    entry: Optional[Dict[str, Any]] = None

    def last(self, bars: int) -> "Market":
        return replace(self, frame=self.frame.iloc[-bars:].reset_index(drop=True))

    def charged(self, given: Dict[str, Any], *, long: bool) -> Tuple[TradeCosts, List[Dict[str, Any]]]:
        """All costs of a trade, and a warning if one is unknown. ``given`` are those that the user has named.

        The others are the same as in backtests and trade ideas: what this account has paid so far, and a usual slippage.
        """
        costs = with_given_costs(self.costs, given, long=long, pip_size=self.pip_size)
        usual, warnings = {}, []
        if costs.commission is None:
            per_fill = _learned_commission(self.symbol)
            if per_fill is None:
                warnings.append({"code": "commission_unavailable", "message": commission_unknown(self.symbol)})
            else:
                usual["commission"] = 2 * per_fill / 100
        if costs.slippage is None:
            usual["slippage"] = 2 * DEFAULT_SLIPPAGE_BPS / 100
        return replace(costs, **usual, assumed=tuple(usual)), warnings

    @property
    def history(self) -> BarHistory:
        return BarHistory.from_frame(self.frame, self.symbol, self.timeframe)

    @property
    def warnings(self) -> List[str]:
        return list(self.frame.attrs.get("warnings") or [])

    def heading(self, horizon: int, direction: str) -> Dict[str, Any]:
        """What was asked, as the start of an answer."""
        requested = {"symbol_requested": self.symbol_requested} if self.symbol_requested else {}
        return {
            "success": True, "symbol": self.symbol, **requested, "timeframe": self.timeframe, "horizon": horizon,
            "direction": direction,
        }

    def finish(self, answer: Dict[str, Any]) -> Dict[str, Any]:
        """Add the age of bars and quote, and what stands in the way of a live trade. Leaves out empty parts."""
        bars = _history_freshness_context(self.frame, self.timeframe, symbol=self.symbol)
        answer = {**answer, **bars, **self.quote}
        blockers, warnings = [], list(answer.pop("warnings", []))
        if not bars.get("history_policy_ok"):
            blockers.append("model_history_outside_policy")
            warnings.append({"code": blockers[-1], "message": "The last bars are too old for a live trade."})
        if self.quote and not self.quote.get("reference_usable_for_live"):
            blockers.append("reference_quote_not_live")
            said = "The quote is not live. Check it with market_ticker and ask again before you trade."
            warnings.append({"code": blockers[-1], "message": said})
        elif not self.quote and not self.entry:
            blockers.append("live_reference_quote_not_used")
            if self.live_wanted:
                said = "There is no live quote, so levels are measured from the last close."
                warnings.append({"code": blockers[-1], "message": said})
        if self.entry:
            answer.pop("recommendation", None)
            result = "verdict and ev_pct" if "ev_pct" in answer else "status_reason and best.ev" if "best" in answer else ""
            if result:
                answer["note"] = f"There is no recommendation for an assumed or waiting entry. {result} say what it is worth."
        elif blockers and "recommendation" in answer:
            answer["recommendation"] = "avoid"
        answer |= {
            "usable_for_live_trading": None if self.entry else not blockers, "execution_blockers": blockers,
            "warnings": warnings or None, "price_precision": _symbol_price_precision(self.symbol),
        }
        return {key: value for key, value in answer.items() if value is not None}


def load_market(
    symbol: str, timeframe: str, direction: str, *, bars: int, as_of: Optional[str] = None,
    start: Optional[str] = None, end: Optional[str] = None, entry: Optional[Dict[str, Any]] = None,
    use_quote: bool = True,
) -> Market:
    """Load closed bars, and a quote unless the trade is assumed or starts in the past. A start alone ends now.

    A long trade is bought at the ask and closed at the bid, a short trade the other way round.
    """
    symbol, requested = resolve_forecast_symbol(symbol)
    frame = _fetch_history(symbol, timeframe, bars, as_of=as_of, start=start, end=end)
    if len(frame) < 10:
        raise MissingPrices("Insufficient history for simulation")
    long = direction == "long"
    needs_spread = bool(entry and entry.get("expiry_bars") and entry.get("spread") is None)
    live = use_quote and not (as_of or end) and (not entry or needs_spread)
    quote = _live_reference_time_context(symbol) if live else {}
    price, closing = (quote.get(f"reference_{side}") for side in (("ask", "bid") if long else ("bid", "ask")))
    if price and closing and (closing > price if long else closing < price):
        closing = None  # an inverted quote has no spread
    fresh = quote.get("reference_usable_for_live")
    spread_source = "live_quote" if fresh else "last_quote"
    closes = frame["close"].astype(float)
    if entry:
        if price and closing:
            entry = {**entry, "spread": abs(price - closing)}
        else:
            spread_source = "entry"
        price, closing = assumed_quotes(entry, direction)
        if entry.get("spread") is None:
            closing = None  # nobody said what the spread is
        # An order that waits has a price of its own, so the age of the quote does not matter.
        quote, source = {}, "pending_entry" if entry.get("expiry_bars") else "hypothetical_entry"
    elif price:
        source = f"{'live' if fresh else 'last'}_tick_{'ask' if long else 'bid'}"
    else:
        quote, closing, source, spread_source = {}, None, "close", "missing"
        price = float(closes.iloc[-1])
        if not np.isfinite(price) or price <= 0:
            raise MissingPrices("Latest close is non-finite; refresh history or enable a live reference price.")
    usable = frame[np.isfinite(closes) & (closes > 0)].reset_index(drop=True)
    return Market(
        symbol, requested, timeframe, usable, quoted_costs(price, closing, spread_source), source, quote, live,
        _get_tick_size(symbol), _get_pip_size(symbol), entry,
    )
