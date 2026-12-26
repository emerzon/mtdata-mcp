"""Trade past forecasts, to see what they would have earned after costs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..analytics.trade_costs import SpreadUnavailable, TradeCostModel
from ..analytics.trade_performance import judge_trades, performance_metrics
from ..utils.strategy_execution import MissingFillPrice, SimulatedTrade
from ..utils.time import bar_close_epoch, format_epoch_utc

# By anchor, the expected change of the price as a fraction.
Signals = Mapping[int, float]


@dataclass
class TradingResults:
    """What trading on each method's forecasts would have earned."""

    # By method, the fields to add to its result.
    by_method: Dict[str, Dict[str, Any]]
    # Smallest expected move that was traded, as a fraction. None if nobody knows what a trade costs.
    threshold: Optional[float] = None
    # By method and anchor, the fields to add to that test point.
    by_test: Dict[str, Dict[int, Dict[str, Any]]] = field(default_factory=dict)
    cost_model: Optional[Dict[str, Any]] = None
    cost_quality: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


def trade_rule(horizon: int, threshold: Optional[float], *, at_cost: bool = False) -> str:
    """Describe the trades. With ``at_cost``, the threshold is what it costs on average to trade every forecast."""
    size = f" by more than {100.0 * threshold:.3g}%" if threshold else " by more than a trade costs" if threshold is None else ""
    held = f"{horizon} bars" if horizon > 1 else "one bar"
    why = " Trading every forecast would cost that much on average, so smaller moves cannot pay." if at_cost and threshold else ""
    return (
        f"Buy at the next bar's open if the forecast ends above the last close{size}, "
        f"sell if it ends below{size}, and close the trade after {held}.{why}"
    )


def _trades(
    signals: Signals, opens: np.ndarray, closes: np.ndarray, horizon: int, threshold: float
) -> List[SimulatedTrade]:
    trades = []
    for anchor, expected in signals.items():
        if not abs(expected) > threshold:
            continue
        entry, last = anchor + 1, anchor + horizon
        if not (math.isfinite(opens[entry]) and opens[entry] > 0):
            raise MissingFillPrice("open", entry)
        trades.append(SimulatedTrade(
            1 if expected > 0 else -1, entry, last, float(opens[entry]), float(closes[last]), "horizon", "close",
        ))
    return trades


def _withheld(reason: str, note: str) -> Dict[str, Any]:
    return {"metrics_available": False, "metrics_reason": reason, "metrics_note": note}


def _no_trades(signals: Signals) -> Dict[str, Any]:
    note = "No forecast moved far enough from the last close to trade."
    return {**_withheld("no_trades", note), "forecasts_not_traded": len(signals)}


def trade_forecasts(
    signals_by_method: Mapping[str, Signals],
    bars: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    horizon: int,
    threshold: Optional[float],
    first_bar: int,
    last_bar: int,
    costs: Mapping[str, Any],
) -> TradingResults:
    """Trade every method over the bars from ``first_bar`` to ``last_bar``.

    A trade starts at the open after the test point and ends at the close of the
    last forecast bar. Without a ``threshold``, forecasts that expect less than the
    average cost of all these trades are left out. ``costs`` are the settings of the
    cost model.
    """
    times, closes = (bars[name].to_numpy(dtype=float) for name in ("time", "close"))
    opens = bars["open"].to_numpy(dtype=float) if "open" in bars else np.full(len(bars), np.nan)
    trades: Dict[str, Union[List[SimulatedTrade], Dict[str, Any]]] = {}
    for method, signals in signals_by_method.items():
        try:
            trades[method] = _trades(signals, opens, closes, horizon, threshold or 0.0) or _no_trades(signals)
        except MissingFillPrice as exc:
            trades[method] = _withheld("missing_fill_price", f"The trades cannot be priced. {exc}")
    traded = {method: found for method, found in trades.items() if isinstance(found, list)}
    results = TradingResults({method: found for method, found in trades.items() if isinstance(found, dict)}, threshold)
    if not traded:
        return results

    model = TradeCostModel(symbol, timeframe, bars, **costs)
    try:
        priced = model.price(*traded.values())
    except SpreadUnavailable as exc:
        results.by_method.update(
            (method, _withheld(exc.payload["error_code"], str(exc))) for method in traded
        )
        results.warnings.append(f"{exc} {exc.payload['remediation']}")
        return results
    if threshold is None:
        average = float(np.concatenate([batch.cost_bps for batch in priced]).mean())
        results.threshold = max(average, 0.0) / 10_000.0
        for method, batch in zip(list(traded), priced, strict=True):
            expected = np.array([abs(signals_by_method[method][trade.entry_idx - 1]) for trade in batch.trades])
            traded[method] = batch.only(expected > results.threshold)
        results.by_method.update((method, _no_trades(signals_by_method[method])) for method, batch in traded.items() if not batch.trades)
        traded = {method: batch for method, batch in traded.items() if batch.trades}
        priced = list(traded.values())
        if not priced:
            return results
    results.cost_model, results.cost_quality = model.describe(*priced), model.quality(*priced)
    results.warnings.extend(model.warnings(*priced))
    verdicts = judge_trades(*(batch.net_returns for batch in priced))
    for method, batch, evidence in zip(traded, priced, verdicts, strict=True):
        equity = batch.equity_at_closes(closes[:last_bar + 1], first_bar)
        results.by_method[method] = {
            "metrics_available": True,
            "forecasts_not_traded": len(signals_by_method[method]) - len(batch.trades),
            "metrics": performance_metrics(
                batch.net_returns, equity, timeframe, symbol=symbol, observed_times=times[first_bar:last_bar + 1],
            ),
            "evidence": evidence,
        }
        results.by_test[method] = {
            trade.entry_idx - 1: {
                "position": "long" if trade.direction > 0 else "short",
                "entry_time": format_epoch_utc(times[trade.entry_idx]),
                "entry_price": trade.entry_price,
                "exit_time": format_epoch_utc(bar_close_epoch(times[trade.exit_idx], timeframe)),
                "exit_price": trade.exit_price,
                "cost_bps": round(float(cost), 4),
                "trade_return_gross": float(gross),
                "trade_return": float(net),
            }
            for trade, cost, gross, net in zip(
                batch.trades, batch.cost_bps, batch.gross_returns, batch.net_returns, strict=True
            )
        }
    return results
