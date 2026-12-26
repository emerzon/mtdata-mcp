"""Backtest one built-in strategy on completed bars with real trading costs."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..forecast.requests import StrategyBacktestRequest
from ..shared.output_contract import normalize_output_verbosity_detail
from ..utils.coercion import finite_real, round_figures
from ..utils.mt5 import symbol_candle_price_basis
from ..utils.strategy_execution import (
    MissingFillPrice,
    SimulatedTrade,
    reversal_trades,
)
from ..utils.time import _format_time_minimal, bar_close_epoch
from .engine_common import _rates_with_warmup
from .strategy_signals import StrategyRules
from .trade_costs import PricedTrades, SpreadUnavailable, TradeCostModel
from .trade_performance import (
    PERFORMANCE_UNITS,
    compact_metrics,
    drawdown_periods,
    judge_trades,
    monthly_results,
    percent,
    performance_metrics,
    reported_units,
    trade_distribution,
)

_MIN_EVALUATION_BARS = 5
_SIDES = {1: "long", -1: "short", 0: "flat"}


def strategy_backtest(request: StrategyBacktestRequest, gateway: Any = None) -> Dict[str, Any]:
    """Trade a strategy's signals at the next bar's open and report the result."""
    rules = StrategyRules(
        strategy=request.strategy,
        fast_period=request.fast_period,
        slow_period=request.slow_period,
        rsi_length=request.rsi_length,
        oversold=request.oversold,
        overbought=request.overbought,
    )
    try:
        bars, warmup = _rates_with_warmup(
            gateway,
            request.symbol,
            request.timeframe,
            request.lookback,
            rules.settled_bars,
            start=request.start,
            end=request.end,
        )
    except (RuntimeError, ValueError) as exc:
        return {"success": False, "error": str(exc), "error_code": "history_unavailable"}
    # The signal at the close of the bar before decides the first trade.
    first = max(warmup, rules.required_bars)
    if len(bars) < first + _MIN_EVALUATION_BARS:
        return {
            "success": False,
            "error": (
                f"Only {len(bars)} complete bars are available. {request.strategy} needs "
                f"{rules.required_bars} bars to start and at least {_MIN_EVALUATION_BARS} to trade."
            ),
            "error_code": "insufficient_history",
            "bars_available": len(bars),
            "bars_required": rules.required_bars + _MIN_EVALUATION_BARS,
        }

    times, opens, closes = (bars[name].to_numpy(dtype=float) for name in ("time", "open", "close"))
    positions = rules.positions(bars["close"].astype(float))
    wanted = positions.clip(lower=0.0) if request.position_mode == "long_only" else positions
    costs = TradeCostModel(
        request.symbol,
        request.timeframe,
        bars,
        spread_bps=request.spread_bps,
        slippage_bps=request.slippage_bps,
        commission_bps_per_side=request.commission_bps_per_side,
        include_financing=request.include_financing,
        gateway=gateway,
    )
    try:
        trades = reversal_trades(
            wanted.to_numpy(dtype=float),
            opens,
            closes,
            start_signal_idx=first - 1,
            max_hold_bars=request.max_hold_bars,
        )
        held = [SimulatedTrade(1, first, len(bars) - 1, opens[first], closes[-1], "end_of_data", "close")]
        priced, buy_and_hold = costs.price(trades, held if opens[first] > 0 else [])
    except MissingFillPrice as exc:
        return {
            "success": False,
            "error": str(exc),
            "error_code": "missing_fill_price",
            "details": {"bar": exc.index, "field": exc.field},
        }
    except SpreadUnavailable as exc:
        return exc.payload

    equity = priced.equity_at_closes(closes, first)
    result = _describe(request, rules, costs, priced, buy_and_hold, bars, wanted, equity, first)
    warnings = [*bars.attrs.get("warnings", ()), *_history_warnings(request, rules, len(equity), warmup), *costs.warnings(priced)]
    if warnings:
        result["warnings"] = warnings
    if units := reported_units(result, PERFORMANCE_UNITS):
        result["units"] = units
    return result


def _describe(
    request: StrategyBacktestRequest,
    rules: StrategyRules,
    costs: TradeCostModel,
    priced: PricedTrades,
    buy_and_hold: PricedTrades,
    bars: pd.DataFrame,
    wanted: pd.Series,
    equity: np.ndarray,
    first: int,
) -> Dict[str, Any]:
    """The verdict first, then the figures of the whole test and of a typical trade."""
    times = bars["time"].to_numpy(dtype=float)
    detail = normalize_output_verbosity_detail(request.detail, default="compact")
    evidence = judge_trades(priced.net_returns)[0]
    metrics = performance_metrics(
        priced.net_returns, equity, request.timeframe, symbol=request.symbol, observed_times=times[first:],
    )
    figures: Dict[str, Any] = {
        "evidence": evidence,
        "summary": {
            "evaluation_start": _format_time_minimal(times[first]),
            "evaluation_end": _format_time_minimal(times[-1]),
            "bars_used": len(equity),
            "num_trades": len(priced.trades),
            "long_trades": sum(trade.direction > 0 for trade in priced.trades),
            "short_trades": sum(trade.direction < 0 for trade in priced.trades),
            "time_in_market_pct": round(100.0 * sum(trade.bars_held for trade in priced.trades) / len(equity), 2),
            "gross_return_pct": percent(np.prod(1.0 + priced.gross_returns) - 1.0),
            "net_return_pct": percent(equity[-1] - 1.0),
            "buy_and_hold_return_pct": percent(buy_and_hold.net_returns[0]) if buy_and_hold.trades else None,
        },
        "metrics": metrics,
    }
    if detail == "full":
        figures["summary"]["warmup_bars"] = first
        more = {
            **_details(request, priced, times, equity, first),
            "price_basis": symbol_candle_price_basis(costs.symbol_info),
            "bar_timestamp_basis": "open_time",
            "timezone": "UTC",
        }
    else:
        # How much to stake is a question for a rule that has proven itself.
        stakes = ("kelly_fraction", "half_kelly_fraction") if evidence["classification"] == "positive" else ()
        figures["metrics"] = {**compact_metrics(metrics), **{name: metrics[name] for name in stakes}}
        figures, more = round_figures(figures), {}
    return {
        "success": True,
        "symbol": request.symbol,
        "timeframe": request.timeframe,
        "strategy": request.strategy,
        "position_mode": request.position_mode,
        **{name: values for name, values in figures.items() if values},
        **({"cost_quality": costs.quality(priced)} if priced.trades else {}),
        "cost_model": costs.describe(priced),
        "parameters": _parameters(request, rules),
        "last_historical_signal": {
            "time": _format_time_minimal(times[-1]),
            "direction": _SIDES[int(np.nan_to_num(wanted.iloc[-1]))],
            "close": float(bars["close"].iloc[-1]),
            **_latest_indicators(rules, bars, costs.symbol_info),
        },
        **more,
        "usage": "research_only",
        "detail": detail,
    }


def _parameters(request: StrategyBacktestRequest, rules: StrategyRules) -> Dict[str, Any]:
    """The settings that had an effect. With a start, the number of bars has none."""
    period = {"start": request.start} if request.start else {"lookback": request.lookback}
    given = {**period, "end": request.end, **rules.parameters, "max_hold_bars": request.max_hold_bars}
    if request.max_hold_bars is not None:
        given["max_hold_reentry_policy"] = "fresh_signal_required"
    return {name: value for name, value in given.items() if value is not None}


def _latest_indicators(rules: StrategyRules, bars: pd.DataFrame, symbol_info: Any) -> Dict[str, float]:
    """Averages have one digit more than prices, because that is how close they are when they cross."""
    digits = finite_real(getattr(symbol_info, "digits", None))
    places = {"rsi": 1, "fast_ma": digits, "slow_ma": digits}
    return {
        name: value if places[name] is None else round(value, int(places[name]) + 1)
        for name, value in rules.latest(bars["close"].astype(float)).items()
    }


def _history_warnings(
    request: StrategyBacktestRequest, rules: StrategyRules, evaluated: int, warmup: int
) -> List[str]:
    if request.start is None and evaluated < request.lookback:
        return [f"Only {evaluated} of the {request.lookback} requested bars could be tested, because the broker has no earlier bars."]
    if request.start is not None and warmup < rules.required_bars:
        return [
            f"The first {rules.required_bars - warmup} bars of the period only start the indicators, "
            "because the broker has no earlier bars."
        ]
    return []


def _details(
    request: StrategyBacktestRequest, priced: PricedTrades, times: np.ndarray, equity: np.ndarray, first: int
) -> Dict[str, Any]:
    if not priced.trades:
        return {}
    exit_times = [
        bar_close_epoch(times[trade.exit_idx], request.timeframe) if trade.exit_at == "close" else times[trade.exit_idx]
        for trade in priced.trades
    ]
    account = np.cumprod(1.0 + priced.net_returns)
    return {
        "trades": [
            {
                "direction": _SIDES[trade.direction],
                "entry_time": _format_time_minimal(times[trade.entry_idx]),
                "exit_time": _format_time_minimal(exit_times[number]),
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "bars_held": trade.bars_held,
                "exit_reason": trade.exit_reason,
                "spread_cost_bps": round(float(priced.spread_bps[number]), 4),
                "financing_cost_bps": round(float(priced.financing_bps[number]), 4),
                "cost_bps": round(float(priced.cost_bps[number]), 4),
                "return_gross": float(priced.gross_returns[number]),
                "return_net": float(priced.net_returns[number]),
            }
            for number, trade in enumerate(priced.trades)
        ],
        "equity_curve": [
            {"time": _format_time_minimal(epoch), "equity": float(value)}
            for epoch, value in zip(exit_times, account)
        ],
        "drawdown_periods": drawdown_periods(times[first:], equity),
        "monthly_breakdown": monthly_results(
            times[first:], equity, [times[trade.exit_idx] for trade in priced.trades], priced.net_returns
        ),
        "trade_distribution": trade_distribution(priced.net_returns),
    }
