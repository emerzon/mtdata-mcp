"""Performance figures of a series of closed trades."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from ..forecast.common import annualization_context
from ..utils.coercion import coerce_finite_float
from ..utils.statistics import mean_confidence_interval
from ..utils.time import _format_time_minimal

# Yearly figures from fewer trades or a shorter period would be guesses.
MIN_ANNUALIZATION_TRADES = 30
MIN_ANNUALIZATION_YEARS = 0.25
BREAKEVEN_RETURN = 1e-12
LARGEST_LOSS = -0.999

PERFORMANCE_UNITS = {
    "returns": "return_fraction",
    "cumulative_return": "return_fraction",
    "cumulative_return_pct": "percent",
    "gross_return": "return_fraction",
    "gross_return_pct": "percent",
    "net_return": "return_fraction",
    "net_return_pct": "percent",
    "buy_and_hold_return_pct": "percent",
    "time_in_market_pct": "percent",
    "avg_return": "return_fraction",
    "avg_return_pct": "percent",
    "avg_return_per_trade": "return_fraction",
    "avg_return_per_trade_pct": "percent",
    "confidence_interval_95_pct": "percent",
    "avg_win_return": "return_fraction",
    "avg_win_return_pct": "percent",
    "avg_loss_return": "return_fraction",
    "avg_loss_return_pct": "percent",
    "avg_loss_magnitude": "absolute_return_fraction",
    "avg_loss_magnitude_pct": "percent",
    "avg_win_loss_ratio": "ratio",
    "max_drawdown": "return_fraction",
    "max_drawdown_pct": "percent",
    "drawdown_pct": "percent",
    "annual_return": "return_fraction",
    "annual_return_pct": "percent",
    "win_rate": "fraction",
    "win_rate_pct": "percent",
    "kelly_fraction": "share_of_account_risked_per_average_loss",
    "half_kelly_fraction": "share_of_account_risked_per_average_loss",
    "slippage_bps": "basis_points",
    "slippage_bps_per_side": "basis_points",
    "spread_bps": "basis_points",
    "spread_bps_round_trip": "basis_points",
    "spread_cost_bps": "basis_points",
    "commission_bps_per_side": "basis_points",
    "financing_bps_per_night": "basis_points",
    "financing_bps_per_trade": "basis_points",
    "financing_cost_bps": "basis_points",
    "round_trip_cost_bps": "basis_points",
    "cost_bps": "basis_points",
    "trades_observed": "count",
    "winning_trades": "count",
    "losing_trades": "count",
    "breakeven_trades": "count",
}

# Too uncertain to show in a compact answer below the minimum number of trades.
_LOW_SAMPLE_METRICS = (
    "avg_return_per_trade",
    "avg_return_per_trade_pct",
    "win_rate",
    "win_rate_pct",
    "avg_win_return",
    "avg_win_return_pct",
    "avg_loss_return",
    "avg_loss_return_pct",
    "avg_loss_magnitude",
    "avg_loss_magnitude_pct",
    "avg_win_loss_ratio",
    "kelly_fraction",
    "half_kelly_fraction",
    "max_drawdown",
    "max_drawdown_pct",
    "calmar_ratio",
    "annual_return",
    "annual_return_pct",
    "trades_per_year",
    "winning_trades",
    "losing_trades",
    "breakeven_trades",
)


def percent(value: Any) -> Optional[float]:
    """Turn a return fraction into percent for display."""
    number = coerce_finite_float(value)
    return None if number is None else round(number * 100.0, 6)


def trade_outcome(value: Any) -> Literal["winning", "losing", "breakeven"]:
    result = coerce_finite_float(value) or 0.0
    if abs(result) <= BREAKEVEN_RETURN:
        return "breakeven"
    return "winning" if result > 0 else "losing"


def performance_metrics(
    returns: Sequence[Optional[float]],
    timeframe: str,
    horizon: int,
    slippage_bps: float,
    trade_spacing_bars: Optional[int] = None,
    symbol: Optional[str] = None,
    observed_times: Any = None,
    evaluation_bars: Optional[int] = None,
    spread_bps: Optional[float] = None,
    commission_bps_per_side: Optional[float] = None,
    equity: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Summarize the returns of trades that each use the whole account.

    ``equity`` is the account value at every bar's close, starting from 1. With
    it, drawdowns include the losses of trades that were still open, and the
    Sharpe and Sortino ratios measure the ups and downs between closes. Without
    it both only see the account after each closed trade.
    """
    results = np.array([value for value in returns if value is not None], dtype=float)
    results = np.maximum(results[np.isfinite(results)], LARGEST_LOSS)
    count = len(results)
    wins, losses = results[results > 0], results[results < 0]

    bars_per_year, annualization_basis = annualization_context(timeframe, symbol, observed_times=observed_times)
    known_calendar = math.isfinite(bars_per_year) and bars_per_year > 0
    years = evaluation_bars / bars_per_year if evaluation_bars and known_calendar else None
    cadence = max(1, int(horizon if trade_spacing_bars is None else trade_spacing_bars))
    trades_per_year = count / years if years else bars_per_year / cadence if known_calendar else math.nan
    traded_years = years or (count / trades_per_year if trades_per_year > 0 else math.nan)

    curve = np.concatenate(([1.0], np.cumprod(1.0 + results) if equity is None else equity))
    steps, steps_per_year = (
        (results, trades_per_year) if equity is None else (curve[1:] / curve[:-1] - 1.0, bars_per_year)
    )
    enough = count >= MIN_ANNUALIZATION_TRADES
    max_drawdown = float(1.0 - (curve / np.maximum.accumulate(curve)).min())
    annual_return = (
        _finite(curve[-1] ** (1.0 / traded_years) - 1.0) if enough and traded_years >= MIN_ANNUALIZATION_YEARS else None
    )

    avg_win, avg_loss = _mean(wins), _mean(losses)
    ratio = kelly = None
    if avg_win is not None and avg_loss is not None:
        ratio = avg_win / -avg_loss
        # Trades that end where they started change nothing at any stake.
        kelly = (len(wins) - len(losses) / ratio) / (len(wins) + len(losses))
    win_rate = len(wins) / count if count else 0.0

    metrics: Dict[str, Any] = {
        "cumulative_return": float(curve[-1] - 1.0),
        "avg_return_per_trade": float(results.mean()) if count else 0.0,
        "win_rate": round(win_rate, 4),
        "win_rate_pct": round(win_rate * 100.0, 4),
        "avg_win_return": avg_win,
        "avg_loss_return": avg_loss,
        "avg_loss_magnitude": None if avg_loss is None else -avg_loss,
        "avg_win_loss_ratio": ratio,
        "kelly_fraction": kelly,
        "half_kelly_fraction": None if kelly is None else kelly / 2.0,
        "sharpe_ratio": _annual_ratio(steps, np.std(steps, ddof=1), steps_per_year) if enough else None,
        "sortino_ratio": (
            _annual_ratio(steps, np.sqrt(np.mean(np.minimum(steps, 0.0) ** 2)), steps_per_year) if enough else None
        ),
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else None,
        "max_drawdown": max_drawdown,
        "calmar_ratio": annual_return / max_drawdown if annual_return is not None and max_drawdown > 0 else None,
        "annual_return": annual_return,
        "trades_per_year": trades_per_year,
        "bars_per_year": bars_per_year,
        "annualization_basis": annualization_basis,
        "annualization_method": "evaluation_duration" if years else "trade_cadence",
        "evaluation_bars": evaluation_bars,
        "evaluation_years": years,
        "trades_observed": count,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "breakeven_trades": count - len(wins) - len(losses),
        "slippage_bps": float(slippage_bps),
    }
    if spread_bps is not None:
        metrics["spread_bps"] = float(spread_bps)
    if commission_bps_per_side is not None:
        metrics["commission_bps_per_side"] = float(commission_bps_per_side)
    for key in (
        "cumulative_return",
        "avg_return_per_trade",
        "avg_win_return",
        "avg_loss_return",
        "avg_loss_magnitude",
        "max_drawdown",
        "annual_return",
    ):
        if metrics[key] is not None:
            metrics[f"{key}_pct"] = percent(metrics[key])
    if not enough:
        metrics["metrics_reliability"] = "low" if count else "empty"
        metrics["metrics_reliability_reason"] = "low_sample" if count else "no_valid_trades"
        metrics["sample_notice"] = {
            "code": "annualization_suppressed_low_sample" if count else "no_valid_trades",
            "trades_observed": count,
            "minimum_trades": MIN_ANNUALIZATION_TRADES,
        }
    if 0 < count < MIN_ANNUALIZATION_TRADES:
        metrics["sample_warning"] = (
            f"Only {count} trades. Annualized risk metrics "
            f"(Sharpe/Calmar/annual_return) are suppressed below {MIN_ANNUALIZATION_TRADES} trades."
        )
        metrics["min_trades_for_annualization"] = float(MIN_ANNUALIZATION_TRADES)
    return metrics


def _finite(value: Any) -> Optional[float]:
    return coerce_finite_float(value)


def _mean(values: np.ndarray) -> Optional[float]:
    return float(values.mean()) if len(values) else None


def _annual_ratio(steps: np.ndarray, spread: float, steps_per_year: float) -> Optional[float]:
    if not spread > 1e-12 or not steps_per_year > 0:
        return None
    return _finite(steps.mean() / spread * math.sqrt(steps_per_year))


def compact_metrics(metrics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Drop the figures that too few trades cannot support."""
    if not isinstance(metrics, dict):
        return {}
    out = dict(metrics)
    sample_warning = out.pop("sample_warning", None)
    notice = out.get("sample_notice")
    if sample_warning and not isinstance(notice, dict):
        notice = out["sample_notice"] = {
            "code": "annualization_suppressed_low_sample",
            "trades_observed": out.get("trades_observed"),
            "minimum_trades": out.get("min_trades_for_annualization"),
        }
    if isinstance(notice, dict) and notice.get("code") == "annualization_suppressed_low_sample":
        out["metrics_reliability"] = "low"
        out["metrics_reliability_reason"] = "low_sample"
        for key in _LOW_SAMPLE_METRICS:
            out.pop(key, None)
    return out


def mean_return_evidence(returns: np.ndarray) -> Dict[str, Any]:
    """Judge whether the average result per trade could be chance."""
    interval = mean_confidence_interval(returns)
    if interval is None:
        return {"classification": "inconclusive", "explanation": "At least two trades are needed to judge the result."}
    low, high = interval
    if high < 0:
        classification = "negative"
        explanation = "The average trade lost more than chance explains."
    elif low <= 0:
        classification = "inconclusive"
        explanation = "The average result per trade is within what chance alone produces."
    elif len(returns) < MIN_ANNUALIZATION_TRADES:
        classification = "inconclusive"
        explanation = f"Fewer than {MIN_ANNUALIZATION_TRADES} trades are too few to call a profit real."
    else:
        classification = "positive"
        explanation = "The average trade gained more than chance explains. Past results can still fail to repeat."
    return {
        "classification": classification,
        "avg_return_per_trade_pct": percent(returns.mean()),
        "confidence_interval_95_pct": [percent(low), percent(high)],
        "explanation": explanation,
    }


def drawdown_periods(times: np.ndarray, equity: np.ndarray, *, limit: int = 10) -> List[Dict[str, Any]]:
    """The deepest stretches below an earlier account high, deepest first."""
    curve = np.concatenate(([1.0], equity))
    peaks = np.maximum.accumulate(curve)
    depth = 1.0 - curve / peaks
    below = depth > BREAKEVEN_RETURN
    edges = np.flatnonzero(np.diff(np.concatenate(([False], below, [False]))))
    periods = []
    for start, end in zip(edges[::2], edges[1::2]):
        recovered = end < len(curve)
        periods.append({
            "start": _format_time_minimal(float(times[max(start - 2, 0)])),
            "lowest": _format_time_minimal(float(times[start + int(depth[start:end].argmax()) - 1])),
            "end": _format_time_minimal(float(times[(end if recovered else end - 1) - 1])),
            "drawdown_pct": percent(depth[start:end].max()),
            "bars": int(end - start),
            "recovered": bool(recovered),
        })
    return sorted(periods, key=lambda period: -period["drawdown_pct"])[:limit]


def monthly_results(
    times: np.ndarray, equity: np.ndarray, exit_times: Sequence[float], returns: np.ndarray
) -> List[Dict[str, Any]]:
    """Change of the account in each calendar month (UTC) and the trades closed in it."""
    month_ends = pd.Series(equity).groupby(_months(times)).last()
    changes = month_ends / month_ends.shift(1, fill_value=1.0) - 1.0
    outcomes = pd.crosstab(_months(exit_times), np.array([trade_outcome(value) for value in returns], dtype=object))
    outcomes = outcomes.reindex(index=changes.index, columns=["winning", "losing", "breakeven"], fill_value=0)
    return [
        {
            "month": month,
            "return_pct": percent(changes[month]),
            "trades": int(closed.sum()),
            "winning": int(closed["winning"]),
            "losing": int(closed["losing"]),
        }
        for month, closed in outcomes.iterrows()
    ]


def _months(epochs: Sequence[float]) -> np.ndarray:
    return pd.to_datetime(np.asarray(epochs, dtype=float), unit="s").strftime("%Y-%m").to_numpy()


def trade_distribution(returns: np.ndarray) -> Dict[str, Any]:
    """Count and size of winning, losing and flat trades."""
    outcomes = np.array([trade_outcome(value) for value in returns], dtype=object)
    rows: Dict[str, Any] = {}
    for outcome in ("winning", "losing", "breakeven"):
        values = returns[outcomes == outcome]
        if not len(values):
            continue
        rows[outcome] = {"count": len(values)}
        if outcome != "breakeven":
            rows[outcome].update(
                avg_return=float(values.mean()), max=float(values.max()), min=float(values.min())
            )
    return rows


def reported_units(result: Dict[str, Any], units: Dict[str, str]) -> Dict[str, str]:
    """Keep the units of the fields that occur anywhere in a result."""
    present = {"returns"}

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                present.add(str(key))
                collect(nested)
        elif isinstance(value, list):
            for nested in value:
                collect(nested)

    collect({key: value for key, value in result.items() if key != "units"})
    return {key: unit for key, unit in units.items() if key in present}
