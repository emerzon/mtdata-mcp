"""Performance figures of a series of closed trades, and whether they prove anything."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from ..forecast.common import annualization_context
from ..utils.coercion import coerce_finite_float
from ..utils.statistics import MeanTest, holm_adjusted, lopsided_mean_test
from ..utils.time import _format_time_minimal

# Verdicts and yearly figures from fewer trades or a shorter period would be guesses.
MIN_TRADES = 30
MIN_YEARS = 0.25
# With a close target and a far stop, a worthless rule often wins every time: 30 times in a row in 23% of cases if the
# stop is 20 times as far. To any test, such a gain looks certain.
MIN_OPPOSITE_TRADES = 5
# Chance of a false alarm, for profits and for losses.
SIGNIFICANCE = 0.025
BREAKEVEN_RETURN = 1e-12

# Names with _pct or _bps say it themselves.
PERFORMANCE_UNITS = {
    "return_gross": "return_fraction",
    "return_net": "return_fraction",
    "trade_return_gross": "return_fraction",
    "trade_return": "return_fraction",
    "expected_return": "return_fraction",
    "kelly_fraction": "share_of_account_risked_per_average_loss",
    "half_kelly_fraction": "share_of_account_risked_per_average_loss",
}

_COMPACT_METRICS = (
    "max_drawdown_pct", "win_rate_pct", "avg_win_return_pct", "avg_loss_return_pct", "profit_factor", "annual_return_pct",
    "sharpe_ratio", "sortino_ratio", "calmar_ratio", "trades_per_year",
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
    returns: np.ndarray, equity: np.ndarray, timeframe: str, *, symbol: Optional[str] = None, observed_times: Any = None,
) -> Dict[str, Any]:
    """Summarize the returns of trades that each use the whole account.

    ``equity`` is the account value at every bar's close, starting from 1. So drawdowns include the losses of trades
    that were still open, and the Sharpe and Sortino ratios measure the ups and downs between closes.
    """
    count, wins, losses = len(returns), returns[returns > 0], returns[returns < 0]
    bars_per_year, annualization_basis = annualization_context(timeframe, symbol, observed_times=observed_times)
    years = len(equity) / bars_per_year if math.isfinite(bars_per_year) and bars_per_year > 0 else None
    curve = np.concatenate(([1.0], equity))
    changes = curve[1:] / curve[:-1] - 1.0
    max_drawdown = float(1.0 - (curve / np.maximum.accumulate(curve)).min())
    annual_return = sharpe = sortino = None
    if years and count >= MIN_TRADES:
        annual_return = float(curve[-1] ** (1.0 / years) - 1.0) if years >= MIN_YEARS else None
        sharpe = _annual_ratio(changes, np.std(changes, ddof=1), bars_per_year)
        sortino = _annual_ratio(changes, np.sqrt(np.mean(np.minimum(changes, 0.0) ** 2)), bars_per_year)

    avg_win, avg_loss = (float(part.mean()) if len(part) else None for part in (wins, losses))
    ratio = kelly = None
    if avg_win is not None and avg_loss is not None:
        ratio = avg_win / -avg_loss
        # Trades that end where they started change nothing at any stake.
        kelly = (len(wins) - len(losses) / ratio) / (len(wins) + len(losses))
    return {
        "cumulative_return_pct": percent(curve[-1] - 1.0),
        "avg_return_per_trade_pct": percent(returns.mean()) if count else None,
        "max_drawdown_pct": percent(max_drawdown),
        "win_rate_pct": percent(len(wins) / count) if count else None,
        "avg_win_return_pct": percent(avg_win),
        "avg_loss_return_pct": percent(avg_loss),
        "avg_win_loss_ratio": ratio,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else None,
        "kelly_fraction": kelly,
        "half_kelly_fraction": None if kelly is None else kelly / 2.0,
        "annual_return_pct": percent(annual_return),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": annual_return / max_drawdown if annual_return is not None and max_drawdown > 0 else None,
        "trades_per_year": count / years if years else None,
        "bars_per_year": bars_per_year,
        "annualization_basis": annualization_basis,
        "evaluation_bars": len(equity),
        "evaluation_years": years,
        "trades_observed": count,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "breakeven_trades": count - len(wins) - len(losses),
    }


def _annual_ratio(changes: np.ndarray, spread: float, bars_per_year: float) -> Optional[float]:
    return coerce_finite_float(changes.mean() / spread * math.sqrt(bars_per_year)) if spread > 1e-12 else None


def compact_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """The figures that matter most, or none if too few trades support them."""
    if metrics["trades_observed"] < MIN_TRADES:
        return {}
    return {name: metrics[name] for name in _COMPACT_METRICS if metrics[name] is not None}


def judge_trades(*results: np.ndarray, alpha: float = SIGNIFICANCE) -> List[Dict[str, Any]]:
    """Say for each rule whether its average trade could be chance, given how many rules were tried."""
    tests = [lopsided_mean_test(returns) if len(returns) >= MIN_TRADES else None for returns in results]
    found = [test for test in tests if test is not None]
    chances = zip(
        holm_adjusted([1.0 - test.chance_above_zero for test in found]),
        holm_adjusted([test.chance_above_zero for test in found]),
        strict=True,
    )
    return [
        _evidence(returns, test, *(next(chances) if test else (None, None)), alpha=alpha, rules=len(found))
        for returns, test in zip(results, tests, strict=True)
    ]


def _evidence(
    returns: np.ndarray, test: Optional[MeanTest], gain_by_luck: Optional[float], loss_by_luck: Optional[float],
    *, alpha: float, rules: int,
) -> Dict[str, Any]:
    """The verdict on one rule. The chances of luck are None for too few trades, or if all of them ended alike."""
    count, gained = len(returns), len(returns) > 0 and returns.mean() > 0
    others, went = (int((returns < 0).sum()), "lost") if gained else (int((returns > 0).sum()), "made")
    luck = gain_by_luck if gained else loss_by_luck
    classification = "inconclusive"
    if not count:
        explanation = "The rule made no trades in this period."
    elif count < MIN_TRADES:
        explanation = (
            f"Only {count} trade{'s' if count > 1 else ''}. At least {MIN_TRADES} are needed to tell skill from luck, "
            "so test more bars."
        )
    elif luck is not None and luck > alpha:
        explanation = "The average result per trade is within what chance alone produces"
        obvious = test is not None and min(test.chance_above_zero, 1.0 - test.chance_above_zero) <= alpha
        explanation += f" in one of {rules} rules." if obvious else "."
    elif others < MIN_OPPOSITE_TRADES:
        test = None  # Its interval and p-value would look certain.
        explanation = (
            f"{f'Only {others}' if others else 'None'} of {count} trades {went} money. At least {MIN_OPPOSITE_TRADES} are "
            "needed to judge the rule, because a few more could change the result."
        )
    elif gained:
        classification = "positive"
        explanation = "The average trade gained more than chance explains. Past results can still fail to repeat."
    else:
        classification = "negative"
        explanation = "The average trade lost more than chance explains."
    evidence: Dict[str, Any] = {"classification": classification, "explanation": explanation}
    if count:
        evidence["avg_return_per_trade_pct"] = percent(returns.mean())
    if test is not None:
        evidence["confidence_interval_95_pct"] = [percent(test.low), percent(test.high)]
        if classification != "negative":  # It would be close to 1, which looks like no evidence at all.
            evidence["p_value"] = round(float(gain_by_luck), 4)
    return evidence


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
                avg_return_pct=percent(values.mean()), max_return_pct=percent(values.max()), min_return_pct=percent(values.min()),
            )
    return rows


def reported_units(result: Dict[str, Any], units: Dict[str, str]) -> Dict[str, str]:
    """Keep the units of the fields that occur anywhere in a result."""
    present = set()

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
