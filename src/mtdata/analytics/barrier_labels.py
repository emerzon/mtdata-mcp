"""Label past bars by what came after them: the target first, the stop first, or neither within the horizon.

Bars hold bid prices. So a long trade is bought at the close plus the spread and sold at bid prices, and a short one is
sold at the close and bought back at prices that are higher by the spread.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils.barriers import observed_exit
from ..utils.ohlcv import paired_returns
from ..utils.statistics import mean_confidence_interval

# Bars before the first entry from which the usual move is learned, and after how many of them one counts half. A short
# history does as well: with 50 returns 26% of the default labels are timeouts, with 200 or more 30%.
WARMUP = 300
_HALF_LIFE, _FEWEST_RETURNS = 100, 50
# Default distance of both levels in usual moves over the horizon. It leaves 30% of the labels without a decision (18 to
# 42%) in 14 markets on M15, H1 and D1, in the half of the bars that it was chosen on and in the other one.
DEFAULT_DISTANCE = 0.75

Levels = Callable[[int, float], Tuple[Optional[float], Optional[float]]]


def usual_moves(closes: np.ndarray, horizon: int) -> np.ndarray:
    """How far the price usually moves in so many bars, as a fraction of it, by what was known at each close."""
    squares = pd.Series(paired_returns(closes, np.r_[np.nan, closes[:-1]], log=True)) ** 2
    average = squares.ewm(halflife=_HALF_LIFE, min_periods=_FEWEST_RETURNS).mean()
    return np.sqrt(average.to_numpy() * horizon)


def label_bars(
    bars: pd.DataFrame, entries: Iterable[int], levels: Levels, *, horizon: int, long: bool, spreads: np.ndarray,
    policy: str = "sl_first", on_close: bool = False,
) -> pd.DataFrame:
    """Trade every entry until a level is reached or the horizon ends.

    ``levels(bar, entry_price)`` gives the target and the stop. Entries whose price leaves no room between them, as with
    a stop that is closer than the spread, have no row. ``spreads`` are in units of the price.
    """
    side = 1 if long else -1
    prices = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    closes = prices[:, 3]
    if on_close:
        prices = np.column_stack([np.full(len(closes), np.nan), closes, closes, closes])
    if not long:
        prices = prices + spreads[:, None]
    rows: List[Dict[str, Any]] = []
    for bar in entries:
        entry = closes[bar] + (spreads[bar] if long else 0.0)
        start = closes[bar] if long else closes[bar] + spreads[bar]  # What it would cost to close at once.
        target, stop = levels(bar, entry)
        if target is None or stop is None or not min(target, stop) < start < max(target, stop):
            continue
        future = prices[bar + 1:bar + 1 + horizon]
        outcome, exit_price, _, held = observed_exit(future, anchor=start, tp=target, sl=stop, policy=policy)
        _, high, low, close = future[held - 1]
        if on_close:
            exit_price = close
        rows.append({
            "bar": bar, "entry_price": entry, "tp_price": target, "sl_price": stop,
            "label": {"tp": 1, "sl": -1}.get(outcome, 0), "outcome": outcome, "holding_bars": held,
            "same_bar": bool(low <= min(target, stop) and high >= max(target, stop)),
            "result_pct": 100.0 * side * (exit_price / entry - 1.0),
        })
    return pd.DataFrame(rows)


def _without_direction(labels: pd.DataFrame, bars: pd.DataFrame, *, long: bool, **settings: Any) -> Tuple[float, float]:
    """How often the target would come first, and what the average trade would bring, if the market had no direction.

    Then the opposite trade with the same distances would do as well. So these are averages of both on the same bars. A
    formula for constant volatility expects targets in 43% for the default levels, where real markets have 32 to 39%. The
    trades cost more than the spread: stops that a price jump skips, and bars that touch both levels.
    """
    distances = zip(labels["tp_price"] / labels["entry_price"], labels["sl_price"] / labels["entry_price"])
    of_bar = dict(zip(labels["bar"], distances))

    def mirrored(bar: int, entry: float) -> Tuple[float, float]:
        target, stop = of_bar[bar]
        return entry / target, entry / stop

    opposite = label_bars(bars, labels["bar"], mirrored, long=not long, **settings)
    sides = [side for side in (labels, opposite) if len(side)]
    return (
        float(np.mean([(side["outcome"] == "tp").mean() for side in sides])),
        float(np.mean([side["result_pct"].mean() for side in sides])),
    )


def _range(values: pd.Series, horizon: int) -> Optional[List[float]]:
    """95% range of an average, or None for too few values.

    Labels of neighbouring bars share most of their future, but blocks that are three horizons long hardly any. So the
    averages of these blocks are separate evidence. In 1,480 random markets with 40 to 2,000 labels, such a range missed
    the truth in 5%, and one with Newey-West errors in 13%.
    """
    blocks = len(values) // (3 * horizon)
    if blocks < 3:
        return None
    averages = [block.mean() for block in np.array_split(values.to_numpy(dtype=float), blocks)]
    return list(mean_confidence_interval(np.array(averages)))


def summarize_labels(
    labels: pd.DataFrame, bars: pd.DataFrame, moves: np.ndarray, *, horizon: int, spreads: np.ndarray, **settings: Any,
) -> Dict[str, Any]:
    """Count the outcomes of ``label_bars``, say what they brought on average, and what a market without direction does."""
    counts = labels["outcome"].value_counts()
    hits = (labels["outcome"] == "tp").astype(float)
    entries, usual = labels["entry_price"], moves[labels["bar"]]
    held = float(labels["holding_bars"].median())
    rates = _range(hits, horizon)
    usual_rate, usual_result = _without_direction(labels, bars, horizon=horizon, spreads=spreads, **settings)
    return {
        "labels": len(labels),
        # Labels that share their future are no separate evidence.
        "independent_outcomes": max(1, int(len(labels) / held)),
        "counts": {
            name: int(counts.get(name, 0)) for name in ("tp", "sl", "timeout", "tie") if name != "tie" or name in counts
        },
        "tp_rate": float(hits.mean()),
        "tp_rate_range": rates and np.clip(rates, 0, 1).tolist(),
        "tp_rate_without_direction": usual_rate,
        "avg_result_pct": float(labels["result_pct"].mean()),
        "avg_result_range_pct": _range(labels["result_pct"], horizon),
        "avg_result_without_direction_pct": usual_result,
        "median_holding_bars": held,
        "avg_take_profit_pct": float((100 * (labels["tp_price"] / entries - 1).abs()).mean()),
        "avg_stop_loss_pct": float((100 * (labels["sl_price"] / entries - 1).abs()).mean()),
        "avg_spread_pct": float((100 * spreads[labels["bar"]] / entries).mean()),
        "usual_move_pct": float(100 * np.nanmean(usual)) if np.isfinite(usual).any() else None,
    }
