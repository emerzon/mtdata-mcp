"""Walk forward through completed bars with disjoint outcome windows."""

from typing import Any

import numpy as np
import pandas as pd

from ..utils.barriers import get_pip_size, get_tick_size, resolve_barrier_prices
from .barrier_metrics import probability_scores
from .barrier_sample import score_sample
from .common import fetch_history, resolve_forecast_symbol
from .requests import ForecastBarrierBacktestRequest


def volatility_regime(prices: np.ndarray) -> str:
    r = np.diff(np.log(prices))
    ratio = r[-min(20, len(r) // 2):].std() / max(r.std(), 1e-12)
    return "high" if ratio > 1.25 else "low" if ratio < 0.75 else "normal"


def observed_exit(
    future: np.ndarray, *, anchor: float, tp: float, sl: float, policy: str,
) -> tuple[str, float, bool, int]:
    """Resolve the first OHLC touch, respecting opening gaps before intrabar extremes."""
    long = tp > sl
    for step, (opening, high, low, _) in enumerate(future, 1):
        take = high >= tp if long else low <= tp
        stop = low <= sl if long else high >= sl
        if not (take or stop):
            continue
        if opening >= tp if long else opening <= tp:
            return "tp", tp, False, step
        if opening <= sl if long else opening >= sl:
            return "sl", opening, False, step
        if take and stop and policy == "neutral":
            return "tie", anchor, True, step
        if take and (not stop or policy == "tp_first"):
            return "tp", tp, bool(stop), step
        return "sl", sl, bool(take), step
    return "timeout", future[-1, 3], False, len(future)


def required_bars(request: ForecastBarrierBacktestRequest) -> int:
    return request.lookback + request.horizon + (request.steps - 1) * (request.spacing or request.horizon)


def walk_forward(request: ForecastBarrierBacktestRequest, frame: pd.DataFrame) -> list[dict[str, Any]]:
    need = required_bars(request)
    if len(frame) < need:
        raise ValueError(f"Backtest needs {need} completed bars; received {len(frame)}.")
    data = frame.iloc[-need:]
    times = data.get("time")
    if times is not None and (not times.is_monotonic_increasing or not times.is_unique or times.isna().any()):
        raise ValueError("History times must be strictly increasing.")
    fields = ["open", "high", "low", "close"]
    if not set(fields).issubset(data):
        raise ValueError("Backtest requires completed OHLC bars.")
    ohlc = data[fields].to_numpy(dtype=float)
    opening, high, low, close = ohlc.T
    if (not np.isfinite(ohlc).all() or (low <= 0).any() or (low > np.minimum(opening, close)).any()
            or (high < np.maximum(opening, close)).any()):
        raise ValueError("Invalid historical OHLC prices.")
    unit = request.barrier.unit
    # The live TP/SL tools snap even percentage and absolute levels to the
    # executable price increment. Use those same levels for forecasts and labels.
    tick = get_tick_size(request.symbol)
    pip = get_pip_size(request.symbol) if unit == "pips" else None
    rows = []
    for i in range(request.steps):
        end = request.lookback + i * (request.spacing or request.horizon)
        start = end - request.lookback
        train = close[start:end]
        anchor = float(train[-1])
        tp, sl = resolve_barrier_prices(
            price=anchor, direction=request.direction, tick_size=tick, pip_size=pip,
            **request.barrier.as_legacy_kwargs(),
        )
        if tp is None or sl is None:
            raise ValueError(f"Invalid levels at anchor {i + 1}; use distances valid across all anchors.")
        values = score_sample(
            train, times=times.iloc[start:end] if times is not None else None, method=request.method,
            params=request.params, symbol=request.symbol, timeframe=request.timeframe, anchor=anchor,
            tp=tp, sl=sl, horizon=request.horizon, seed=request.seed + i,
            n_sims=request.n_sims, same_bar_policy=request.same_bar_policy,
        )
        probs = {"tp": values["prob_tp_first"], "sl": values["prob_sl_first"], "timeout": values["prob_no_hit"]}
        if request.same_bar_policy == "neutral":
            probs["tie"] = values["prob_same_bar"]
        label, exit_price, ambiguous, held = observed_exit(
            ohlc[end:end + request.horizon], anchor=anchor, tp=tp, sl=sl, policy=request.same_bar_policy,
        )
        signed_pct = (100 if request.direction == "long" else -100) * (exit_price / anchor - 1)
        rows.append({
            "step": i + 1, "anchor_time": str(times.iloc[end - 1]) if times is not None else None,
            "anchor": anchor, "tp_price": tp, "sl_price": sl, "bars_held": held,
            "probabilities": probs, "regime": volatility_regime(train),
            "outcome": label, "ambiguous": ambiguous,
            "net_return_pct": float(signed_pct - request.cost_bps / 100),
            "predicted_ev_pct": values["gross_ev_pct"] - request.cost_bps / 100,
        })
    return rows


def run_barrier_backtest(request: ForecastBarrierBacktestRequest) -> dict[str, Any]:
    symbol, alias = resolve_forecast_symbol(request.symbol)
    request = request.model_copy(update={"symbol": symbol})
    frame = fetch_history(symbol, request.timeframe, required_bars(request), as_of=request.as_of,
                          start=request.start, end=request.end)
    rows = walk_forward(request, frame)
    neutral = request.same_bar_policy == "neutral"
    metrics = probability_scores(rows, bins=request.bins, neutral=neutral)
    metrics["predicted_ev_pct"] = float(np.mean([r["predicted_ev_pct"] for r in rows]))
    metrics["ev_bias_pct"] = metrics["predicted_ev_pct"] - metrics["realized_ev_pct"]
    regimes = {}
    for name in sorted({r["regime"] for r in rows}):
        scores = probability_scores([r for r in rows if r["regime"] == name], bins=request.bins, neutral=neutral)
        regimes[name] = {k: scores[k] for k in ("samples", "brier_score", "ece", "realized_ev_pct", "sample_status")}
    result = {
        "success": True, **request.model_dump(exclude_none=True), "spacing": request.spacing or request.horizon,
        "first_anchor": rows[0]["anchor_time"], "last_anchor": rows[-1]["anchor_time"],
        "validation": "non_overlapping_walk_forward", "outcome_basis": "historical_ohlc",
        "metrics": metrics, "regimes": regimes, "tradable": False,
    }
    if alias:
        result["requested_symbol"] = alias
    if request.detail == "full":
        result["forecasts"] = rows
    return result
