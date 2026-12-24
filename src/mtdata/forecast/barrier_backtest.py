"""Walk forward through completed bars with disjoint outcome windows."""

from typing import Any, Optional

import numpy as np
import pandas as pd

from ..analytics.trade_costs import SpreadUnavailable, TradeCostModel
from ..utils.barriers import (
    get_pip_size,
    get_tick_size,
    observed_exit,
    resolve_barrier_prices,
)
from ..utils.coercion import round_significant
from ..utils.strategy_execution import SimulatedTrade
from ..utils.time import format_epoch_utc
from .barrier_calibration import BarHistory, bars_to_load
from .barrier_constants import EXACT_METHOD
from .barrier_metrics import probability_scores
from .barrier_model import learn
from .common import fetch_history, resolve_forecast_symbol
from .requests import ForecastBarrierBacktestRequest


def volatility_regime(prices: np.ndarray) -> str:
    r = np.diff(np.log(prices))
    ratio = r[-min(20, len(r) // 2):].std() / max(r.std(), 1e-12)
    return "high" if ratio > 1.25 else "low" if ratio < 0.75 else "normal"


def _training_bars(request: ForecastBarrierBacktestRequest) -> int:
    """Bars before each test point, by default as many as a live request uses."""
    return request.lookback or bars_to_load(request.timeframe)


def required_bars(request: ForecastBarrierBacktestRequest) -> int:
    return _training_bars(request) + request.horizon + (request.steps - 1) * (request.spacing or request.horizon)


def _checked_bars(request: ForecastBarrierBacktestRequest, frame: pd.DataFrame) -> pd.DataFrame:
    need = required_bars(request)
    if len(frame) < need:
        raise ValueError(
            f"Backtest needs {need} completed bars; received {len(frame)}. Use fewer steps or a shorter lookback."
        )
    data = frame.iloc[-need:].reset_index(drop=True)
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
    return data


def _entry_bars(request: ForecastBarrierBacktestRequest) -> list[int]:
    """First bar after every test point."""
    spacing = request.spacing or request.horizon
    return [_training_bars(request) + step * spacing for step in range(request.steps)]


def walk_forward(
    request: ForecastBarrierBacktestRequest, frame: pd.DataFrame, *, spreads: Optional[np.ndarray] = None,
    fees: float = 0.0,
) -> list[dict[str, Any]]:
    """Forecast one TP/SL pair at past closes and compare with the bars that followed.

    Bars hold bid prices. A long trade buys at the ask, one of the ``spreads`` above the
    close, and is closed at the bid. A short trade sells at the bid and is closed at the
    ask. ``spreads`` and ``fees`` for the round trip are fractions of the price.
    """
    data = _checked_bars(request, frame)
    ohlc = data[["open", "high", "low", "close"]].to_numpy(dtype=float)
    history = BarHistory.from_frame(data, request.symbol, request.timeframe)
    training = _training_bars(request)
    long = request.direction == "long"
    # The live TP/SL tools snap even percentage and absolute levels to the
    # executable price increment. Use those same levels for forecasts and labels.
    tick = get_tick_size(request.symbol)
    pip = get_pip_size(request.symbol) if request.barrier.unit == "pips" else None
    rows = []
    for i, end in enumerate(_entry_bars(request)):
        spread = 0.0 if spreads is None else float(spreads[i])
        bid = float(history.closes[end - 1])
        entry, closing = (bid * (1 + spread), bid) if long else (bid, bid * (1 + spread))
        tp, sl = resolve_barrier_prices(
            price=entry, direction=request.direction, tick_size=tick, pip_size=pip,
            **request.barrier.as_legacy_kwargs(),
        )
        if tp is None or not min(tp, sl) < closing < max(tp, sl):
            raise ValueError(f"Invalid levels at test point {i + 1}; use distances valid at every point.")
        seen = history.part(end - training, end)
        model = learn(request.method, request.params, seen, request.horizon, n_sims=request.n_sims, seed=request.seed + i)
        outcome = model.score(tp, sl, anchor=closing, entry=entry, cost=fees)
        odds = {"tp": outcome.prob_tp[0], "sl": outcome.prob_sl[0], "timeout": outcome.prob_open[0]}
        if not model.exact:
            # An outcome that no path reached is rare, not impossible. Count half a path for it.
            odds = {name: (share * request.n_sims + 0.5) / (request.n_sims + 1.5) for name, share in odds.items()}
        future = ohlc[end:end + request.horizon] * (1 if long else 1 + spread)
        label, exit_price, ambiguous, held = observed_exit(
            future, anchor=closing, tp=tp, sl=sl, policy=request.same_bar_policy,
        )
        rows.append({
            "step": i + 1,
            "anchor_time": format_epoch_utc(data["time"].iloc[end - 1]) if "time" in data else None,
            "entry_price": entry, "tp_price": tp, "sl_price": sl, "bars_held": held,
            "probabilities": {name: float(share) for name, share in odds.items()},
            "regime": volatility_regime(seen.model_closes),
            "outcome": label, "ambiguous": ambiguous, "spread_bps": 10_000 * spread,
            "net_return_pct": float(100 * ((1 if long else -1) * (exit_price / entry - 1) - fees)),
            "predicted_ev_pct": 100 * float(outcome.ev[0]),
        })
    return rows


def _known_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Test points whose bars show which level came first."""
    known = [row for row in rows if row["outcome"] != "tie"]
    if not known:
        raise ValueError("Every trade reached both levels in one bar. Use wider levels or shorter bars.")
    return known


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return round_significant(value, 4) if isinstance(value, float) else value


def run_barrier_backtest(request: ForecastBarrierBacktestRequest) -> dict[str, Any]:
    symbol, alias = resolve_forecast_symbol(request.symbol)
    request = request.model_copy(update={"symbol": symbol})
    frame = fetch_history(symbol, request.timeframe, required_bars(request), as_of=request.as_of,
                          start=request.start, end=request.end)
    bars = _checked_bars(request, frame)
    costs = TradeCostModel(
        symbol, request.timeframe, bars, spread_bps=request.spread_bps, slippage_bps=request.slippage_bps,
        commission_bps_per_side=request.commission_bps_per_side, include_financing=False,
    )
    # Both directions need the spread at the entry, which is what a long trade pays.
    entries = [
        SimulatedTrade(1, bar, bar, float(bars["open"][bar]), float(bars["close"][bar]), "horizon", "close")
        for bar in _entry_bars(request)
    ]
    try:
        priced = costs.price(entries)[0]
    except SpreadUnavailable as exc:
        return exc.payload
    rows = walk_forward(request, bars, spreads=priced.spread_bps / 10_000, fees=priced.fixed_bps / 10_000)
    scored = _known_order(rows)
    metrics = probability_scores(scored, bins=request.bins)
    metrics["predicted_ev_pct"] = float(np.mean([r["predicted_ev_pct"] for r in scored]))
    metrics["ev_bias_pct"] = metrics["predicted_ev_pct"] - metrics["realized_ev_pct"]
    if len(scored) < len(rows):
        metrics["left_out_unknown_order"] = len(rows) - len(scored)
    regimes = {}
    for name in sorted({r["regime"] for r in scored}):
        scores = probability_scores([r for r in scored if r["regime"] == name], bins=request.bins)
        regimes[name] = {k: scores[k] for k in ("samples", "brier_score", "ece", "realized_ev_pct", "sample_status")}
    unused = {"n_sims", "seed"} if request.method == EXACT_METHOD else set()
    settings = request.model_dump(
        exclude_none=True, exclude={"spread_bps", "slippage_bps", "commission_bps_per_side"} | unused,
    )
    result = {
        "success": True, **settings, "spacing": request.spacing or request.horizon,
        "lookback": _training_bars(request),
        "first_anchor": rows[0]["anchor_time"], "last_anchor": rows[-1]["anchor_time"],
        "validation": "non_overlapping_walk_forward", "outcome_basis": "historical_ohlc",
        "metrics": _rounded(metrics), "regimes": _rounded(regimes), "trading_costs": costs.describe(priced),
    }
    warnings = [*(frame.attrs.get("warnings") or []), *costs.warnings(priced)]
    if warnings:
        result["warnings"] = warnings
    if alias:
        result["requested_symbol"] = alias
    if request.detail == "full":
        result["forecasts"] = rows
    return result
