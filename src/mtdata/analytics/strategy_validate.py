"""Check whether fixed trading rules earned more than chance after real costs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mtdata.analytics.requests import StrategyCandidate, StrategyValidateRequest

from ..utils.barriers import (
    normalize_same_bar_policy,
    observed_exit,
    opening_barrier_order,
)
from ..utils.coercion import round_figures
from ..utils.mt5 import resolve_broker_symbol_name
from ..utils.strategy_execution import (
    MissingFillPrice,
    SimulatedTrade,
    reversal_trades,
)
from ..utils.time import bar_close_epoch, format_epoch_utc
from .engine_common import _rates_with_warmup
from .strategy_signals import StrategyRules, entry_events
from .trade_costs import PricedTrades, SpreadUnavailable, TradeCostModel
from .trade_performance import judge_trades, percent

_MIN_BARS = 200
_MIN_TRADES_PER_FOLD = 5
# Older returns matter less for the typical move; the last 50 bars make up most of it.
_TYPICAL_MOVE_WEIGHT = 0.04
_TYPICAL_MOVE_BARS = 100

# Most forecasts of a candidate: methods that take a few hundredths of a second for one, about a tenth, or half a second
# and more.
_FORECAST_LIMITS = {"quick": 500, "usual": 200, "slow": 50}


def _rules(candidate: StrategyCandidate) -> StrategyRules:
    settings = {name: value for name, value in candidate.params.items() if name != "max_hold_bars"}
    return StrategyRules(strategy=str(candidate.strategy).removesuffix("_event"), **settings)


def _holds_its_signal(candidate: StrategyCandidate) -> bool:
    """Whether trades last as long as the signal, as in strategy_backtest, and not until a barrier."""
    return candidate.type == "builtin_strategy" and not str(candidate.strategy).endswith("_event")


def _builtin_signal(close: pd.Series, candidate: StrategyCandidate) -> pd.Series:
    """Wanted position of strategies that hold their signal, entry signals of the others."""
    positions = _rules(candidate).positions(close)
    return positions if _holds_its_signal(candidate) else entry_events(positions)


def _candidate_signal_definition(candidate: StrategyCandidate) -> str:
    if candidate.type == "forecast_threshold":
        return "forecast_threshold_anchor"
    if _holds_its_signal(candidate):
        return "state_reversal"
    return "zone_entry_event" if str(candidate.strategy).startswith("rsi") else "cross_event"


def _forecast_params(candidate: StrategyCandidate) -> Dict[str, Any]:
    return {key: value for key, value in candidate.params.items() if key != "lookback"}


def _training_bars(candidate: StrategyCandidate, timeframe: str) -> Any:
    """History behind each forecast: the given one or that of a live forecast."""
    from ..forecast.lookback import default_training_bars

    if "lookback" in candidate.params:
        return candidate.params["lookback"]
    return default_training_bars(str(candidate.method), candidate.horizon, timeframe, _forecast_params(candidate))


def _warmup_bars(candidate: StrategyCandidate, timeframe: str) -> int:
    """Bars to load before the evaluation so that the first signal is ready."""
    if candidate.type == "builtin_strategy":
        return max(_rules(candidate).settled_bars, 0 if _holds_its_signal(candidate) else _TYPICAL_MOVE_BARS)
    try:
        return max(0, int(_training_bars(candidate, timeframe)))
    except (TypeError, ValueError):
        # Reported as a configuration error when the candidate is evaluated.
        return 0


def _candidate_result_identity(candidate: StrategyCandidate, timeframe: str) -> Dict[str, Any]:
    if candidate.type == "builtin_strategy":
        settings = {**_rules(candidate).parameters, **candidate.params}
        return {"id": candidate.id, "type": candidate.type, "strategy": candidate.strategy, "effective_parameters": settings}
    try:
        training_bars = _training_bars(candidate, timeframe)
    except ValueError:
        training_bars = None
    return {
        "id": candidate.id,
        "type": candidate.type,
        "method": candidate.method,
        "effective_parameters": {
            **_forecast_params(candidate),
            "lookback": training_bars,
            "horizon": candidate.horizon,
            "long_above": candidate.long_above,
            "short_below": candidate.short_below,
        },
    }


def _forecast_signal(  # noqa: C901
    df: pd.DataFrame, candidate: StrategyCandidate, symbol: str, timeframe: str, first_signal: int = 0
) -> pd.Series:
    """Compare forecasts with the entry thresholds. They are spread over all bars, and over the hours of the day."""
    from ..forecast.backtest_anchors import automatic_spacing, bars_of_a_day
    from ..forecast.backtest_engine import is_slow
    from ..forecast.forecast import execute_forecast
    from ..forecast.forecast_registry import ForecastRegistry, is_quick_method
    from ..forecast.forecast_validation import forecast_parameter_error
    from ..forecast.lookback import FEWEST_TRAINING_BARS

    signal = pd.Series(np.nan, index=df.index, dtype=float)
    params = _forecast_params(candidate)
    method = str(candidate.method).strip().lower()
    try:
        model_lookback = _training_bars(candidate, timeframe)
        if isinstance(model_lookback, bool) or not isinstance(model_lookback, int) or model_lookback < 1:
            raise ValueError("lookback must be a positive integer")
        ForecastRegistry.get_class(method)
        error = forecast_parameter_error(method, params)
    except Exception as exc:
        error = {"error": str(exc), "error_code": "invalid_forecast_configuration"}
    if error:
        signal.attrs["forecast_failure"] = {
            "error_code": error.get("error_code", "invalid_forecast_configuration"),
            "first_error": error, "failure_stage": "configuration", "failed_anchor_count": 0,
        }
        return signal
    # Like a live forecast, one without a given lookback uses the history that there is.
    fewest = model_lookback if "lookback" in candidate.params else min(model_lookback, FEWEST_TRAINING_BARS)
    first, end = max(first_signal, fewest - 1), len(df) - candidate.horizon
    speed = "quick" if is_quick_method(method, params) else "slow" if is_slow(method, params, "price") else "usual"
    least = max(candidate.horizon, (end - first - 1) // _FORECAST_LIMITS[speed] + 1)
    signal.attrs["spacing"] = automatic_spacing(least, bars_of_a_day(df["time"], timeframe))
    eligible = range(first, end, signal.attrs["spacing"])
    for idx in eligible:
        # Prefetched history is used as supplied by the forecast engine.
        history = df.iloc[max(0, idx + 1 - model_lookback): idx + 1].copy()
        error_payload = None
        try:
            result = execute_forecast(
                symbol=symbol,
                timeframe=timeframe,
                method=method,
                horizon=candidate.horizon,
                # Only if one is given: the methods of an ensemble have different ones.
                lookback=candidate.params.get("lookback"),
                as_of=format_epoch_utc(bar_close_epoch(history["time"].iloc[-1], timeframe)),
                params=params,
                quantity="price",
                prefetched_df=history,
                model_cache="ephemeral",
            )
            if result.get("error") or result.get("success") is False:
                error_payload = result
                raise ValueError(str(result.get("error") or "Forecast returned success=false"))
            expected = result.get("expected_return")
            for key in ("forecast_price", "forecast", "values", "predictions"):
                if key not in result:
                    continue
                path = np.asarray(result[key], dtype=float)
                if path.shape != (candidate.horizon,) or not np.isfinite(path).all():
                    raise ValueError(f"Expected {candidate.horizon} finite prices in {key}")
                if expected is None:
                    anchor_price = float(history["close"].iloc[-1])
                    expected = (float(path[-1]) - anchor_price) / anchor_price
                break
            if expected is None or not math.isfinite(float(expected)):
                raise ValueError("Forecast did not return a finite price or expected return")
            value = float(expected)
            signal.iloc[idx] = 1.0 if value > candidate.long_above else -1.0 if value < candidate.short_below else 0.0
        except Exception as exc:
            signal.attrs["forecast_failure"] = {
                "error_code": "strategy_forecast_failed",
                "first_error": {
                    **(error_payload or {}),
                    "error": (error_payload or {}).get("error") or str(exc),
                },
                "failure_stage": "forecast_execution", "failed_anchor_count": 1,
                "failed_anchor_time": format_epoch_utc(float(df["time"].iloc[idx])),
                "eligible_anchor_count": len(eligible),
                "anchors_completed_before_failure": int(signal.notna().sum()),
                "remaining_anchors_skipped": sum(anchor > idx for anchor in eligible),
            }
            break
    return signal


def _signals(df: pd.DataFrame, request: StrategyValidateRequest, first_signal: int) -> Dict[str, pd.Series]:
    """Wanted positions or entries of every candidate."""
    from ..forecast.gpu_runtime import (
        cleanup_forecast_gpu_runtime,
        forecast_method_may_use_gpu,
    )

    try:
        return {
            candidate.id: (
                _builtin_signal(df["close"], candidate) if candidate.type == "builtin_strategy"
                else _forecast_signal(df, candidate, request.symbol, request.timeframe, first_signal)
            )
            for candidate in request.candidates
        }
    finally:
        if any(forecast_method_may_use_gpu(candidate.method, candidate.params) for candidate in request.candidates):
            cleanup_forecast_gpu_runtime(clear_model_cache=True)


def _typical_move_pct(close: pd.Series, horizon: int) -> pd.Series:
    """Standard deviation of the move over ``horizon`` bars, as known at each close."""
    squared = np.log(close.astype(float)).diff() ** 2
    return 100.0 * np.sqrt(horizon * squared.ewm(alpha=_TYPICAL_MOVE_WEIGHT).mean())


def _barrier_trades(
    df: pd.DataFrame,
    signal: pd.Series,
    horizon: int,
    tp_pct: Optional[float] = None,
    sl_pct: Optional[float] = None,
    same_bar_policy: str = "sl_first",
    first_signal: int = 0,
) -> List[SimulatedTrade]:
    """Enter at the open after a signal and leave at a barrier or after ``horizon`` bars.

    A barrier without a distance is placed one typical move away from the entry.
    """
    ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    typical = _typical_move_pct(df["close"], horizon).to_numpy()
    wanted = np.sign(signal.fillna(0.0).to_numpy(dtype=float)).astype(int)
    trades: List[SimulatedTrade] = []
    next_signal = first_signal
    for idx in np.flatnonzero(wanted[: max(0, len(df) - horizon)]):
        if idx < next_signal:
            continue
        direction, entry_idx = int(wanted[idx]), int(idx) + 1
        entry = float(ohlc[entry_idx, 0])
        target_pct, stop_pct = (typical[idx] if pct is None else pct for pct in (tp_pct, sl_pct))
        if not (math.isfinite(entry) and entry > 0.0 and target_pct > 0.0 and stop_pct > 0.0):
            continue
        target = entry * (1.0 + direction * target_pct / 100.0)
        stop = entry * (1.0 - direction * stop_pct / 100.0)
        outcome, fill, _, step = observed_exit(
            ohlc[entry_idx:entry_idx + horizon], anchor=entry, tp=target, sl=stop, policy=same_bar_policy,
        )
        exit_idx = entry_idx + step - 1
        gapped = opening_barrier_order(float(ohlc[exit_idx, 0]), target, stop) is not None
        where = "close" if outcome == "timeout" else "open" if gapped else "inside"
        trades.append(SimulatedTrade(direction, entry_idx, exit_idx, entry, float(fill), outcome, where))
        # The close of the exit bar can already give the next signal.
        next_signal = exit_idx
    return trades


def _candidate_trades(
    request: StrategyValidateRequest, candidate: StrategyCandidate, df: pd.DataFrame, signal: pd.Series, first_signal: int
) -> Tuple[str, List[SimulatedTrade]]:
    """Trades of a candidate and the way in which they end."""
    if _holds_its_signal(candidate):
        return "position_reversal", reversal_trades(
            signal.to_numpy(dtype=float),
            df["open"].to_numpy(dtype=float),
            df["close"].to_numpy(dtype=float),
            start_signal_idx=first_signal,
            max_hold_bars=candidate.params.get("max_hold_bars"),
        )
    barrier = request.barrier
    return "barrier", _barrier_trades(
        df,
        signal,
        barrier.horizon,
        barrier.tp_pct,
        barrier.sl_pct,
        normalize_same_bar_policy(barrier.same_bar_policy),
        first_signal,
    )


def _group(returns: np.ndarray) -> Dict[str, Any]:
    return {
        "trades": len(returns),
        "avg_return_per_trade_pct": percent(returns.mean()) if len(returns) else None,
        "win_rate_pct": percent((returns > 0).mean()) if len(returns) else None,
    }


def _statistics(priced: PricedTrades, df: pd.DataFrame, first: int, edges: np.ndarray) -> Dict[str, Any]:
    """What the trades of a candidate brought, as a whole and in each period."""
    returns = priced.net_returns
    equity = np.concatenate(([1.0], priced.equity_at_closes(df["close"].to_numpy(dtype=float), first)))
    fold_of = np.searchsorted(edges, [trade.entry_idx for trade in priced.trades], side="right") - 1
    times = df["time"].to_numpy(dtype=float)
    folds = [
        {
            "fold": number + 1,
            "start": format_epoch_utc(times[edges[number]]),
            "end": format_epoch_utc(times[edges[number + 1] - 1]),
            **_group(returns[fold_of == number]),
        }
        for number in range(len(edges) - 1)
    ]
    long = np.array([trade.direction > 0 for trade in priced.trades])
    losses = returns[returns < 0]
    return {
        **_group(returns),
        "profit_factor": float(returns[returns > 0].sum() / -losses.sum()) if len(losses) else None,
        "max_drawdown_pct": percent(1.0 - (equity / np.maximum.accumulate(equity)).min()),
        "round_trip_cost_bps": round(float(priced.cost_bps.mean()), 4),
        "positive_fold_share": sum((fold["avg_return_per_trade_pct"] or 0.0) > 0 for fold in folds) / len(folds),
        "folds_with_trades": sum(fold["trades"] > 0 for fold in folds),
        "avg_gross_return_per_trade_pct": percent(priced.gross_returns.mean()),
        "by_direction": {"long": _group(returns[long]), "short": _group(returns[~long])},
        "folds": folds,
    }


def _judge(
    rows: Sequence[Dict[str, Any]], priced: Sequence[PricedTrades], request: StrategyValidateRequest, costs_complete: bool,
) -> None:
    """Add a verdict to each candidate. A gain only counts after all costs, and if most periods share it."""
    verdicts = judge_trades(*(batch.net_returns for batch in priced), alpha=request.significance_alpha)
    for row, found in zip(rows, verdicts, strict=True):
        evidence, problem = {name: found.pop(name) for name in ("classification", "explanation")}, None
        if not costs_complete:
            problem = "not every cost is known. The warnings say what is missing."
        elif row["positive_fold_share"] < request.min_positive_fold_share:
            profitable = round(row["positive_fold_share"] * request.n_splits)
            problem = f"only {profitable} of {request.n_splits} periods made money. A real edge should show up in most of them."
        if problem and evidence["classification"] == "positive":
            evidence = {
                "classification": "inconclusive",
                "explanation": f"The average trade gained more than chance explains, but {problem}",
            }
        row.update(evidence=evidence, **found)


def _verdict(rows: Sequence[Dict[str, Any]]) -> str:
    """The answer in one sentence."""
    judged = [row for row in rows if row["evaluation_status"] == "complete"]
    left = f" {len(rows) - len(judged)} could not be judged." if len(judged) < len(rows) else ""
    if len(judged) == 1:
        text = str(judged[0]["evidence"]["explanation"])
        return f"{judged[0]['id']}: {text}{left}" if left else text
    good = [row["id"] for row in judged if row["evidence"]["classification"] == "positive"]
    text = f"{len(good) or 'None'} of {len(judged)} rules earned more than chance explains, after costs"
    return f"{text}{': ' if good else ''}{', '.join(good)}.{left}"


def _symbol_error(request: StrategyValidateRequest, gateway: Any) -> Optional[Dict[str, Any]]:
    try:
        info = gateway.symbol_info(resolve_broker_symbol_name(request.symbol, gateway=gateway))
    except Exception as exc:
        return {
            "success": False,
            "error": f"Could not validate symbol '{request.symbol}': {exc}",
            "error_code": "symbol_lookup_failed",
            "symbol": request.symbol,
            "remediation": "Check the MT5 connection and retry the symbol lookup.",
            "related_tools": ["symbols_list"],
        }
    if info is None:
        return {
            "success": False,
            "error": f"Symbol '{request.symbol}' was not found by MT5.",
            "error_code": "symbol_not_found",
            "symbol": request.symbol,
            "remediation": "Use symbols_list to find the broker's exact symbol name and suffix.",
            "related_tools": ["symbols_list"],
        }
    return None


def _barrier_error(request: StrategyValidateRequest) -> Optional[Dict[str, Any]]:
    """Refuse barrier settings that would have no effect, so that nobody takes the result for that of another rule."""
    ignoring = [candidate.id for candidate in request.candidates if _holds_its_signal(candidate)]
    fields = type(request.barrier).model_fields
    changed = [name for name, field in fields.items() if getattr(request.barrier, name) != field.default]
    if len(ignoring) < len(request.candidates):
        # The others use the rest. A target or stop is a part of the rule, so it has to hold for all.
        changed = [name for name in changed if name in ("tp_pct", "sl_pct")]
    if not ignoring or not changed:
        return None
    return {
        "success": False,
        "error": (
            f"barrier {', '.join(changed)} would have no effect on {', '.join(ignoring)}, because these strategies leave "
            "when their signal ends."
        ),
        "error_code": "incompatible_barrier_for_state_reversal",
        "incompatible_candidates": ignoring,
        "remediation": (
            "Use sma_cross_event, ema_cross_event or rsi_reversion_event for targets, stops and a time limit, or "
            "params.max_hold_bars for a time limit alone."
        ),
    }


def _insufficient_reason(signal: np.ndarray) -> str:
    if not np.isfinite(signal).any():
        return "no_signal_in_the_evaluated_bars"
    return "too_few_non_overlapping_trades" if np.nan_to_num(signal).any() else "threshold_not_crossed"


def _signal_counts(signal: np.ndarray) -> Dict[str, int]:
    return {
        "long": int((signal > 0).sum()),
        "short": int((signal < 0).sum()),
        "neutral": int((signal == 0).sum()),
    }


def validate_strategies(request: StrategyValidateRequest, gateway: Any) -> Dict[str, Any]:
    """Trade every candidate on the same bars and judge the results after costs."""
    error = _symbol_error(request, gateway) or _barrier_error(request)
    if error is not None:
        return error
    try:
        df, warmup = _rates_with_warmup(
            gateway,
            request.symbol,
            request.timeframe,
            request.lookback,
            # The close before the first evaluated bar decides the first trade.
            max(1, *(_warmup_bars(candidate, request.timeframe) for candidate in request.candidates)),
            start=request.start,
            end=request.end,
        )
    except (RuntimeError, ValueError) as exc:
        return {"success": False, "error": str(exc), "error_code": "history_unavailable"}
    if (found := len(df) - warmup) < _MIN_BARS:
        return {
            "success": False,
            "error": f"Only {found} complete bars can be tested, and at least {_MIN_BARS} are needed.",
            "error_code": "insufficient_data",
            "bars_available": found,
            "bars_required": _MIN_BARS,
            "remediation": "Choose a longer period or a shorter timeframe.",
        }
    signals = _signals(df, request, max(warmup - 1, 0))
    first_signal = max([
        max(warmup - 1, 0),
        *(
            int(np.flatnonzero(signal.notna().to_numpy())[0])
            for signal in signals.values()
            if not signal.attrs.get("forecast_failure") and signal.notna().any()
        ),
    ])
    edges = np.linspace(first_signal + 1, len(df), request.n_splits + 1, dtype=int)
    minimum_trades = request.n_splits * _MIN_TRADES_PER_FOLD

    results: List[Dict[str, Any]] = []
    traded: List[Tuple[Dict[str, Any], List[SimulatedTrade]]] = []
    for candidate in request.candidates:
        signal = signals[candidate.id]
        row = {
            **_candidate_result_identity(candidate, request.timeframe),
            "signal_definition": _candidate_signal_definition(candidate),
        }
        results.append(row)
        if signal.attrs.get("forecast_failure"):
            row.update(evaluation_status="failed", **signal.attrs["forecast_failure"])
            continue
        try:
            outcome_model, trades = _candidate_trades(request, candidate, df, signal, first_signal)
        except MissingFillPrice as exc:
            row.update(
                evaluation_status="failed",
                error_code="missing_fill_price",
                failure_stage="trade_execution",
                first_error={"error": str(exc), "bar": exc.index, "field": exc.field},
            )
            continue
        used = signal.to_numpy(dtype=float)[first_signal:]
        row.update(outcome_model=outcome_model, signal_counts=_signal_counts(used))
        if "spacing" in signal.attrs:
            row["effective_parameters"]["spacing"] = signal.attrs["spacing"]
        if len(trades) < minimum_trades:
            row.update(
                evaluation_status="insufficient_data",
                trades=len(trades),
                minimum_trades_required=minimum_trades,
                insufficient_data_reason=_insufficient_reason(used),
            )
            continue
        row["evaluation_status"] = "complete"
        traded.append((row, trades))

    costs = TradeCostModel(
        request.symbol,
        request.timeframe,
        df,
        spread_bps=request.spread_bps,
        slippage_bps=request.slippage_bps,
        commission_bps_per_side=request.commission_bps_per_side,
        include_financing=request.include_financing,
        gateway=gateway,
    )
    try:
        priced = costs.price(*(trades for _, trades in traded))
    except SpreadUnavailable as exc:
        return exc.payload
    for (row, _), batch in zip(traded, priced):
        row.update(_statistics(batch, df, first_signal + 1, edges))
    _judge([row for row, _ in traded], priced, request, costs.complete(*priced))
    return _report(request, df, results, costs, priced, first_signal, warmup)


# The columns of the short answer, the verdict first. Rows that could not be judged have others, which say why.
_COLUMNS = (
    "id", "evidence", "trades", "avg_return_per_trade_pct", "confidence_interval_95_pct", "p_value", "win_rate_pct",
    "profit_factor", "max_drawdown_pct", "positive_fold_share", "round_trip_cost_bps",
)
_ONLY_IN_FULL = {
    "type", "signal_definition", "outcome_model", "signal_counts", "folds_with_trades", "avg_gross_return_per_trade_pct",
    "by_direction", "folds",
}


def _ranking(row: Dict[str, Any], *, full: bool) -> Dict[str, Any]:
    figures = {name: row[name] if full else round_figures(row[name]) for name in _COLUMNS if name in row}
    others = {name: value for name, value in row.items() if name not in figures and (full or name not in _ONLY_IN_FULL)}
    return {**figures, **others}


def _report(
    request: StrategyValidateRequest,
    df: pd.DataFrame,
    results: List[Dict[str, Any]],
    costs: TradeCostModel,
    priced: Sequence[PricedTrades],
    first_signal: int,
    warmup: int,
) -> Dict[str, Any]:
    counts = {
        status: sum(row["evaluation_status"] == status for row in results)
        for status in ("complete", "insufficient_data", "failed")
    }
    notes = list(df.attrs.get("warnings", ()))
    evaluated = len(df) - first_signal - 1
    if evaluated < request.lookback and request.start is None:
        notes.append(
            f"Only {evaluated} of the {request.lookback} requested bars were tested, because the broker has no earlier bars."
        )
    elif request.start is not None and first_signal >= warmup:
        notes.append(
            f"The first {first_signal + 1 - warmup} bars of the period only prepare the signals, because the broker has no "
            "earlier bars."
        )
    for row in results:
        if row["evaluation_status"] == "failed":
            notes.append(f"Candidate {row['id']} failed: {row['first_error']['error']}")
        elif row["evaluation_status"] == "insufficient_data" and counts["complete"]:
            notes.append(f"Candidate {row['id']} was not evaluable: {row['insufficient_data_reason']}.")
    validation: Dict[str, Any] = {
        "evaluation_start": format_epoch_utc(float(df["time"].iloc[first_signal + 1])),
        "evaluation_end": format_epoch_utc(float(df["time"].iloc[-1])),
        "bars_evaluated": evaluated,
        "n_splits": request.n_splits,
    }
    if any(row.get("outcome_model") == "barrier" for row in results):
        barrier = request.barrier
        validation["barrier"] = barrier.model_dump(exclude_none=True)
        if barrier.tp_pct is None or barrier.sl_pct is None:
            typical = _typical_move_pct(df["close"], barrier.horizon).iloc[first_signal:]
            validation["barrier"]["typical_move_pct"] = round(float(typical.median()), 4)
    rows = sorted(results, key=lambda row: row.get("avg_return_per_trade_pct", -math.inf), reverse=True)
    full = request.detail == "full"
    if full:
        validation.update(
            bars_before_evaluation=first_signal + 1,
            bar_timestamp_basis="open_time",
            signal_timing="completed_bar_close",
            execution_timing="next_bar_open",
            forecast_models_refit_per_anchor=any(item.type == "forecast_threshold" for item in request.candidates),
        )
    payload: Dict[str, Any] = {
        "success": True,
        "symbol": request.symbol,
        "timeframe": request.timeframe,
        **({"verdict": _verdict(rows)} if counts["complete"] else {}),
        "rankings": [_ranking(row, full=full) for row in rows],
        **({"candidate_counts": {"requested": len(results), **counts}} if full else {}),
        "validation": validation,
        **({"cost_quality": costs.quality(*priced)} if counts["complete"] else {}),
        "cost_model": costs.describe(*priced),
    }
    if notes := [*notes, *costs.warnings(*priced)]:
        payload["warnings"] = notes
    if not counts["complete"]:
        payload["success"] = False
        payload["error"] = "No strategy candidates produced an evaluable result."
        payload["error_code"] = "strategy_validation_no_evaluable_candidates"
        payload["remediation"] = (
            "Correct the candidate errors in rankings before retrying."
            if counts["failed"] else
            "Increase --lookback, reduce --n-splits or barrier horizon, or choose a less sparse signal."
        )
    return payload
