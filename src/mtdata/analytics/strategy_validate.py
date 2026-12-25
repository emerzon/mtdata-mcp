"""Check whether fixed trading rules earned more than chance after real costs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from mtdata.analytics.requests import StrategyCandidate, StrategyValidateRequest

from ..utils.barriers import (
    normalize_same_bar_policy,
    observed_exit,
    opening_barrier_order,
)
from ..utils.mt5 import resolve_broker_symbol_name
from ..utils.statistics import (
    holm_adjusted,
    mean_confidence_interval,
    positive_mean_p_value,
)
from ..utils.strategy_execution import (
    MissingFillPrice,
    SimulatedTrade,
    reversal_trades,
)
from ..utils.time import bar_close_epoch, format_epoch_utc
from .engine_common import _rates_with_warmup
from .strategy_signals import StrategyRules, entry_events
from .trade_costs import PricedTrades, SpreadUnavailable, TradeCostModel
from .trade_performance import MIN_ANNUALIZATION_TRADES

_STATE_REVERSAL_STRATEGIES = {"sma_cross", "ema_cross"}
_MIN_BARS = 200
_MIN_TRADES_PER_FOLD = 5
# Older returns matter less for the typical move; the last 50 bars make up most of it.
_TYPICAL_MOVE_WEIGHT = 0.04
_TYPICAL_MOVE_BARS = 100

# Forecasts made per candidate. Slow methods take seconds for each one.
_FORECAST_LIMIT = 200
_QUICK_FORECAST_LIMIT = 500


def _rules(candidate: StrategyCandidate) -> StrategyRules:
    settings = {name: value for name, value in candidate.params.items() if name != "max_hold_bars"}
    return StrategyRules(strategy=str(candidate.strategy).removesuffix("_event"), **settings)


def _builtin_signal(close: pd.Series, candidate: StrategyCandidate) -> pd.Series:
    """Wanted position of reversal strategies, entry signals of the others."""
    positions = _rules(candidate).positions(close)
    return positions if candidate.strategy in _STATE_REVERSAL_STRATEGIES else entry_events(positions)


def _candidate_signal_definition(candidate: StrategyCandidate) -> str:
    if candidate.type == "forecast_threshold":
        return "forecast_threshold_anchor"
    if candidate.strategy in _STATE_REVERSAL_STRATEGIES:
        return "state_reversal"
    return "zone_entry_event" if candidate.strategy == "rsi_reversion" else "cross_event"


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
        reverses = candidate.strategy in _STATE_REVERSAL_STRATEGIES
        return max(_rules(candidate).settled_bars, 0 if reverses else _TYPICAL_MOVE_BARS)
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
    """Compare the forecast at evenly spaced closes with the entry thresholds."""
    from ..forecast.forecast import execute_forecast
    from ..forecast.forecast_registry import QUICK_METHODS, ForecastRegistry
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
    limit = _QUICK_FORECAST_LIMIT if method in QUICK_METHODS else _FORECAST_LIMIT
    # Like a live forecast, one without a given lookback uses the history that there is.
    fewest = model_lookback if "lookback" in candidate.params else min(model_lookback, FEWEST_TRAINING_BARS)
    eligible = list(range(max(first_signal, fewest - 1), len(df) - candidate.horizon, candidate.horizon))
    if len(eligible) > limit:
        signal.attrs["anchor_limit"] = limit
        eligible = eligible[-limit:]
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
    if _candidate_signal_definition(candidate) == "state_reversal":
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


def _deflated_sharpe_probability(returns: np.ndarray, trials: int) -> Optional[float]:
    """Chance that the true Sharpe ratio beats the best of ``trials`` worthless rules."""
    count, spread = len(returns), float(np.std(returns, ddof=1))
    if count < 4 or spread <= 1e-12:
        return None
    sharpe = float(returns.mean()) / spread
    luck = 0.0
    if trials > 1:
        euler = 0.5772156649015329
        luck = (1.0 - euler) * norm.ppf(1.0 - 1.0 / trials) + euler * norm.ppf(1.0 - 1.0 / (trials * math.e))
        luck /= math.sqrt(count)
    skewness, tails = float(skew(returns, bias=False)), float(kurtosis(returns, fisher=False, bias=False))
    variance = max(1e-12, 1.0 - skewness * sharpe + (tails - 1.0) / 4.0 * sharpe**2)
    return float(norm.cdf((sharpe - luck) * math.sqrt(count - 1) / math.sqrt(variance)))


def _group(returns: np.ndarray) -> Dict[str, Any]:
    return {
        "trades": len(returns),
        "net_expectancy": float(returns.mean()) if len(returns) else None,
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
    }


def _statistics(
    priced: PricedTrades, df: pd.DataFrame, first: int, edges: np.ndarray, trials: int
) -> Dict[str, Any]:
    """Result per trade, how sure it is, and how it held up over time."""
    returns = priced.net_returns
    spread = float(np.std(returns, ddof=1))
    sharpe = float(returns.mean()) / spread if spread > 1e-12 else None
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
    interval = mean_confidence_interval(returns)
    return {
        "trades": len(returns),
        "net_expectancy": float(returns.mean()),
        "expectancy_ci_95": None if interval is None else list(interval),
        "gross_expectancy": float(priced.gross_returns.mean()),
        "win_rate": float((returns > 0).mean()),
        "profit_factor": float(returns[returns > 0].sum() / -losses.sum()) if len(losses) else None,
        "sharpe": sharpe,
        "mean_return_t_stat": None if sharpe is None else sharpe * math.sqrt(len(returns)),
        "mean_return_p_value": positive_mean_p_value(returns),
        "deflated_sharpe_probability": _deflated_sharpe_probability(returns, trials),
        "max_drawdown": float(1.0 - (equity / np.maximum.accumulate(equity)).min()),
        "round_trip_cost_bps": round(float(priced.cost_bps.mean()), 4),
        "by_direction": {"long": _group(returns[long]), "short": _group(returns[~long])},
        "folds_with_trades": sum(fold["trades"] > 0 for fold in folds),
        "positive_fold_share": sum((fold["net_expectancy"] or 0.0) > 0 for fold in folds) / len(folds),
        "folds": folds,
    }


def _add_holm_p_values(results: Sequence[Dict[str, Any]]) -> None:
    """Raise the p-values for the number of candidates that were tried."""
    tested = [item for item in results if item.get("mean_return_p_value") is not None]
    for item, value in zip(tested, holm_adjusted([item["mean_return_p_value"] for item in tested]), strict=True):
        item["holm_adjusted_p_value"] = value


def _evidence(item: Dict[str, Any], request: StrategyValidateRequest, costs_complete: bool) -> Dict[str, Any]:
    low, high = item["expectancy_ci_95"] or (-math.inf, math.inf)
    adjusted = item.get("holm_adjusted_p_value")
    criteria = {
        "cost_model_complete": costs_complete,
        "enough_trades": item["trades"] >= MIN_ANNUALIZATION_TRADES,
        "expectancy_ci_above_zero": low > 0.0,
        "holm_adjusted_p_at_most_alpha": adjusted is not None and adjusted <= request.significance_alpha,
        "positive_fold_share_at_least_minimum": item["positive_fold_share"] >= request.min_positive_fold_share,
    }
    return {
        "classification": "positive" if all(criteria.values()) else "negative" if high < 0.0 else "inconclusive",
        "criteria": criteria,
        "minimum_trades": MIN_ANNUALIZATION_TRADES,
        "significance_alpha": request.significance_alpha,
        "minimum_positive_fold_share": request.min_positive_fold_share,
    }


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
    reversals = [
        candidate.id for candidate in request.candidates
        if _candidate_signal_definition(candidate) == "state_reversal"
    ]
    if not reversals or (request.barrier.tp_pct is None and request.barrier.sl_pct is None):
        return None
    return {
        "success": False,
        "error": (
            "barrier tp_pct/sl_pct cannot be used with state-reversal strategies "
            f"({', '.join(reversals)}). Those strategies exit on the next "
            "opposite signal, so TP/SL barriers are ignored. Omit tp_pct/sl_pct, "
            "or use sma_cross_event/ema_cross_event for barrier outcomes."
        ),
        "error_code": "incompatible_barrier_for_state_reversal",
        "incompatible_candidates": reversals,
        "outcome_model": "position_reversal",
        "remediation": (
            "Remove barrier.tp_pct and barrier.sl_pct, or switch the candidate "
            "to sma_cross_event/ema_cross_event."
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
            max(_warmup_bars(candidate, request.timeframe) for candidate in request.candidates),
            start=request.start,
            end=request.end,
        )
    except (RuntimeError, ValueError) as exc:
        return {"success": False, "error": str(exc), "error_code": "history_unavailable"}
    if len(df) - warmup < _MIN_BARS:
        return {
            "success": False,
            "error": f"At least {_MIN_BARS} completed bars are required.",
            "error_code": "insufficient_data",
        }
    # The close before the first evaluated bar decides the first trade.
    signals = {
        candidate.id: (
            _builtin_signal(df["close"], candidate) if candidate.type == "builtin_strategy"
            else _forecast_signal(df, candidate, request.symbol, request.timeframe, max(warmup - 1, 0))
        )
        for candidate in request.candidates
    }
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
        if signal.attrs.get("anchor_limit"):
            row["forecast_limit"] = signal.attrs["anchor_limit"]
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
        row.update(_statistics(batch, df, first_signal + 1, edges, len(request.candidates)))
        if request.detail != "full":
            row.pop("folds")
    evaluated = [row for row, _ in traded]
    _add_holm_p_values(evaluated)
    for row in evaluated:
        row["evidence"] = _evidence(row, request, costs.complete(*priced))
    return _report(request, df, results, costs, priced, first_signal)


def _report(
    request: StrategyValidateRequest,
    df: pd.DataFrame,
    results: List[Dict[str, Any]],
    costs: TradeCostModel,
    priced: Sequence[PricedTrades],
    first_signal: int,
) -> Dict[str, Any]:
    counts = {
        status: sum(row["evaluation_status"] == status for row in results)
        for status in ("complete", "insufficient_data", "failed")
    }
    notes = list(df.attrs.get("warnings", ()))
    evaluated = len(df) - first_signal - 1
    if evaluated < request.lookback and request.start is None:
        limits = [str(row["forecast_limit"]) for row in results if "forecast_limit" in row]
        reason = (
            f"a candidate makes at most {limits[0]} forecasts and all candidates share the same bars"
            if limits else "the broker has no earlier bars"
        )
        notes.append(f"Only {evaluated} of the {request.lookback} requested bars were tested, because {reason}.")
    for row in results:
        if row["evaluation_status"] == "failed":
            notes.append(f"Candidate {row['id']} failed: {row['first_error']['error']}")
        elif row["evaluation_status"] == "insufficient_data" and counts["complete"]:
            notes.append(f"Candidate {row['id']} was not evaluable: {row['insufficient_data_reason']}.")
    outcome_models = {row.get("outcome_model") for row in results} - {None}
    validation: Dict[str, Any] = {
        "protocol": "fixed_rules_on_consecutive_periods",
        "n_splits": request.n_splits,
        "evaluation_start": format_epoch_utc(float(df["time"].iloc[first_signal + 1])),
        "evaluation_end": format_epoch_utc(float(df["time"].iloc[-1])),
        "bar_timestamp_basis": "open_time",
        "bars_evaluated": evaluated,
        "bars_before_evaluation": first_signal + 1,
        "candidate_parameters_reestimated": False,
        "forecast_models_refit_per_anchor": any(item.type == "forecast_threshold" for item in request.candidates),
        "completed_candles_only": True,
        "signal_timing": "completed_bar_close",
        "execution_timing": "next_bar_open",
    }
    if outcome_models:
        validation["outcome_model"] = outcome_models.pop() if len(outcome_models) == 1 else "mixed"
    if any(row.get("outcome_model") == "barrier" for row in results):
        barrier = request.barrier
        validation["barrier"] = barrier.model_dump()
        if barrier.tp_pct is None or barrier.sl_pct is None:
            typical = _typical_move_pct(df["close"], barrier.horizon).iloc[first_signal:]
            validation["barrier"]["typical_move_pct"] = round(float(typical.median()), 4)
    payload: Dict[str, Any] = {
        "success": True,
        "symbol": request.symbol,
        "timeframe": request.timeframe,
        "rankings": sorted(results, key=lambda row: row.get("net_expectancy", -math.inf), reverse=True),
        "candidate_counts": {"requested": len(results), **counts},
        "validation": validation,
        "cost_model": costs.describe(*priced),
        "units": {
            "trades": "non_overlapping_positions",
            "net_expectancy": "return_fraction_per_trade",
            "gross_expectancy": "return_fraction_per_trade",
            "expectancy_ci_95": "return_fraction_per_trade",
            "win_rate": "fraction",
            "positive_fold_share": "fraction",
            "max_drawdown": "nonnegative_return_fraction",
            "sharpe": "mean_net_return_per_trade_divided_by_per_trade_standard_deviation",
            "mean_return_t_stat": "dimensionless_test_statistic",
            "round_trip_cost_bps": "basis_points",
        },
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
