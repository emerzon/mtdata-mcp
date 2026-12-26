"""Test forecast methods on past bars.

The answer says how large the errors of each method were, whether any method beats
the simplest forecast, and what trading on the forecasts would have earned after
costs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from ..analytics.trade_performance import reported_units
from ..shared.constants import (
    DEFAULT_FORECAST_METHOD,
    DEFAULT_SLIPPAGE_BPS,
    TIMEFRAME_SECONDS,
)
from ..shared.output_contract import normalize_output_verbosity_detail
from ..shared.schema import DenoiseSpec, DetailLiteral, TimeframeLiteral
from ..utils.coercion import finite_real, round_significant
from .backtest_anchors import ANCHOR_RESOLUTION
from .backtest_engine import (
    BacktestSetup,
    History,
    Params,
    automatic_steps_warnings,
    past_forecasts,
    read_setup,
)
from .backtest_report import ranked_table, run_warnings
from .backtest_runs import MethodRun
from .backtest_scores import (
    BENCHMARKS,
    backtest_units,
    compare_losses,
    error_metric,
    judge,
    rank_methods,
    recommend,
)
from .backtest_trades import TradingResults, trade_forecasts, trade_rule
from .exceptions import BacktestRefused
from .forecast_validation import zero_phase_note
from .requests import ForecastBacktestRequest

Quantity = Literal["price", "return", "volatility"]

DEFAULT_METHODS: Dict[str, List[str]] = {
    "price": [DEFAULT_FORECAST_METHOD, "theta", "ses"],
    "return": [DEFAULT_FORECAST_METHOD, "theta"],
    "volatility": ["adaptive", "ewma"],
}


def run_forecast_backtest(request: ForecastBacktestRequest) -> Dict[str, Any]:
    """Run the test that a request describes."""
    settings = {name: getattr(request, name) for name in type(request).model_fields if name != "dimred"}
    return forecast_backtest(**settings, dimred_method=request.dimred_method, dimred_params=request.dimred_params)


def forecast_backtest(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 12,
    steps: Optional[int] = None,
    spacing: Optional[int] = None,
    lookback: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    methods: Optional[List[str]] = None,
    params_per_method: Optional[Dict[str, Params]] = None,
    quantity: Quantity = "price",
    denoise: Optional[DenoiseSpec] = None,
    anchors: Optional[List[str]] = None,
    params: Optional[Params] = None,
    features: Optional[Dict[str, Any]] = None,
    dimred_method: Optional[str] = None,
    dimred_params: Optional[Dict[str, Any]] = None,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    spread_bps: Optional[float] = None,
    commission_bps_per_side: Optional[float] = None,
    include_financing: bool = True,
    trade_threshold: Optional[float] = None,
    detail: DetailLiteral = "compact",
    *,
    simulate_trades: bool = True,
    gateway: Any = None,
) -> Dict[str, Any]:
    """Compare forecast methods at many past points in time.

    ``steps``, ``spacing`` and ``lookback`` are chosen automatically if they are
    omitted. ``start`` is the first bar to forecast; the history that the methods
    learn from lies before it. ``params`` apply to all methods, and the values in
    ``params_per_method`` replace them.
    """
    try:
        threshold = None if trade_threshold is None else finite_real(trade_threshold)
        if trade_threshold is not None and (threshold is None or threshold < 0):
            raise BacktestRefused({"error": "trade_threshold must be a finite number that is not negative."})
        setup = read_setup(
            symbol, timeframe, horizon, quantity, methods or DEFAULT_METHODS[quantity],
            params=params, params_per_method=params_per_method, anchors=anchors, denoise=denoise,
            lookback=lookback, steps=steps, spacing=spacing, start=start, end=end,
            features=features, dimred_method=dimred_method, dimred_params=dimred_params,
        )
        with past_forecasts(setup, setup.params.items()) as past:
            runs = {method: past.run(method, values) for method, values in setup.params.items()}
            history, benchmark = past.history, past.benchmark
    except BacktestRefused as refused:
        return refused.payload

    trading = None
    signals = {method: run.signals for method, run in runs.items() if run.signals}
    if simulate_trades and signals:
        trading = trade_forecasts(
            signals, history.bars, symbol=setup.symbol, timeframe=timeframe, horizon=setup.horizon, threshold=threshold,
            first_bar=history.anchors[0] + 1, last_bar=history.anchors[-1] + setup.horizon,
            costs={
                "slippage_bps": slippage_bps, "spread_bps": spread_bps, "gateway": gateway,
                "commission_bps_per_side": commission_bps_per_side, "include_financing": include_financing,
            },
        )
    settings = {"methods": methods, "lookback": lookback}
    if not anchors:
        settings.update(steps=steps, spacing=spacing)
    return _answer(
        setup, history, runs, benchmark, trading, at_cost=threshold is None,
        automatic=[name for name, value in settings.items() if not value],
        full=normalize_output_verbosity_detail(detail, default="compact") == "full",
    )


def _answer(
    setup: BacktestSetup,
    history: History,
    runs: Dict[str, MethodRun],
    benchmark: MethodRun,
    trading: Optional[TradingResults],
    *,
    at_cost: bool,
    automatic: List[str],
    full: bool,
) -> Dict[str, Any]:
    quantity, metric = setup.quantity, error_metric(setup.quantity)
    results = _results(quantity, runs, benchmark, trading)
    ranked = [{"method": method, **results[method]} for method in rank_methods(results, metric)]
    statuses = {run.status for run in runs.values()}
    answer: Dict[str, Any] = {
        "success": statuses != {"failed"},
        "status": statuses.pop() if len(statuses) == 1 else "partial",
        "symbol": setup.symbol,
        **({"symbol_requested": setup.alias} if setup.alias else {}),
        "timeframe": setup.timeframe,
        "quantity": quantity,
    }
    reference = benchmark.summary(quantity)
    if answer["success"]:
        answer["recommendation"] = recommend(quantity, ranked, reference["successful_tests"])
    else:
        method, result = next(iter(results.items()))
        answer["error"] = f"No method made a usable forecast. {method}: {result.get('error')}"
        answer["error_code"] = "forecast_backtest_no_successful_methods"
    answer["benchmark"] = {
        **BENCHMARKS[quantity],
        **{key: round_significant(reference[key]) for key in ("avg_qlike", "avg_rmse", "avg_mae") if reference.get(key) is not None},
    }
    answer["ranked_by"] = metric
    answer["ranked_methods"] = ranked_table(ranked, metric)
    answer["backtest_plan"] = _plan(setup, history, automatic)
    first, last = history.anchors[0], history.anchors[-1]
    answer["analysis_time_window"] = {
        "history_start": history.label(0),
        "first_anchor": history.label(first),
        "evaluation_start": history.label(first + 1),
        "last_anchor": history.label(last),
        "evaluation_end": history.label(last + setup.horizon),
        "timezone": "UTC",
        "timestamp_basis": "bar_open_time",
    }
    warnings = [
        *history.bars.attrs.get("warnings", ()), *setup.warnings, *automatic_steps_warnings(setup, history), *run_warnings(runs),
    ]
    if trading is not None:
        answer["trade_rule"] = trade_rule(setup.horizon, trading.threshold, at_cost=at_cost)
        if trading.cost_model is not None:
            answer.update(cost_quality=trading.cost_quality, cost_model=trading.cost_model)
        warnings.extend(trading.warnings)
    if full:
        by_test = trading.by_test if trading else {}
        for method, run in runs.items():
            trades = by_test.get(method, {})
            results[method]["details"] = [{**row, **trades.get(anchor, {})} for anchor, row in run.rows.items()]
        answer["results"] = results
        if quality := history.bars.attrs.get("history_quality"):
            answer["history_quality"] = quality
    if setup.denoise:
        answer.update(denoise_used=setup.denoise, **zero_phase_note(setup.denoise))
    if warnings:
        answer["warnings"] = [warning for place, warning in enumerate(warnings) if warning not in warnings[:place]]
    answer["detail"] = "full" if full else "compact"
    answer["units"] = reported_units(answer, backtest_units(quantity))
    return answer


def _results(
    quantity: str, runs: Dict[str, MethodRun], benchmark: MethodRun, trading: Optional[TradingResults]
) -> Dict[str, Dict[str, Any]]:
    """Errors, comparison with the benchmark and trading results of each method."""
    comparisons = {
        method: compare_losses(run.losses, benchmark.losses, root=quantity != "volatility")
        for method, run in runs.items()
        if run.losses and run.losses != benchmark.losses
    }
    judge(comparisons)
    results = {}
    for method, run in runs.items():
        results[method] = {**run.summary(quantity), **comparisons.get(method, {}), "training_bars": run.training_bars}
        if run.losses and method not in comparisons:
            results[method]["verdict"] = "same_as_benchmark"
        if trading is not None:
            results[method].update(trading.by_method.get(method, {}))
    return results


def _plan(setup: BacktestSetup, history: History, automatic: List[str]) -> Dict[str, Any]:
    plan: Dict[str, Any] = {
        "anchor_mode": "rolling" if setup.anchors is None else "explicit",
        "steps": len(history.anchors),
        "horizon_bars": setup.horizon,
    }
    if setup.anchors is not None:
        plan["resolved_anchors"] = [history.label(anchor) for anchor in history.anchors]
        plan["anchor_resolution"] = ANCHOR_RESOLUTION
    elif len(history.anchors) > 1:
        plan["spacing_bars"] = history.spacing
    if TIMEFRAME_SECONDS[setup.timeframe] < 86_400:
        # Spreads and the size of moves depend on the hour.
        starts = history.times[[anchor + 1 for anchor in history.anchors]]
        plan["starts_at_hours_utc"] = sorted({int(start) // 3_600 % 24 for start in starts})
    if automatic:
        plan["chosen_automatically"] = automatic
    return plan
