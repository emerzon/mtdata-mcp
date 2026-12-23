"""Test forecast methods on past bars.

Every method forecasts from the same past bars, sees nothing that came later, and
gets the history that a live forecast would get. The answer says how large the
errors were, whether any method beats the simplest forecast, and what trading on
the forecasts would have earned after costs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from ..analytics.trade_performance import reported_units
from ..services.data_service import NoHistory, history_with_warmup, too_many_bars
from ..services.data_service.query import _parse_fetch_datetime_arg
from ..shared.constants import (
    DEFAULT_SLIPPAGE_BPS,
    MAX_HISTORY_BARS,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ..shared.output_contract import normalize_output_verbosity_detail
from ..shared.schema import DenoiseSpec, DetailLiteral, TimeframeLiteral
from ..shared.validators import invalid_timeframe_error
from ..utils.coercion import finite_real, round_significant
from ..utils.denoise import normalize_denoise_spec as _normalize_denoise_spec
from ..utils.time import bar_close_epoch, format_epoch_utc
from .backtest_anchors import (
    ANCHOR_RESOLUTION,
    TARGET_RESOLUTION,
    find_explicit_anchors,
    read_explicit_anchors,
    rolling_anchors,
)
from .backtest_report import ranked_table, run_warnings
from .backtest_runs import FailedTest, MethodRun, forecast_path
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
from .common import fetch_history as _fetch_history
from .common import log_returns_from_prices, resolve_forecast_symbol
from .exceptions import BacktestRefused
from .forecast import forecast
from .forecast_engine import default_training_bars, feature_capability_error
from .forecast_registry import is_slow_method
from .forecast_validation import (
    attach_denoise_causality_disclosure,
    canonicalize_forecast_methods,
    remap_params_per_method,
)
from .gpu_runtime import cleanup_forecast_gpu_runtime, forecast_methods_may_use_gpu
from .requests import ForecastBacktestRequest, validate_backtest_spacing
from .volatility import (
    forecast_volatility,
    loaded_volatility_bars,
    volatility_bars_needed,
)
from .volatility_catalog import (
    VOLATILITY_METHODS,
    har_lookback_error,
    listed_methods,
)

Quantity = Literal["price", "return", "volatility"]
Params = Dict[str, Any]

# With fewer test points, the best method of the test is often a worse choice
# than assuming that the price stays where it is.
DEFAULT_STEPS = 50
# For methods that need about half a second or more per forecast.
DEFAULT_SLOW_STEPS = 10
DEFAULT_METHODS: Dict[str, List[str]] = {
    "price": ["drift", "theta", "ses"],
    "return": ["theta", "ses"],
    "volatility": ["adaptive", "ewma"],
}
# Least history of a test point, if no lookback says otherwise.
_FEWEST_BARS = 50
# Longer than any market stays closed.
_LONGEST_CLOSURE = 10 * 86_400
# What a price forecast says about its model and its history.
_FORECAST_NOTES = ("params_used", "history_sample_ok", "recommended_history_bars")


@dataclass(frozen=True)
class _Request:
    """What to test, after all settings were checked."""

    symbol: str
    timeframe: str
    horizon: int
    quantity: str
    # Parameters of each method, in the order in which they were asked for.
    params: Dict[str, Params]
    # Text and epoch of each wanted test point.
    anchors: Optional[Tuple[List[str], List[float]]]
    denoise: Optional[Dict[str, Any]]
    trade_threshold: float
    # What the caller named the symbol, if the broker has another name for it.
    alias: Optional[str]
    lookback: Optional[int]
    steps: Optional[int]
    spacing: Optional[int]
    start: Optional[str]
    end: Optional[str]
    features: Optional[Dict[str, Any]]
    dimred_method: Optional[str]
    dimred_params: Optional[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)

    @property
    def slow_methods(self) -> List[str]:
        if self.quantity == "volatility":
            return []
        return [
            method for method, params in self.params.items()
            if any(is_slow_method(name) for name in (method, *listed_methods(params.get("methods"))))
        ]

    @property
    def default_steps(self) -> int:
        """Automatic number of test points."""
        return DEFAULT_SLOW_STEPS if self.slow_methods else DEFAULT_STEPS


@dataclass(frozen=True)
class _History:
    """The bars of the test, and the positions of the last bar that each forecast may see."""

    bars: pd.DataFrame
    anchors: List[int]
    spacing: Optional[int]
    horizon: int
    timeframe: str

    def __post_init__(self) -> None:
        for name in ("time", "close"):
            object.__setattr__(self, f"{name}s", self.bars[name].to_numpy(dtype=float))

    def label(self, bar: int) -> str:
        return str(format_epoch_utc(self.times[bar]))

    def cutoff(self, anchor: int) -> str:
        """When the last bar that the forecast may see had closed."""
        return str(format_epoch_utc(bar_close_epoch(self.times[anchor], self.timeframe)))

    def path(self, anchor: int) -> np.ndarray:
        """Closes from the last known bar to the end of the horizon."""
        closes = self.closes[anchor:anchor + 1 + self.horizon]
        if not np.isfinite(closes).all():
            raise FailedTest("Non-finite actual values")
        return closes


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
    trade_threshold: float = 0.0,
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
        request = _read_request(
            symbol, timeframe, horizon, quantity, methods, params, params_per_method, anchors, denoise, trade_threshold,
            lookback=lookback, steps=steps, spacing=spacing, start=start, end=end,
            features=features, dimred_method=dimred_method, dimred_params=dimred_params,
        )
        uses_gpu = forecast_methods_may_use_gpu(list(request.params), params_per_method=request.params)
        try:
            history, runs, benchmark = (_volatility_runs if quantity == "volatility" else _price_runs)(request)
        finally:
            if uses_gpu:
                cleanup_forecast_gpu_runtime(clear_model_cache=True)
    except BacktestRefused as refused:
        return refused.payload

    trading = None
    signals = {method: run.signals for method, run in runs.items() if run.signals}
    if simulate_trades and signals:
        trading = trade_forecasts(
            signals, history.bars, symbol=request.symbol, timeframe=timeframe, horizon=request.horizon,
            threshold=request.trade_threshold,
            first_bar=history.anchors[0] + 1, last_bar=history.anchors[-1] + request.horizon,
            costs={
                "slippage_bps": slippage_bps, "spread_bps": spread_bps, "gateway": gateway,
                "commission_bps_per_side": commission_bps_per_side, "include_financing": include_financing,
            },
        )
    settings = {"methods": methods, "lookback": lookback}
    if not anchors:
        settings.update(steps=steps, spacing=spacing)
    return _answer(
        request, history, runs, benchmark, trading,
        automatic=[name for name, value in settings.items() if not value],
        full=normalize_output_verbosity_detail(detail, default="compact") == "full",
    )


def _read_request(
    symbol: str,
    timeframe: str,
    horizon: int,
    quantity: str,
    methods: Optional[List[str]],
    params: Optional[Params],
    params_per_method: Optional[Dict[str, Params]],
    anchors: Optional[List[str]],
    denoise: Any,
    trade_threshold: Any,
    **settings: Any,
) -> _Request:
    """Check everything that can be checked without prices."""
    if timeframe not in TIMEFRAME_MAP:
        raise BacktestRefused({"error": invalid_timeframe_error(timeframe, TIMEFRAME_MAP)})
    threshold = finite_real(trade_threshold)
    if threshold is None or threshold < 0:
        raise BacktestRefused({"error": "trade_threshold must be a finite number that is not negative."})
    if not anchors:
        try:
            validate_backtest_spacing(steps=settings["steps"], spacing=settings["spacing"], horizon=horizon)
        except ValueError as exc:
            raise BacktestRefused({"error": str(exc)}) from None

    names, error = canonicalize_forecast_methods(
        list(methods or DEFAULT_METHODS[quantity]),
        valid_methods=list(VOLATILITY_METHODS) if quantity == "volatility" else None,
    )
    if error and error["error_code"] == "unsupported_method" and error["method"] in VOLATILITY_METHODS:
        error["error"] = f"{error['method']} forecasts volatility. Set quantity=volatility to test it."
    if error is not None or not names:
        raise BacktestRefused(error or {"error": "Name at least one method."})
    own, error = remap_params_per_method(params_per_method, names)
    if error is not None:
        raise BacktestRefused(error)
    warnings = []
    if unused := sorted(set(own) - set(names)):
        warnings.append(f"params_per_method has settings for {', '.join(unused)}, which the test does not include.")
    by_method = {method: {**(params or {}), **(own.get(method) or {})} for method in names}
    if quantity == "volatility":
        for method, values in by_method.items():
            _set_volatility_lookback(method, values, settings["lookback"])

    features = settings["features"]
    if error := feature_capability_error(names, features=features):
        raise BacktestRefused(error)
    if settings["dimred_method"] and not features:
        raise BacktestRefused({"error": "dimred_method requires features."})
    try:
        denoising = None if denoise is None else _normalize_denoise_spec(denoise, default_when="pre_ti")
    except Exception as exc:
        raise BacktestRefused({
            "error": f"Invalid denoise configuration: {exc}",
            "error_code": "denoise_invalid_configuration",
            "remediation": (
                "Run denoise_describe for the method and provide a supported causality; "
                "non-causal methods require causality=zero_phase."
            ),
            "related_tools": ["denoise_describe"],
        }) from exc
    symbol, alias = resolve_forecast_symbol(symbol)
    return _Request(
        symbol=symbol, alias=alias, timeframe=timeframe, horizon=int(horizon), quantity=quantity,
        params=by_method, anchors=read_explicit_anchors(anchors) if anchors else None,
        denoise=denoising, trade_threshold=threshold, warnings=warnings, **settings,
    )


def _set_volatility_lookback(method: str, params: Params, lookback: Optional[int]) -> None:
    """Pass the common lookback on to a method, unless it has another way to limit its history."""
    if error := har_lookback_error(method, params, lookback):
        raise BacktestRefused(error)
    if lookback is not None and params.setdefault("lookback", lookback) != lookback:
        raise BacktestRefused({
            "error": f"lookback={lookback} contradicts the lookback of {method}, which is {params['lookback']}.",
            "error_code": "conflicting_lookback",
        })


def _load_history(request: _Request, training: int) -> _History:
    """Load the bars to forecast and ``training`` bars before the first of them."""
    fewest = request.lookback or _FEWEST_BARS
    horizon = request.horizon

    def fetch(count: int, **bounds: Any) -> pd.DataFrame:
        return _fetch_history(request.symbol, request.timeframe, count, **bounds)

    try:
        if request.anchors is not None:
            count, end = _span_of_anchors(request, request.anchors[1])
            bars, first = fetch(min(count + training, MAX_HISTORY_BARS), end=end), 0
            if count > len(bars) >= MAX_HISTORY_BARS and bars["time"].iloc[0] > min(request.anchors[1]):
                raise too_many_bars("The period from the first to the last test point has")
        else:
            count = ((request.steps or request.default_steps) - 1) * (request.spacing or horizon) + horizon
            bars, first = history_with_warmup(
                fetch, count, training, timeframe=request.timeframe, start=request.start, end=request.end,
            )
    except (NoHistory, RuntimeError) as exc:
        raise BacktestRefused({"error": str(exc), "error_code": "history_unavailable"}) from exc

    spacing = None
    if request.anchors is not None:
        times = bars["time"].to_numpy(dtype=float) if len(bars) else np.empty(0)
        anchors = find_explicit_anchors(
            *request.anchors, times, horizon=horizon, timeframe=request.timeframe, symbol=request.symbol, fewest_bars=fewest,
        )
    else:
        anchors, spacing = rolling_anchors(
            max(first, fewest) - 1, len(bars) - 1 - horizon, horizon=horizon, steps=request.steps,
            spacing=request.spacing, default_steps=request.default_steps, fill=request.start is not None,
        )
    return _History(bars, anchors, spacing, horizon, request.timeframe)


def _span_of_anchors(request: _Request, epochs: List[float]) -> Tuple[int, Optional[str]]:
    """Most bars from the first wanted test point to the end of the last horizon, and that end."""
    seconds = TIMEFRAME_SECONDS[request.timeframe]
    # A market can close for days, and stocks trade for only a few hours of the day.
    until = min(max(epochs) + 6 * (request.horizon + 1) * seconds + _LONGEST_CLOSURE, time.time())
    end = format_epoch_utc(until)
    if request.end:
        bound, problem = _parse_fetch_datetime_arg(request.end, timeframe=request.timeframe, end_bound=True)
        if bound is None:
            raise BacktestRefused({"error": str(problem)})
        if bound.timestamp() < until:
            until, end = bound.timestamp(), request.end
    return max(math.ceil((until - min(epochs)) / seconds), 0) + 1, end


Runs = Tuple[_History, Dict[str, MethodRun], MethodRun]


def _price_runs(request: _Request) -> Runs:
    """Forecast prices or returns with every method, and with the last price."""
    try:
        training = {
            method: request.lookback or default_training_bars(method, request.horizon, request.timeframe, params)
            for method, params in request.params.items()
        }
    except ValueError as exc:
        raise BacktestRefused({"error": str(exc)}) from exc
    history = _load_history(request, max(training.values()))
    returns = request.quantity == "return"

    # The simplest forecast also shows which test points have usable prices.
    benchmark = MethodRun()
    targets: Dict[int, Dict[str, Any]] = {}
    for anchor in history.anchors:
        named = {"anchor": history.label(anchor)}
        try:
            closes = history.path(anchor)
            targets[anchor] = {
                "actual": log_returns_from_prices(closes) if returns else closes[1:],
                "times": [history.label(bar) for bar in range(anchor + 1, anchor + 1 + request.horizon)],
                "last_close": closes[0],
                "returns": returns,
            }
            unchanged = np.zeros(request.horizon) if returns else np.full(request.horizon, closes[0])
            benchmark.add_path(anchor, named, unchanged, **targets[anchor])
        except ValueError as exc:
            benchmark.fail(anchor, named, exc)

    runs: Dict[str, MethodRun] = {}
    for method in request.params:
        run = runs[method] = MethodRun()
        for anchor in history.anchors:
            known = history.bars.iloc[max(0, anchor + 1 - training[method]):anchor + 1]
            named = {"anchor": history.label(anchor), "training_bars_used": len(known)}
            if anchor not in targets:
                run.rows[anchor] = {**benchmark.rows[anchor], **named}
                continue
            try:
                result = _forecast_prices(request, method, known, history.cutoff(anchor))
                path = forecast_path(result, "forecast_return" if returns else "forecast_price", request.horizon)
                if request.features:
                    named["feature_usage"] = run.check_features(result, request.horizon)
                named.update((key, result[key]) for key in _FORECAST_NOTES if key in result)
                run.add_path(anchor, named, path, **targets[anchor])
            except Exception as exc:  # a model that fails is a result, too
                run.fail(anchor, named, exc)
    return history, runs, benchmark


def _forecast_prices(request: _Request, method: str, known: pd.DataFrame, as_of: str) -> Dict[str, Any]:
    return forecast(
        symbol=request.symbol,
        timeframe=request.timeframe,  # type: ignore[arg-type]
        method=method,  # type: ignore[arg-type]
        horizon=request.horizon,
        lookback=request.lookback,
        as_of=as_of,
        params=request.params[method] or None,
        quantity=request.quantity,  # type: ignore[arg-type]
        denoise=request.denoise,  # type: ignore[arg-type]
        features=request.features,
        dimred_method=request.dimred_method,
        dimred_params=request.dimred_params,
        prefetched_df=known,
        model_cache="ephemeral",
    )


def _volatility_runs(request: _Request) -> Runs:
    """Forecast volatility with every method, and with the default method as it comes."""
    default = str(BENCHMARKS["volatility"]["method"])
    as_it_comes: Tuple[str, Params, Any] = (default, {}, None)
    wanted = {method: (method, params, request.denoise) for method, params in request.params.items()}
    needed = {request.timeframe: _FEWEST_BARS}
    for method, params, _ in (as_it_comes, *wanted.values()):
        bars = volatility_bars_needed(
            symbol=request.symbol, timeframe=request.timeframe, horizon=request.horizon, method=method,
            **_proxy_apart(params),
        )
        for timeframe, count in bars.items():
            needed[timeframe] = max(count, needed.get(timeframe, 0))
    history = _load_history(request, needed[request.timeframe])
    with loaded_volatility_bars(request.symbol, _volatility_frames(request, history, needed)):
        runs = {method: _volatility_run(request, history, *setup) for method, setup in wanted.items()}
        benchmark = runs[default] if wanted.get(default) == as_it_comes else _volatility_run(request, history, *as_it_comes)
    return history, runs, benchmark


def _proxy_apart(params: Params) -> Dict[str, Any]:
    """A volatility forecast takes the proxy as a setting of its own."""
    return {"proxy": params.get("proxy"), "params": {key: value for key, value in params.items() if key != "proxy"} or None}


def _volatility_run(request: _Request, history: _History, method: str, params: Params, denoise: Any) -> MethodRun:
    run = MethodRun()
    for anchor in history.anchors:
        named = {"anchor": history.label(anchor)}
        try:
            closes = history.path(anchor)
            result = forecast_volatility(
                symbol=request.symbol, timeframe=request.timeframe, horizon=request.horizon,  # type: ignore[arg-type]
                method=method, as_of=history.cutoff(anchor), denoise=denoise, detail="full",  # type: ignore[arg-type]
                **_proxy_apart(params),
            )
            run.add_volatility(anchor, named, result, closes, request.horizon)
        except Exception as exc:  # a model that fails is a result, too
            run.fail(anchor, named, exc)
    return run


def _volatility_frames(request: _Request, history: _History, needed: Mapping[str, int]) -> Dict[str, pd.DataFrame]:
    """Load all bars once that the forecasts will ask for, by timeframe."""
    frames = {request.timeframe: history.bars}
    first, last = (bar_close_epoch(history.times[history.anchors[end]], request.timeframe) for end in (0, -1))
    for timeframe, count in needed.items():
        if timeframe == request.timeframe:
            continue
        extra = int((last - first) // TIMEFRAME_SECONDS[timeframe]) + 2
        try:
            frames[timeframe] = _fetch_history(request.symbol, timeframe, count + extra, end=format_epoch_utc(last))
        except (NoHistory, RuntimeError):
            continue  # every forecast then loads its own bars and reports what is wrong
    return frames


def _answer(
    request: _Request,
    history: _History,
    runs: Dict[str, MethodRun],
    benchmark: MethodRun,
    trading: Optional[TradingResults],
    *,
    automatic: List[str],
    full: bool,
) -> Dict[str, Any]:
    quantity, metric = request.quantity, error_metric(request.quantity)
    results = _results(quantity, runs, benchmark, trading)
    ranked = [{"method": method, **results[method]} for method in rank_methods(results, metric)]
    statuses = {run.status for run in runs.values()}
    answer: Dict[str, Any] = {
        "success": statuses != {"failed"},
        "status": statuses.pop() if len(statuses) == 1 else "partial",
        "symbol": request.symbol,
        **({"symbol_requested": request.alias} if request.alias else {}),
        "timeframe": request.timeframe,
        "quantity": quantity,
    }
    reference = benchmark.summary(quantity)
    if answer["success"]:
        answer["recommendation"] = recommend(
            quantity, [row for row in ranked if row["status"] == "complete"], reference["successful_tests"],
            uses_future_prices=(request.denoise or {}).get("causality") == "zero_phase",
        )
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
    answer["backtest_plan"] = _plan(request, history, automatic)
    first, last = history.anchors[0], history.anchors[-1]
    answer["analysis_time_window"] = {
        "history_start": history.label(0),
        "first_anchor": history.label(first),
        "evaluation_start": history.label(first + 1),
        "last_anchor": history.label(last),
        "evaluation_end": history.label(last + request.horizon),
        "timezone": "UTC",
        "timestamp_basis": "bar_open_time",
    }
    warnings = [
        *history.bars.attrs.get("warnings", ()), *request.warnings, *_plan_warnings(request, history), *run_warnings(runs),
    ]
    if trading is not None:
        answer["trade_rule"] = trade_rule(request.horizon, request.trade_threshold)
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
    if request.denoise:
        answer["denoise_used"] = request.denoise
    if warnings:
        answer["warnings"] = list(dict.fromkeys(warnings))
    attach_denoise_causality_disclosure(answer, request.denoise)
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


def _plan(request: _Request, history: _History, automatic: List[str]) -> Dict[str, Any]:
    plan: Dict[str, Any] = {
        "anchor_mode": "rolling" if request.anchors is None else "explicit",
        "steps": len(history.anchors),
        "horizon_bars": request.horizon,
    }
    if request.anchors is not None:
        plan["resolved_anchors"] = [history.label(anchor) for anchor in history.anchors]
        plan.update(anchor_resolution=ANCHOR_RESOLUTION, target_resolution=TARGET_RESOLUTION)
    elif len(history.anchors) > 1:
        plan["spacing_bars"] = history.spacing
    if automatic:
        plan["chosen_automatically"] = automatic
    return plan


def _plan_warnings(request: _Request, history: _History) -> List[str]:
    """Explain an automatic number of test points that is lower than usual."""
    if request.anchors is not None or request.steps is not None:
        return []
    count = len(history.anchors)
    if count < request.default_steps:
        where = "into the test period" if request.start else "into the available history"
        return [f"Only {count} test points fit {where}. More of them would give a clearer result."]
    if request.slow_methods:
        return [
            f"Only {count} test points were used, because {', '.join(request.slow_methods)} takes long. "
            "Set steps for a clearer result."
        ]
    return []
