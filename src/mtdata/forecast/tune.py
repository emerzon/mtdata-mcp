"""Find better settings for forecast methods, and check them on later prices.

The search sees only the first half of the test points. The best settings and the
default ones then compete at the later half. Most settings that look good in a
search are no better afterwards, so only a gain that lasts and that luck rarely
explains counts.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from .backtest_engine import (
    BacktestSetup,
    PastForecasts,
    automatic_steps_warnings,
    past_forecasts,
    read_methods,
    read_setup,
)
from .backtest_runs import MethodRun
from .backtest_scores import compare_losses, error_metric, judge
from .exceptions import BacktestRefused
from .requests import (
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
    ForecastTuneOptunaRequest,
)
from .tuning_report import Candidate, Study, hints_answer, tuning_answer
from .tuning_space import (
    Params,
    SearchPlan,
    SettingsSearch,
    Space,
    extremes,
    read_search_space,
    settings_text,
)

TuningRequest = Union[ForecastTuneOptunaRequest, ForecastTuneGeneticRequest, ForecastOptimizeHintsRequest]

DEFAULT_METHODS: Dict[str, List[str]] = {
    "price": ["fourier_ols", "holt", "ses", "theta"],
    "return": ["fourier_ols", "ses", "theta"],
    "volatility": ["ewma", "yang_zhang", "garch"],
}
# How many of the best settings are checked at the later test points. With one, a good
# one is often missed. With many, luck can explain more, and fewer gains are proven.
FINALISTS = 5


class _Clock:
    """Divides the search time evenly among the searches that are left."""

    def __init__(self, seconds: Optional[float], searches: int) -> None:
        self.end = math.inf if seconds is None else time.monotonic() + seconds
        self.searches = searches

    def next_deadline(self) -> float:
        now, left = time.monotonic(), max(self.searches, 1)
        self.searches -= 1
        return now + max(self.end - now, 0.0) / left


def run_forecast_tuning(request: TuningRequest) -> Dict[str, Any]:
    """Look for better settings, on one timeframe or on several."""
    if isinstance(request, ForecastOptimizeHintsRequest):
        return _tune_timeframes(request)
    plan = _search_plan(request)
    try:
        metric, spaces = _read_search(request)
        study = _study(request, request.timeframe, metric, spaces, plan, _Clock(plan.seconds, len(spaces)))
    except BacktestRefused as refused:
        return refused.payload
    _judge([study])
    return tuning_answer(study, plan, automatic=_automatic(request), detail=request.detail)


def _tune_timeframes(request: ForecastOptimizeHintsRequest) -> Dict[str, Any]:
    """Look for the timeframe, method and settings with the best forecasts."""
    plan = _search_plan(request)
    studies: List[Study] = []
    refused: Dict[str, Dict[str, Any]] = {}
    try:
        metric, spaces = _read_search(request)
    except BacktestRefused as problem:
        return problem.payload
    clock = _Clock(plan.seconds, len(spaces) * len(request.timeframes))
    for timeframe in request.timeframes:
        try:
            studies.append(_study(request, timeframe, metric, spaces, plan, clock))
        except BacktestRefused as problem:
            refused[timeframe] = problem.payload
    if not studies:
        return next(iter(refused.values()))
    _judge(studies)
    return hints_answer(
        studies, plan, refused, automatic=_automatic(request), detail=request.detail, top_n=request.top_n,
    )


def _search_plan(request: TuningRequest) -> SearchPlan:
    common = {"seed": request.seed, "seconds": request.max_search_time_seconds}
    if isinstance(request, ForecastTuneGeneticRequest):
        return SearchPlan(
            trials=request.population * request.generations, sampler="genetic", population=request.population,
            crossover_rate=request.crossover_rate, mutation_rate=request.mutation_rate, **common,
        )
    return SearchPlan(trials=request.n_trials, sampler=getattr(request, "sampler", "tpe"), **common)


def _read_search(request: TuningRequest) -> Tuple[str, Dict[str, Space]]:
    """Return the error to minimize, and what to try for each method."""
    metric = request.metric or error_metric(request.quantity)
    if metric == "avg_qlike" and request.quantity != "volatility":
        raise BacktestRefused({
            "error": "avg_qlike measures volatility forecasts. Use avg_rmse or avg_mae, or set quantity=volatility.",
            "error_code": "unsupported_metric",
        })
    methods = read_methods(request.methods or DEFAULT_METHODS[request.quantity], request.quantity)
    return metric, read_search_space(request.search_space, methods, request.quantity)


def _automatic(request: TuningRequest) -> List[str]:
    return [name for name in ("methods", "search_space", "lookback", "steps", "spacing") if not getattr(request, name)]


def _study(
    request: TuningRequest,
    timeframe: str,
    metric: str,
    spaces: Dict[str, Space],
    plan: SearchPlan,
    clock: _Clock,
) -> Study:
    setup = read_setup(
        request.symbol, timeframe, request.horizon, request.quantity, list(spaces),
        params_per_method={method: extremes(space)[0] for method, space in spaces.items()},
        denoise=request.denoise, lookback=request.lookback, steps=request.steps, spacing=request.spacing,
        start=request.start, end=request.end, features=request.features, dimred_method=request.dimred_method,
        dimred_params=request.dimred_params, rounds=2,
    )
    wanted = [(method, settings) for method, space in spaces.items() for settings in ({}, *extremes(space))]
    with past_forecasts(setup, [(method, _complete(setup, settings)) for method, settings in wanted]) as past:
        # Without usable prices, no settings can be compared.
        points = [anchor for anchor in past.history.anchors if anchor in past.benchmark.losses]
        half = (len(points) + 1) // 2
        if half == len(points):
            raise BacktestRefused({
                "error": "Tuning needs at least two test points: one to choose the settings, and a later one to check them.",
                "error_code": "forecast_tuning_insufficient_history",
                "remediation": "Move start earlier, or reduce horizon or lookback.",
            })
        first, later = points[:half], points[half:]
        tried = {}
        warnings: List[str] = []
        for method, space in spaces.items():
            tried[method] = _search(past, method, space, plan, metric, first, clock.next_deadline(), warnings)
            _check(past, tried[method], metric, later)
        label, horizon = past.history.label, setup.horizon
        return Study(
            setup=setup,
            metric=metric,
            window={
                "history_start": label(0),
                "tuning_start": label(first[0] + 1),
                "tuning_end": label(first[-1] + horizon),
                "check_start": label(later[0] + 1),
                "check_end": label(later[-1] + horizon),
                "timezone": "UTC",
                "timestamp_basis": "bar_open_time",
            },
            spacing=past.history.spacing or horizon,
            tuning_points=len(first),
            check_points=len(later),
            benchmark_error=_error(_part(past.benchmark, later), metric, setup.quantity, len(later)),
            spaces=spaces,
            tried=tried,
            warnings=[
                *past.history.bars.attrs.get("warnings", ()), *setup.warnings,
                *automatic_steps_warnings(setup, past.history), *warnings,
            ],
            history_quality=past.history.bars.attrs.get("history_quality"),
        )


def _complete(setup: BacktestSetup, settings: Params) -> Params:
    """Add what all settings have in common. Only volatility methods take the lookback as a setting."""
    if setup.quantity == "volatility" and setup.lookback is not None:
        return {"lookback": setup.lookback, **settings}
    return settings


def _part(run: MethodRun, anchors: List[int]) -> MethodRun:
    """The forecasts of a run at some of its test points."""
    return MethodRun(
        rows={anchor: run.rows[anchor] for anchor in anchors},
        errors={anchor: run.errors[anchor] for anchor in anchors},
        losses={anchor: run.losses[anchor] for anchor in anchors},
    )


def _error(run: MethodRun, metric: str, quantity: str, points: int) -> Optional[float]:
    """Average error, or None if a forecast is missing."""
    if run.status != "complete" or len(run.losses) < points:
        return None
    return run.summary(quantity)[metric]


def _search(
    past: PastForecasts,
    method: str,
    space: Space,
    plan: SearchPlan,
    metric: str,
    anchors: List[int],
    deadline: float,
    warnings: List[str],
) -> List[Candidate]:
    """Try the default settings and then others at the first test points."""
    setup = past.setup

    def attempt(settings: Params, points: Any) -> Candidate:
        run = past.run(method, _complete(setup, settings), points, until_failure=True)
        return Candidate(setup.timeframe, method, settings, run, _error(run, metric, setup.quantity, len(anchors)))

    tried = {settings_text({}): attempt({}, anchors)}
    search = SettingsSearch(space, plan)
    for settings in search:
        name = settings_text(settings)
        if name not in tried:
            in_time = itertools.takewhile(lambda _: time.monotonic() < deadline, anchors)
            candidate = attempt(settings, in_time)
            if time.monotonic() >= deadline and not candidate.tuning.failures and candidate.tuning_error is None:
                warnings.append(
                    f"The time limit ended the search for {method} after {len(tried) - 1} of at most {plan.trials} settings."
                )
                break
            tried[name] = candidate
        search.learn(tried[name].tuning_error)
    found = list(tried.values())
    if failed := [one for one in found[1:] if one.tuning.failures]:
        warnings.append(
            f"{len(failed)} of {len(found) - 1} tried settings of {method} failed, such as "
            f"{settings_text(failed[0].settings)}: {failed[0].tuning.failures[0]['error']}"
        )
    return found


def _check(past: PastForecasts, tried: List[Candidate], metric: str, anchors: List[int]) -> None:
    """Let the best settings and the default ones forecast from the later test points."""
    default = tried[0]
    usable = [one for one in tried if one.tuning_error is not None]
    best = sorted(usable, key=lambda one: one.tuning_error or 0.0)[:FINALISTS]
    root = metric == "avg_rmse"
    benchmark = _part(past.benchmark, anchors).losses_by(metric)
    for one in (default, *(one for one in best if one is not default)):
        # Default settings that already failed are only shown.
        one.check = one.tuning if one.tuning_error is None else past.run(
            one.method, _complete(past.setup, one.settings), anchors, until_failure=True,
        )
        one.check_error = _error(one.check, metric, past.setup.quantity, len(anchors))
        if one.check_error is None:
            one.versus_benchmark["verdict"] = "failed"
            continue
        losses = one.check.losses_by(metric)
        if losses == benchmark:
            one.versus_benchmark["verdict"] = "same_as_benchmark"
        else:
            one.versus_benchmark.update(compare_losses(losses, benchmark, root=root))
        if one is not default and default.check_error is not None and default.check is not None:
            one.versus_default = compare_losses(losses, default.check.losses_by(metric), root=root)


def _judge(studies: List[Study]) -> None:
    """Say which settings beat the benchmark and the default ones, given how many were checked."""
    checked = [one for study in studies for method in study.tried for one in study.finalists(method)]
    for comparisons in ([one.versus_benchmark for one in checked], [one.versus_default for one in checked]):
        judge({str(position): found for position, found in enumerate(comparisons) if found and "verdict" not in found})
