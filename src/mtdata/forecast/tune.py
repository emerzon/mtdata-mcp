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
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple, Union

from .backtest_engine import (
    BacktestSetup,
    PastForecasts,
    automatic_steps_warnings,
    is_slow,
    past_forecasts,
    read_methods,
    read_setup,
)
from .backtest_report import short_history_warnings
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
    number_of_settings,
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
# The default settings may miss one test point in ten. Live forecasts fail now and then, too.
_POINTS_PER_FAILURE = 10


class _Clock:
    """Divides the search time evenly among the searches that are left. Only searches use it up, not the checks."""

    def __init__(self, seconds: Optional[float], searches: int) -> None:
        self.left = math.inf if seconds is None else seconds
        self.searches = searches

    @contextmanager
    def search(self) -> Iterator[float]:
        """Time a search, and say when it has to end."""
        start = time.monotonic()
        yield start + self.left / self.searches
        self.left -= time.monotonic() - start
        self.searches -= 1


def _searches(spaces: Dict[str, Space]) -> int:
    """Methods without other settings to try need no time."""
    return sum(map(bool, spaces.values()))


def run_forecast_tuning(request: TuningRequest) -> Dict[str, Any]:
    """Look for better settings, on one timeframe or on several."""
    if isinstance(request, ForecastOptimizeHintsRequest):
        return _tune_timeframes(request)
    plan = _search_plan(request)
    try:
        metric, spaces = _read_search(request)
        study = _study(request, request.timeframe, metric, spaces, plan, _Clock(plan.seconds, _searches(spaces)))
    except BacktestRefused as refused:
        return refused.payload
    _judge([study])
    return tuning_answer(
        study, plan, automatic=_automatic(request), warnings=_left_out(request, spaces), detail=request.detail,
    )


def _tune_timeframes(request: ForecastOptimizeHintsRequest) -> Dict[str, Any]:
    """Look for the timeframe, method and settings with the best forecasts."""
    plan = _search_plan(request)
    studies: List[Study] = []
    refused: Dict[str, Dict[str, Any]] = {}
    try:
        metric, spaces = _read_search(request)
    except BacktestRefused as problem:
        return problem.payload
    clock = _Clock(plan.seconds, _searches(spaces) * len(request.timeframes))
    for timeframe in request.timeframes:
        try:
            studies.append(_study(request, timeframe, metric, spaces, plan, clock))
        except BacktestRefused as problem:
            refused[timeframe] = problem.payload
            clock.searches -= _searches(spaces)  # The others share its time.
    if not studies:
        return next(iter(refused.values()))
    _judge(studies)
    return hints_answer(
        studies, plan, refused, automatic=_automatic(request), warnings=_left_out(request, spaces),
        detail=request.detail, top_n=request.top_n,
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
    return metric, read_search_space(request.search_space, methods, request.quantity, automatic=not request.methods)


def _left_out(request: TuningRequest, spaces: Dict[str, Space]) -> List[str]:
    """Name the default methods that are not tuned."""
    names = [] if request.methods else [method for method in DEFAULT_METHODS[request.quantity] if method not in spaces]
    return [f"Not tuned, because they do not have every setting of search_space: {', '.join(names)}."] if names else []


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
        params_per_method={
            # If any settings are slow, there are fewer test points.
            method: max(extremes(space), key=lambda settings: is_slow(method, settings, request.quantity))
            for method, space in spaces.items()
        },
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
        defaults, warnings = _default_settings(past, spaces, metric, first, later)
        tried = {}
        for method, space in spaces.items():
            others: List[Candidate] = []
            if space:
                with clock.search() as deadline:
                    others = _search(past, method, space, plan, metric, first, deadline, warnings)
            _check(past, defaults[method], others, metric, later)
            tried[method] = [defaults[method], *others]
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
    return MethodRun(*(
        {anchor: found[anchor] for anchor in anchors if anchor in found} for found in (run.rows, run.errors, run.losses)
    ))


def _error(run: MethodRun, metric: str, quantity: str, points: int) -> Optional[float]:
    """Average error, or None if a forecast is missing."""
    return run.summary(quantity)[metric] if len(run.losses) == points else None


def _default_settings(
    past: PastForecasts, methods: Iterable[str], metric: str, first: List[int], later: List[int]
) -> Tuple[Dict[str, Candidate], List[str]]:
    """Forecast with the default settings at all test points, and say what was wrong with these forecasts."""
    setup, points = past.setup, [*first, *later]
    spare = len(points) // _POINTS_PER_FAILURE
    runs = {method: past.run(method, _complete(setup, {}), points, most_failures=spare) for method in methods}
    found, warnings = {}, short_history_warnings(runs)
    for method, run in runs.items():
        if len(run.losses) < len(points) - spare:
            found[method] = Candidate(setup.timeframe, method, {}, run, None, run)
            continue
        tuning, check = _part(run, first), _part(run, later)
        found[method] = Candidate(
            setup.timeframe, method, {},
            tuning, _error(tuning, metric, setup.quantity, len(tuning.losses)),
            check, _error(check, metric, setup.quantity, len(check.losses)),
        )
        if run.failures:
            warnings.append(
                f"{len(run.failures)} of {len(points)} forecasts with the default settings of {method} failed. "
                f"First problem: {run.failures[0]['error']}"
            )
    return found, warnings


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
    """Try settings at the first test points."""
    setup = past.setup
    tried: Dict[str, Candidate] = {}
    search = SettingsSearch(space, plan)
    for settings in search:
        name = settings_text(settings)
        if name not in tried:
            in_time = itertools.takewhile(lambda _: time.monotonic() < deadline, anchors)
            run = past.run(method, _complete(setup, settings), in_time, most_failures=0)
            error = _error(run, metric, setup.quantity, len(anchors))
            if time.monotonic() >= deadline and not run.failures and error is None:
                most = min(plan.trials, number_of_settings(space))
                warnings.append(f"The time limit ended the search for {method} after {len(tried)} of at most {most} settings.")
                break
            tried[name] = Candidate(setup.timeframe, method, settings, run, error)
        search.learn(tried[name].tuning_error)
    found = list(tried.values())
    if failed := [one for one in found if one.tuning.failures]:
        warnings.append(
            f"{len(failed)} of {len(found)} tried settings of {method} failed, such as "
            f"{settings_text(failed[0].settings)}: {failed[0].tuning.failures[0]['error']}"
        )
    return found


def _finalists(default: Candidate, others: List[Candidate]) -> List[Candidate]:
    """The best settings of the search, without those that forecast exactly like the default or like better ones."""
    best: List[Candidate] = []
    for one in sorted((one for one in others if one.tuning_error is not None), key=lambda one: one.tuning_error or 0.0):
        if len(best) < FINALISTS and all(one.tuning.losses != other.tuning.losses for other in (default, *best)):
            best.append(one)
    return best


def _check(past: PastForecasts, default: Candidate, others: List[Candidate], metric: str, anchors: List[int]) -> None:
    """Let the best settings forecast from the later test points, and compare them with the default ones."""
    root = metric == "avg_rmse"
    benchmark = _part(past.benchmark, anchors).losses_by(metric)
    for one in (default, *_finalists(default, others)):
        if one.check is None:
            one.check = past.run(one.method, _complete(past.setup, one.settings), anchors, most_failures=0)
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
