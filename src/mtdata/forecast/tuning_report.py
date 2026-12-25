"""What a search for better settings found, and how to show it."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..analytics.trade_performance import reported_units
from ..shared.output_contract import normalize_output_verbosity_detail
from ..utils.coercion import round_significant
from .backtest_engine import BacktestSetup
from .backtest_runs import MethodRun
from .backtest_scores import (
    BENCHMARKS,
    SIGNIFICANCE,
    backtest_units,
    likely_luck,
    recommend,
)
from .forecast_validation import zero_phase_note
from .tuning_space import (
    Params,
    SearchPlan,
    SettingsSearch,
    Space,
    settings_text,
)


@dataclass
class Candidate:
    """A method with settings, and its errors at the first and at the later test points."""

    timeframe: str
    method: str
    # Empty for the default settings.
    settings: Params
    tuning: MethodRun
    tuning_error: Optional[float]
    check: Optional[MethodRun] = None
    check_error: Optional[float] = None
    # Change of the error in percent, the chance of luck, and a verdict.
    versus_benchmark: Dict[str, Any] = field(default_factory=dict)
    # The same in comparison with the default settings, if these work.
    versus_default: Dict[str, Any] = field(default_factory=dict)

    @property
    def error_vs_benchmark(self) -> float:
        """For sorting. Candidates without an error come last."""
        if self.versus_benchmark["verdict"] == "same_as_benchmark":
            return 0.0
        change = self.versus_benchmark.get("error_vs_benchmark_pct")
        return math.inf if change is None else change


@dataclass
class Study:
    """The search and the check on one timeframe."""

    setup: BacktestSetup
    metric: str
    window: Dict[str, Any]
    spacing: int
    tuning_points: int
    check_points: int
    benchmark_error: Optional[float]
    spaces: Mapping[str, Space]
    # By method, all settings that were tried, with the default ones first.
    tried: Dict[str, List[Candidate]]
    warnings: List[str]
    history_quality: Any = None

    def finalists(self, method: str) -> List[Candidate]:
        """The settings that were checked, with the default ones first."""
        return [one for one in self.tried[method] if one.check is not None]

    @property
    def choices(self) -> List[Candidate]:
        """The settings to use for each method, from the smallest error to the largest."""
        found = [_choice(self.finalists(method)) for method in self.tried]
        return sorted((one for one in found if one is not None), key=lambda one: one.error_vs_benchmark)


# The settings to use for a method, and the study that found them.
Choice = Tuple[Candidate, Study]


def _best(candidates: Sequence[Candidate]) -> Optional[Candidate]:
    usable = [one for one in candidates if one.check_error is not None]
    return min(usable, key=lambda one: one.check_error or 0.0, default=None)


def _choice(finalists: List[Candidate]) -> Optional[Candidate]:
    """The default settings, unless others were reliably better at the later test points.

    In tests on past prices, settings with a lead that luck could explain were no
    better afterwards.
    """
    default, *others = finalists
    if default.check_error is None:
        return _best(others)
    return _best([one for one in others if one.versus_default.get("verdict") == "better"]) or default


def tuning_answer(
    study: Study, plan: SearchPlan, *, automatic: List[str], warnings: List[str], detail: Any,
) -> Dict[str, Any]:
    """Answer a search on one timeframe."""
    setup, metric = study.setup, study.metric
    full = normalize_output_verbosity_detail(detail, default="compact") == "full"
    rows = []
    for method in study.tried:
        default, *others = study.finalists(method)
        best = _best(others)
        rows += [default, *(others if full else [best] if best else [])]
    rows.sort(key=lambda one: one.error_vs_benchmark)
    choices = study.choices
    answer: Dict[str, Any] = {
        **_status(study),
        "symbol": setup.symbol,
        **({"symbol_requested": setup.alias} if setup.alias else {}),
        "timeframe": setup.timeframe,
        "quantity": setup.quantity,
    }
    if choices:
        answer["recommendation"] = _recommendation([(one, study) for one in choices])
        answer["params_per_method"] = {one.method: one.settings for one in choices}
    answer["benchmark"] = {**BENCHMARKS[setup.quantity], metric: _shown(study.benchmark_error)}
    answer["ranked_by"] = metric
    answer["ranked_settings"] = _table([
        {
            "rank": None if one.check_error is None else position,
            "method": one.method,
            "settings": settings_text(one.settings),
            f"tuning_{metric}": one.tuning_error,
            metric: one.check_error,
            **_comparisons(one),
        }
        for position, one in enumerate(rows, 1)
    ])
    answer["tuning_plan"] = {
        **_points(study),
        "horizon_bars": setup.horizon,
        **_search_facts([study], plan, automatic),
    }
    answer["analysis_time_window"] = study.window
    if full:
        answer["tried_settings"] = _table([
            {
                "method": one.method, "settings": settings_text(one.settings), f"tuning_{metric}": one.tuning_error,
                "error": _problem(one.tuning, one.tuning_error),
            }
            for tried in study.tried.values()
            for one in sorted(tried, key=lambda one: math.inf if one.tuning_error is None else one.tuning_error)
        ])
        if study.history_quality:
            answer["history_quality"] = study.history_quality
    return _finish(answer, study, [*warnings, *study.warnings], full)


def hints_answer(
    studies: List[Study],
    plan: SearchPlan,
    refused: Mapping[str, Mapping[str, Any]],
    *,
    automatic: List[str],
    warnings: List[str],
    detail: Any,
    top_n: int,
) -> Dict[str, Any]:
    """Answer a search over several timeframes.

    Errors of different timeframes cannot be compared, because prices move
    further on longer ones. The error in relation to the benchmark can.
    """
    first = studies[0]
    setup = first.setup
    ranked = sorted(
        ((one, study) for study in studies for one in study.choices), key=lambda pair: pair[0].error_vs_benchmark,
    )
    statuses = [_status(study) for study in studies]
    success = any(status["success"] for status in statuses)
    complete = not refused and all(status["status"] == "complete" for status in statuses)
    answer: Dict[str, Any] = {
        **(statuses[0] if not success else {"success": True, "status": "complete" if complete else "partial"}),
        "symbol": setup.symbol,
        **({"symbol_requested": setup.alias} if setup.alias else {}),
        "quantity": setup.quantity,
    }
    if ranked:
        choice = _recommendation(ranked)
        # If nothing beats the benchmark, it is luck which timeframe comes first.
        answer["recommendation"] = {
            **({"timeframe": _leader(ranked)[0].timeframe} if choice["beats_benchmark"] else {}), **choice,
        }
    answer["benchmark"] = dict(BENCHMARKS[setup.quantity])
    answer["ranked_by"] = "error_vs_benchmark_pct"
    answer["hints"] = _table([
        {
            "rank": position,
            "timeframe": one.timeframe,
            "method": one.method,
            "settings": settings_text(one.settings),
            **_comparisons(one),
        }
        for position, (one, _) in enumerate(ranked[:top_n], 1)
    ])
    answer["tuning_plan"] = {
        "metric": first.metric,
        "horizon_bars": setup.horizon,
        "combinations_ranked": len(ranked),
        **_search_facts(studies, plan, automatic),
    }
    answer["timeframes"] = [
        {"timeframe": study.setup.timeframe, **_points(study), **{key: study.window[key] for key in ("tuning_start", "check_start", "check_end")}}
        for study in studies
    ]
    warnings = [
        *warnings,
        *(f"{study.setup.timeframe}: {text}" for study in studies for text in study.warnings),
        *(f"{timeframe} was left out: {problem['error']}" for timeframe, problem in refused.items()),
    ]
    full = normalize_output_verbosity_detail(detail, default="compact") == "full"
    if full:
        answer["tried_settings"] = _table([
            {
                "timeframe": one.timeframe, "method": one.method, "settings": settings_text(one.settings),
                f"tuning_{first.metric}": one.tuning_error, first.metric: one.check_error,
                "error": _problem(one.tuning, one.tuning_error) or _problem(one.check, one.check_error),
            }
            for study in studies for tried in study.tried.values() for one in tried
        ])
    return _finish(answer, first, warnings, full)


def _status(study: Study) -> Dict[str, Any]:
    """Whether every method has settings that work."""
    working = {one.method for one in study.choices}
    if working:
        return {"success": True, "status": "complete" if len(working) == len(study.tried) else "partial"}
    method, tried = next(iter(study.tried.items()))
    return {
        "success": False,
        "status": "failed",
        "error": f"No settings made a usable forecast. {method}: {_problem(tried[0].tuning)}",
        "error_code": "forecast_tuning_no_successful_settings",
    }


def _problem(run: Optional[MethodRun], error: Optional[float] = None) -> Optional[str]:
    """Why settings have no average error."""
    return str(run.failures[0]["error"]) if error is None and run is not None and run.failures else None


def _leader(ranked: Sequence[Choice]) -> Choice:
    """The best choice that beats the benchmark, or just the best one if none does."""
    return next((pair for pair in ranked if pair[0].versus_benchmark["verdict"] == "better"), ranked[0])


def _recommendation(ranked: Sequence[Choice]) -> Dict[str, Any]:
    """Name a method only if it beats the benchmark, as a backtest does, and say which settings to use."""
    best, study = _leader(ranked)
    row = {"method": best.method, **best.versus_benchmark}
    found = recommend(study.setup.quantity, [row], len(best.check.losses))  # The default settings can miss some.
    beats = found["beats_benchmark"]
    on_settings = _against_default(study, best) if beats or len(ranked) == 1 else _settings_to_keep(ranked)
    return {
        "method": found["method"],
        "params": best.settings if beats else {},
        "settings": "tuned" if beats and best.settings else "default",
        "beats_benchmark": beats,
        "explanation": f"{found['explanation']} {on_settings}",
    }


def _settings_to_keep(ranked: Sequence[Choice]) -> str:
    if tuned := [f"{one.method} on {one.timeframe} ({settings_text(one.settings)})" for one, _ in ranked if one.settings]:
        return f"Keep the default settings, except for {', '.join(tuned)}."
    if all(len(study.tried[one.method]) == 1 for one, study in ranked):
        return "No other settings were tried."
    return "Keep the default settings of all methods, because no others were reliably better."


def _against_default(study: Study, choice: Candidate) -> str:
    """Say why to use these settings of a method, and not others."""
    method, points, found = choice.method, study.check_points, choice.versus_default
    others, checked = study.tried[method][1:], study.finalists(method)[1:]
    if choice.settings and not found:
        return (
            f"{method} fails too often with its default settings. Of the others, {settings_text(choice.settings)} did best "
            f"at {points} later test points."
        )
    points = len(study.finalists(method)[0].check.losses)  # Where the default settings failed, nothing can be compared.
    if choice.settings:
        text = (
            f"With {settings_text(choice.settings)}, the errors of {method} were {-found['error_vs_benchmark_pct']:g}% "
            f"smaller at {points} later test points than with the default settings. {likely_luck(found['p_value'])}"
        )
        if len(checked) == 1:
            return text
        # In six such cases, the errors of the next 100 forecasts were 5% smaller on average, and not 11%.
        return f"{text} Expect less than that, because it is the best of {len(checked)} checked settings."
    if not study.spaces[method]:
        return f"By default, no other settings of {method} are tried."
    if not others:
        return f"There was no time to try other settings of {method}."
    keep, best = f"Keep the default settings of {method}, because", _best(checked)
    if checked and best is None:
        return f"{keep} the others failed at one of the later test points."
    if best is None:
        alike = any(one.tuning_error is not None for one in others)
        return f"{keep} {'the others made the same forecasts' if alike else 'no others made usable forecasts'}."
    gain, p_value = -(best.versus_default["error_vs_benchmark_pct"] or 0.0), best.versus_default["p_value"]
    other = f"the {'other choice' if len(others) == 1 else f'best of {len(others)} others'} ({settings_text(best.settings)})"
    if gain <= 0:
        return f"{keep} {other} made no smaller errors at {points} later test points."
    if p_value is not None and p_value <= SIGNIFICANCE:
        return f"{keep} {other} made only {gain:g}% smaller errors at {points} later test points, which is too little to matter."
    chance = "" if p_value is None else f" (p-value {p_value:.2g})"
    return f"{keep} luck can explain why {other} made {gain:g}% smaller errors at {points} later test points{chance}."


def _comparisons(candidate: Candidate) -> Dict[str, Any]:
    found = candidate.versus_benchmark
    return {
        "error_vs_default_pct": candidate.versus_default.get("error_vs_benchmark_pct"),
        "p_value_vs_default": candidate.versus_default.get("p_value"),
        "error_vs_benchmark_pct": found.get("error_vs_benchmark_pct"),
        "p_value": found.get("p_value"),
        "verdict": found["verdict"],
        "error": _problem(candidate.check, candidate.check_error),
    }


def _points(study: Study) -> Dict[str, Any]:
    return {"tuning_points": study.tuning_points, "check_points": study.check_points, "spacing_bars": study.spacing}


def _search_facts(studies: List[Study], plan: SearchPlan, automatic: List[str]) -> Dict[str, Any]:
    counts = {
        method: max(len(study.tried[method]) - 1 for study in studies if method in study.tried)
        for method in studies[0].tried
    }
    samplers = {SettingsSearch(space, plan).sampler for space in studies[0].spaces.values()} - {None}
    return {
        "settings_tried": counts,
        **({"sampler": samplers.pop(), "seed": plan.seed} if samplers else {}),
        **({"chosen_automatically": automatic} if automatic else {}),
    }


def _table(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Leave out columns that are empty in every row."""
    used = {key for row in rows for key, value in row.items() if value is not None}
    return [{key: _shown(value) for key, value in row.items() if key in used} for row in rows]


def _shown(value: Any) -> Any:
    return round_significant(value) if isinstance(value, float) else value


def _finish(answer: Dict[str, Any], study: Study, warnings: List[str], full: bool) -> Dict[str, Any]:
    setup, metric = study.setup, study.metric
    if setup.denoise:
        answer.update(denoise_used=setup.denoise, **zero_phase_note(setup.denoise))
    if warnings:
        answer["warnings"] = list(dict.fromkeys(warnings))
    answer["detail"] = "full" if full else "compact"
    units = backtest_units(setup.quantity)
    answer["units"] = reported_units(answer, {
        **{name: units[name] for name in (metric, "error_vs_benchmark_pct", "p_value")},
        f"tuning_{metric}": units[metric], "error_vs_default_pct": "percent", "p_value_vs_default": "probability",
    })
    return answer
