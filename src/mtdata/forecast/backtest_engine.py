"""Make forecasts at past points in time, from the bars that were known then.

Every method forecasts from the same past bars, sees nothing that came later, and
gets the history that a live forecast would get.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..services.data_service import (
    NoHistory,
    history_with_warmup,
    note_late_start,
    too_many_bars,
)
from ..services.data_service.query import _parse_fetch_datetime_arg
from ..shared.constants import (
    LONGEST_CLOSURE_SECONDS,
    MAX_BARS_PER_READ,
    MAX_HISTORY_BARS,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ..shared.validators import invalid_timeframe_error
from ..utils.coercion import finite_real
from ..utils.denoise import normalize_denoise_spec as _normalize_denoise_spec
from ..utils.time import bar_close_epoch, format_epoch_utc
from .backtest_anchors import (
    MOST_EXTRA_SPACING,
    bars_of_a_day,
    find_explicit_anchors,
    read_explicit_anchors,
    rolling_anchors,
)
from .backtest_runs import FailedTest, MethodRun, forecast_path
from .backtest_scores import BENCHMARKS
from .common import fetch_history as _fetch_history
from .common import log_returns_from_prices, resolve_forecast_symbol
from .exceptions import BacktestRefused
from .forecast import forecast
from .forecast_engine import feature_capability_error
from .forecast_registry import is_slow_method, license_notes
from .forecast_validation import (
    canonicalize_forecast_methods,
    forecast_parameter_error,
    remap_params_per_method,
)
from .gpu_runtime import cleanup_forecast_gpu_runtime, forecast_methods_may_use_gpu
from .lookback import FEWEST_TRAINING_BARS, default_training_bars
from .price_range import bars_for_range
from .requests import validate_backtest_spacing
from .volatility import (
    forecast_volatility,
    loaded_volatility_bars,
    volatility_bars_needed,
)
from .volatility_catalog import (
    VOLATILITY_METHODS,
    har_lookback_error,
    listed_methods,
    unknown_params_error,
)

Params = Dict[str, Any]
# A method with its settings.
Wanted = Tuple[str, Params]

# With fewer test points, the best method of the test is often a worse choice
# than assuming that the price stays where it is.
DEFAULT_STEPS = 50
# For methods that need about half a second or more per forecast.
DEFAULT_SLOW_STEPS = 10
_FOUR_WEEKS = 28 * 86_400
_VOLATILITY_BENCHMARK: Wanted = (str(BENCHMARKS["volatility"]["method"]), {})
# What a price forecast says about its model and its history.
_FORECAST_NOTES = ("params_used", "history_sample_ok", "recommended_history_bars")


@dataclass(frozen=True)
class BacktestSetup:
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
    # Chance of a price outside the range, if the ranges are tested, too.
    ci_alpha: Optional[float] = None
    # How often the automatic number of test points is needed, or another number.
    rounds: int = 1
    automatic_steps: Optional[int] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def slow_methods(self) -> List[str]:
        return [method for method, params in self.params.items() if is_slow(method, params, self.quantity)]

    @property
    def default_steps(self) -> int:
        """Automatic number of test points."""
        return self.automatic_steps or self.rounds * (DEFAULT_SLOW_STEPS if self.slow_methods else DEFAULT_STEPS)


def is_slow(method: str, params: Params, quantity: str) -> bool:
    """Whether a forecast with these settings takes about half a second or more."""
    if quantity != "volatility":
        return any(is_slow_method(name) for name in (method, *listed_methods(params.get("methods"))))
    # sarima takes 0.1 s without a season, 0.3 s with one of 12 bars, and 1.0 to 1.4 s with 24.
    order = params.get("seasonal_order")
    season = order[-1] if isinstance(order, (list, tuple)) and order else params.get("seasonality")
    return method == "sarima" and (finite_real(season) or 0) > 12


def read_setup(
    symbol: str,
    timeframe: str,
    horizon: int,
    quantity: str,
    methods: List[str],
    *,
    params: Optional[Params] = None,
    params_per_method: Optional[Dict[str, Params]] = None,
    anchors: Optional[List[str]] = None,
    denoise: Any = None,
    **settings: Any,
) -> BacktestSetup:
    """Check everything that can be checked without prices."""
    if timeframe not in TIMEFRAME_MAP:
        raise BacktestRefused({"error": invalid_timeframe_error(timeframe, TIMEFRAME_MAP)})
    if not anchors:
        try:
            validate_backtest_spacing(steps=settings["steps"], spacing=settings["spacing"], horizon=horizon)
        except ValueError as exc:
            raise BacktestRefused({"error": str(exc)}) from None

    names = read_methods(methods, quantity)
    own, error = remap_params_per_method(params_per_method, names)
    if error is not None:
        raise BacktestRefused(error)
    warnings = []
    if unused := sorted(set(own) - set(names)):
        warnings.append(f"params_per_method has settings for {', '.join(unused)}, which the test does not include.")
    by_method = {method: {**(params or {}), **(own.get(method) or {})} for method in names}
    for method, values in by_method.items():
        if quantity == "volatility":
            _set_volatility_lookback(method, values, settings["lookback"])
        check_params(method, values, quantity)
    if quantity != "volatility":
        warnings += license_notes(
            name for method, values in by_method.items() for name in (method, *listed_methods(values.get("methods")))
        )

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
    return BacktestSetup(
        symbol=symbol, alias=alias, timeframe=timeframe, horizon=int(horizon), quantity=quantity, params=by_method,
        anchors=read_explicit_anchors(anchors) if anchors else None, denoise=denoising, warnings=warnings, **settings,
    )


def read_methods(methods: List[str], quantity: str) -> List[str]:
    """Return the methods as the registry spells them."""
    names, error = canonicalize_forecast_methods(
        list(methods), valid_methods=list(VOLATILITY_METHODS) if quantity == "volatility" else None,
    )
    if error and error["error_code"] == "unsupported_method" and error["method"] in VOLATILITY_METHODS:
        error["error"] = f"{error['method']} forecasts volatility. Set quantity=volatility to test it."
    if error is not None or not names:
        raise BacktestRefused(error or {"error": "Name at least one method."})
    return names


def check_params(method: str, params: Mapping[str, Any], quantity: str) -> None:
    """Refuse names that the method does not know, because most methods would ignore them."""
    check = unknown_params_error if quantity == "volatility" else forecast_parameter_error
    if error := check(method, dict(params)):
        raise BacktestRefused(error)


def _set_volatility_lookback(method: str, params: Params, lookback: Optional[int]) -> None:
    """Pass the common lookback on to a method, unless it has another way to limit its history."""
    if error := har_lookback_error(method, params, lookback):
        raise BacktestRefused(error)
    if lookback is not None and params.setdefault("lookback", lookback) != lookback:
        raise BacktestRefused({
            "error": f"lookback={lookback} contradicts the lookback of {method}, which is {params['lookback']}.",
            "error_code": "conflicting_lookback",
        })


@dataclass(frozen=True)
class History:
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


def _load_history(setup: BacktestSetup, training: int) -> History:
    """Load the bars to forecast and ``training`` bars before the first of them."""
    fewest = setup.lookback or FEWEST_TRAINING_BARS
    horizon = setup.horizon

    def fetch(count: int, **bounds: Any) -> pd.DataFrame:
        return _fetch_history(setup.symbol, setup.timeframe, count, **bounds)

    try:
        if setup.anchors is not None:
            count, end = _span_of_anchors(setup, setup.anchors[1])
            wanted = min(count + training, MAX_HISTORY_BARS)
            bars, first = fetch(wanted, end=end), 0
            if count > len(bars) >= MAX_HISTORY_BARS and bars["time"].iloc[0] > min(setup.anchors[1]):
                raise too_many_bars("The period from the first to the last test point has")
            _note_the_start(bars, len(bars) < wanted)
        else:
            most = horizon + (MOST_EXTRA_SPACING if TIMEFRAME_SECONDS[setup.timeframe] < 86_400 else 0)
            count = ((setup.steps or setup.default_steps) - 1) * (setup.spacing or most) + horizon
            bars, first = history_with_warmup(fetch, count, training, start=setup.start, end=setup.end)
            _note_the_start(bars, first < training)
            note_late_start(bars, setup.start, setup.timeframe)
            if setup.start and first < fewest:
                note = (
                    f"The first {fewest - first} bars of the period are only learned from, because the broker has no earlier bars."
                )
                bars.attrs["warnings"] = [*bars.attrs.get("warnings", ()), note]
    except (NoHistory, RuntimeError) as exc:
        raise BacktestRefused({"error": str(exc), "error_code": "history_unavailable"}) from exc

    spacing = None
    if setup.anchors is not None:
        times = bars["time"].to_numpy(dtype=float) if len(bars) else np.empty(0)
        anchors = find_explicit_anchors(
            *setup.anchors, times, horizon=horizon, fewest_bars=fewest,
        )
    else:
        anchors, spacing = rolling_anchors(
            max(first, fewest) - 1, len(bars) - 1 - horizon, horizon=horizon, steps=setup.steps,
            spacing=setup.spacing, default_steps=setup.default_steps, fill=setup.start is not None,
            bars_per_day=bars_of_a_day(bars["time"], setup.timeframe),
        )
        if setup.start is None and (unused := anchors[0] + 1 - training) > 0:
            attrs = bars.attrs
            bars, anchors = bars.iloc[unused:].reset_index(drop=True), [anchor - unused for anchor in anchors]
            bars.attrs = attrs
    return History(bars, anchors, spacing, horizon, setup.timeframe)


def _note_the_start(bars: pd.DataFrame, complete: bool) -> None:
    """Remember if these are all bars that MT5 has or that anybody needs, so that no forecast asks for older ones.

    If the newest bars are missing, it is still loading, and there may be more.
    """
    bars.attrs["no_older_bars"] = complete and bars.attrs.get("newest_bars_missing") != "many"


def _span_of_anchors(setup: BacktestSetup, epochs: List[float]) -> Tuple[int, Optional[str]]:
    """Most bars from the first wanted test point to the end of the last horizon, and that end."""
    seconds = TIMEFRAME_SECONDS[setup.timeframe]
    # A market can close for days, and stocks trade for only a few hours of the day.
    until = min(max(epochs) + 6 * (setup.horizon + 1) * seconds + LONGEST_CLOSURE_SECONDS, time.time())
    end = format_epoch_utc(until)
    if setup.end:
        bound, problem = _parse_fetch_datetime_arg(setup.end, timeframe=setup.timeframe, end_bound=True)
        if bound is None:
            raise BacktestRefused({"error": str(problem)})
        if bound.timestamp() < until:
            until, end = bound.timestamp(), setup.end
    return max(math.ceil((until - min(epochs)) / seconds), 0) + 1, end


class PastForecasts(ABC):
    """Lets any method forecast at the test points of a history."""

    # The simplest forecast at every test point.
    benchmark: MethodRun

    def __init__(self, setup: BacktestSetup, history: History) -> None:
        self.setup = setup
        self.history = history

    @abstractmethod
    def _add(self, run: MethodRun, anchor: int, named: Dict[str, Any], method: str, params: Params) -> None:
        """Forecast from one test point, and add the forecast to the run."""

    def run(
        self, method: str, params: Params, anchors: Optional[Iterable[int]] = None, *, most_failures: float = math.inf
    ) -> MethodRun:
        """Forecast from all test points, or from some of them, until more than ``most_failures`` have failed."""
        run = MethodRun()
        for anchor in self.history.anchors if anchors is None else anchors:
            named = {"anchor": self.history.label(anchor)}
            try:
                self._add(run, anchor, named, method, params)
            except Exception as exc:  # a model that fails is a result, too
                run.fail(anchor, named, exc)
                if len(run.failures) > most_failures:
                    break
        return run


@contextmanager
def past_forecasts(setup: BacktestSetup, wanted: Iterable[Wanted]) -> Iterator[PastForecasts]:
    """Load the history that the wanted methods and settings need, once for all of them."""
    wanted = list(wanted)
    uses_gpu = any(forecast_methods_may_use_gpu([method], params=params) for method, params in wanted)
    try:
        if setup.quantity == "volatility":
            needed = _volatility_bars(setup, wanted)
            history = _load_history(setup, needed[setup.timeframe])
            with loaded_volatility_bars(setup.symbol, _volatility_frames(setup, history, needed)):
                yield _VolatilityForecasts(setup, history)
        else:
            try:
                training = max(_known_bars(setup, method, params) for method, params in wanted)
            except ValueError as exc:
                raise BacktestRefused({"error": str(exc)}) from exc
            yield _PriceForecasts(setup, _load_history(setup, training))
    finally:
        if uses_gpu:
            cleanup_forecast_gpu_runtime(clear_model_cache=True)


def _training_bars(setup: BacktestSetup, method: str, params: Params) -> int:
    return setup.lookback or default_training_bars(method, setup.horizon, setup.timeframe, params)


def _known_bars(setup: BacktestSetup, method: str, params: Params) -> int:
    """Bars that a forecast gets. Its range can reach further back than the method."""
    training = _training_bars(setup, method, params)
    return training if setup.ci_alpha is None else max(training, bars_for_range(TIMEFRAME_SECONDS[setup.timeframe]))


class _PriceForecasts(PastForecasts):
    """Forecasts of prices or returns. The benchmark is the last price."""

    def __init__(self, setup: BacktestSetup, history: History) -> None:
        super().__init__(setup, history)
        self.benchmark = MethodRun()
        # What each forecast is compared with, or why the prices of a test point cannot be used.
        self._targets: Dict[int, Any] = {}
        returns = setup.quantity == "return"
        for anchor in history.anchors:
            named = {"anchor": history.label(anchor)}
            try:
                closes = history.path(anchor)
                target = self._targets[anchor] = {
                    "actual": log_returns_from_prices(closes) if returns else closes[1:],
                    "times": [history.label(bar) for bar in range(anchor + 1, anchor + 1 + setup.horizon)],
                    "last_close": closes[0],
                    "returns": returns,
                }
                unchanged = np.zeros(setup.horizon) if returns else np.full(setup.horizon, closes[0])
                self.benchmark.add_path(anchor, named, unchanged, **target)
            except ValueError as exc:
                self._targets[anchor] = exc
                self.benchmark.fail(anchor, named, exc)

    def _add(self, run: MethodRun, anchor: int, named: Dict[str, Any], method: str, params: Params) -> None:
        setup, history = self.setup, self.history
        known = history.bars.iloc[max(0, anchor + 1 - _known_bars(setup, method, params)):anchor + 1]
        named["training_bars_used"] = min(len(known), _training_bars(setup, method, params))
        target = self._targets[anchor]
        if isinstance(target, Exception):
            raise target
        result = forecast(
            symbol=setup.symbol,
            timeframe=setup.timeframe,  # type: ignore[arg-type]
            method=method,  # type: ignore[arg-type]
            horizon=setup.horizon,
            lookback=setup.lookback,
            as_of=history.cutoff(anchor),
            params=params or None,
            quantity=setup.quantity,  # type: ignore[arg-type]
            denoise=setup.denoise,  # type: ignore[arg-type]
            features=setup.features,
            dimred_method=setup.dimred_method,
            dimred_params=setup.dimred_params,
            ci_alpha=setup.ci_alpha,
            prefetched_df=known,
            model_cache="ephemeral",
        )
        path = forecast_path(result, "forecast_return" if target["returns"] else "forecast_price", setup.horizon)
        if setup.features:
            named["feature_usage"] = run.check_features(result, setup.horizon)
        named.update((key, result[key]) for key in _FORECAST_NOTES if key in result)
        if setup.ci_alpha is not None:
            named.update((key, result[key]) for key in ("lower_price", "upper_price") if key in result)
        run.add_path(anchor, named, path, **target)


class _VolatilityForecasts(PastForecasts):
    """Forecasts of volatility. The benchmark is the default method as it comes."""

    @cached_property
    def benchmark(self) -> MethodRun:
        as_it_comes = _VolatilityForecasts(replace(self.setup, denoise=None), self.history)
        return super(_VolatilityForecasts, as_it_comes).run(*_VOLATILITY_BENCHMARK)

    def run(
        self, method: str, params: Params, anchors: Optional[Iterable[int]] = None, *, most_failures: float = math.inf
    ) -> MethodRun:
        if (method, params) == _VOLATILITY_BENCHMARK and anchors is None and self.setup.denoise is None:
            return self.benchmark
        return super().run(method, params, anchors, most_failures=most_failures)

    def _add(self, run: MethodRun, anchor: int, named: Dict[str, Any], method: str, params: Params) -> None:
        setup, history = self.setup, self.history
        closes = history.path(anchor)
        result = forecast_volatility(
            symbol=setup.symbol, timeframe=setup.timeframe, horizon=setup.horizon,  # type: ignore[arg-type]
            method=method, params=params or None, as_of=history.cutoff(anchor), denoise=setup.denoise, detail="full",  # type: ignore[arg-type]
        )
        run.add_volatility(anchor, named, result, closes, setup.horizon)


def _volatility_bars(setup: BacktestSetup, wanted: Iterable[Wanted]) -> Dict[str, int]:
    """Bars that a single forecast needs at most, by timeframe."""
    needed = {setup.timeframe: FEWEST_TRAINING_BARS}
    for method, params in (_VOLATILITY_BENCHMARK, *wanted):
        bars = volatility_bars_needed(
            symbol=setup.symbol, timeframe=setup.timeframe, horizon=setup.horizon, method=method, params=params,
        )
        for timeframe, count in bars.items():
            needed[timeframe] = max(count, needed.get(timeframe, 0))
    return needed


def _volatility_frames(setup: BacktestSetup, history: History, needed: Mapping[str, int]) -> Dict[str, pd.DataFrame]:
    """Load all bars once that the forecasts will ask for, by timeframe."""
    frames = {setup.timeframe: history.bars}
    first, last = (bar_close_epoch(history.times[history.anchors[end]], setup.timeframe) for end in (0, -1))
    for timeframe, count in needed.items():
        if timeframe == setup.timeframe:
            continue
        # The count is that of a market that never closes, so it tells how far back the first forecast reaches.
        start = first - count * TIMEFRAME_SECONDS[timeframe]
        try:
            bars = _short_bars(setup.symbol, timeframe, start, last)
        except NoHistory:
            bars = history.bars.iloc[:0]  # The forecasts then say so, and nobody asks again.
        except RuntimeError:
            continue  # Every forecast then loads its own bars and reports what is wrong.
        if bars is None:
            raise BacktestRefused({
                "error": (
                    f"The test needs more than {MAX_BARS_PER_READ:,} {timeframe} bars for har_rv, from "
                    f"{format_epoch_utc(start)[:10]} to {format_epoch_utc(last)[:10]}. mtdata loads at most that many, because "
                    "the terminal answers no program while it downloads old ones."
                ),
                "error_code": "history_request_too_large",
                # Tuning always tries the default settings, too.
                "remediation": "Use fewer steps or a smaller spacing. In a backtest, a longer rv_timeframe for har_rv helps, too.",
            })
        _note_the_start(bars, True)
        frames[timeframe] = bars
    return frames


def _short_bars(symbol: str, timeframe: str, start: float, end: float) -> Optional[pd.DataFrame]:
    """Read the bars that HAR-RV measures with, or None if there are too many of them."""
    def read(since: float) -> pd.DataFrame:
        return _fetch_history(
            symbol, timeframe, MAX_BARS_PER_READ, start=format_epoch_utc(since), end=format_epoch_utc(end), range_selection="first_n",
        )

    count = (end - start) / TIMEFRAME_SECONDS[timeframe]
    if count > MAX_BARS_PER_READ:
        # Markets close at night and on weekends. The last weeks tell how many bars the whole period really has.
        count = len(read(end - _FOUR_WEEKS)) * (end - start) / _FOUR_WEEKS
    bars = read(start) if count <= MAX_BARS_PER_READ else None
    return None if bars is None or len(bars) == MAX_BARS_PER_READ else bars


def automatic_steps_warnings(setup: BacktestSetup, history: History) -> List[str]:
    """Explain an automatic number of test points that is lower than usual."""
    if setup.anchors is not None or setup.steps is not None:
        return []
    count = len(history.anchors)
    if count < setup.default_steps:
        where = "test period" if setup.start else "available history"
        fit = "one test point fits" if count == 1 else f"{count} test points, {history.spacing} bars apart, fit"
        return [f"Only {fit} into the {where}. More of them would give a clearer result."]
    if setup.slow_methods:
        return [
            f"Only {count} test points were used, because {', '.join(setup.slow_methods)} takes long. "
            "Set steps for a clearer result."
        ]
    return []
