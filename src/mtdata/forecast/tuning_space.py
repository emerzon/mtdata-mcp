"""Which settings a search may try for each forecast method, and in which order.

The default ranges are narrow on purpose. In tests on past prices, a search over
one setting that matters found better values than a search over everything.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np

from ..shared.validators import unknown_mapping_keys_error
from ..utils.coercion import UNPARSED_BOOL, finite_real, parse_bool_like
from .exceptions import BacktestRefused
from .forecast_methods import get_forecast_method_names, get_method_param_types
from .forecast_registry import PRETRAINED_METHODS, get_available_forecast_methods
from .volatility_catalog import (
    GARCH_METHODS,
    VOLATILITY_METHODS,
    WINDOW_METHODS,
    setting_types,
)

Params = Dict[str, Any]

SamplerName = Literal["tpe", "random", "genetic"]


@dataclass(frozen=True)
class Choices:
    """A setting that takes one of a few values."""

    values: Tuple[Any, ...]

    @property
    def largest(self) -> Any:
        return self.values[0]


@dataclass(frozen=True)
class Range:
    """A number between two limits, which are included."""

    low: float
    high: float
    whole: bool = False
    # Try small and large values equally often.
    log: bool = False

    @property
    def values(self) -> Optional[range]:
        """All values, if there are not endlessly many."""
        return range(int(self.low), int(self.high) + 1) if self.whole else None

    @property
    def largest(self) -> Union[int, float]:
        return int(self.high) if self.whole else self.high

    def tidy(self, value: float) -> Union[int, float]:
        """Three digits are precise enough, and easier to read and to copy."""
        return int(round(value)) if self.whole else min(max(float(f"{value:.3g}"), self.low), self.high)


Space = Dict[str, Union[Choices, Range]]


def _whole(low: int, high: int, *, log: bool = False) -> Range:
    return Range(low, high, whole=True, log=log)


_YES_NO = Choices((True, False))
# Bars after which the pattern repeats. 1 stands for no pattern. With longer ones,
# some methods need minutes for a forecast.
_SEASONS = Choices((1, 5, 6, 8, 12, 24))
_NEURAL: Space = {
    "input_size": _whole(64, 256),
    "max_epochs": _whole(10, 50),
    "batch_size": _whole(16, 64),
    "learning_rate": Range(1e-4, 1e-2, log=True),
}
_CONTEXT: Space = {"context_length": _whole(250, 4000, log=True)}
_ARMA: Space = {"p": _whole(0, 2), "d": _whole(0, 1), "q": _whole(0, 2)}

_PRICE_SPACES: Dict[str, Space] = {
    # A day of bars from M15 to H4, and a week on D1. In 126 searches on 13 markets, the best of these had errors 0.9% above
    # those of the default setting later on. The best of 20 at even distances, which missed the day on H1, had 1.7%.
    "fourier_ols": {"seasonality": Choices((5, 6, 8, 12, 24, 48, 96))},
    "seasonal_naive": {"seasonality": _whole(2, 96)},
    "ses": {"alpha": Range(0.05, 1.0)},
    # The default is that the trend fades out.
    "holt": {"damped": Choices((False,))},
    "holt_winters_add": {"seasonality": Choices((5, 6, 8, 12, 24, 48)), "damped": _YES_NO},
    "holt_winters_mul": {"seasonality": Choices((5, 6, 8, 12, 24, 48)), "damped": _YES_NO},
    "arima": _ARMA,
    "sf_arima": {"order": Choices(([0, 1, 1], [1, 1, 0], [2, 1, 1], [2, 1, 2]))},
    "sarima": {**_ARMA, "P": _whole(0, 1), "Q": _whole(0, 1), "seasonality": Choices((4, 6, 12))},
    "analog": {"window_size": _whole(16, 64, log=True), "top_k": _whole(50, 400, log=True)},
    # How closely the trees may follow the past.
    "mlf_rf": {"min_samples_leaf": Range(0.01, 0.2, log=True)},
    "mlf_lightgbm": {
        "n_estimators": _whole(25, 400, log=True),
        "num_leaves": _whole(3, 31, log=True),
        "min_child_samples": _whole(20, 200, log=True),
    },
    # They decide themselves about a season, and left out the one that they were given in 412 of 430 price forecasts.
    **dict.fromkeys(("ets", "sf_ets", "sf_autoets", "skt_autoets"), {}),
    "sf_holt": {},  # takes the length of a season, but has none
    # Trying seasons took half of the time of a search, and found nothing better in 145 searches.
    **dict.fromkeys(("theta", "ensemble"), {}),
    **dict.fromkeys(("nhits", "nbeatsx", "tft", "patchtst"), _NEURAL),
    **dict.fromkeys(PRETRAINED_METHODS, _CONTEXT),
}
_VOLATILITY_SPACES: Dict[str, Space] = {
    "ewma": {"lambda_": Range(0.9, 0.995)},
    **dict.fromkeys(WINDOW_METHODS, {"window": _whole(10, 500, log=True)}),
    "realized_kernel": {"window": _whole(20, 500, log=True), "bandwidth": _whole(1, 10)},
    "har_rv": {"window_w": _whole(3, 8), "window_m": _whole(12, 30)},
    **dict.fromkeys(
        GARCH_METHODS, {"p": _whole(1, 2), "q": _whole(1, 2), "fit_bars": Choices((500, 1000, 2000))},
    ),
    "figarch": {"p": _whole(0, 1), "q": _whole(0, 1)},
    "arima": _ARMA,
    "sarima": {**_ARMA, "seasonality": Choices((6, 12, 24))},
    "ets": {"trend": Choices(("none", "add")), "damped": _YES_NO},
    "theta": {"proxy": Choices(("squared_return", "log_r2"))},
    "ensemble": {"aggregator": Choices(("mean", "median"))},
}


def default_space(method: str, quantity: str) -> Space:
    """What to try for a method if the user names no settings. Empty if it has none worth trying."""
    if quantity == "volatility":
        return dict(_VOLATILITY_SPACES.get(method, {}))
    if method in _PRICE_SPACES:
        return dict(_PRICE_SPACES[method])
    return {name: _SEASONS for name in ("season_length", "seasonality") if name in _settings_of(method, quantity)}


def _settings_of(method: str, quantity: str) -> Dict[str, str]:
    """The settings that a method knows, with their types."""
    return setting_types(method) if quantity == "volatility" else get_method_param_types(method)


def _methods_with(settings: Mapping[str, Any], methods: List[str], quantity: str) -> List[str]:
    """Those of the default methods that have all of these settings."""
    if found := [method for method in methods if settings.keys() <= _settings_of(method, quantity).keys()]:
        return found
    every = VOLATILITY_METHODS if quantity == "volatility" else get_available_forecast_methods()
    if others := [method for method in every if settings.keys() <= _settings_of(method, quantity).keys()]:
        remediation = f"Name methods that have them, such as {', '.join(others[:3])}."
    else:
        types = {method: _settings_of(method, quantity) for method in methods}
        if error := unknown_mapping_keys_error(settings, set().union(*types.values()), subject="search_space"):
            raise BacktestRefused(error)
        own = {method: {name: tried for name, tried in settings.items() if name in types[method]} for method in methods}
        example = json.dumps({method: found for method, found in own.items() if found}, default=str)
        remediation = f"Write them below the name of each method: {example}."
    raise BacktestRefused({
        "error": f"None of the default methods ({', '.join(methods)}) has all of these settings: {', '.join(settings)}.",
        "error_code": "unknown_parameter",
        "remediation": remediation,
    })


def read_search_space(raw: Any, methods: List[str], quantity: str, *, automatic: bool = False) -> Dict[str, Space]:
    """Return what to try for each method.

    ``raw`` maps setting names to what to try, for all methods, or the names of
    methods to such a map. Methods without an entry keep their default. If the
    methods are ``automatic``, those that do not have a wanted setting are left out.
    """
    spaces = {method: default_space(method, quantity) for method in methods}
    if not raw:
        return spaces
    if not isinstance(raw, Mapping):
        raise _invalid("search_space must be an object such as {\"seasonality\": {\"min\": 8, \"max\": 48}}.")
    by_name = {str(key).strip().lower(): key for key in raw}
    if by_name.keys() & set(VOLATILITY_METHODS if quantity == "volatility" else get_forecast_method_names()):
        if strangers := sorted(by_name.keys() - set(methods)):
            raise _invalid(f"search_space names {', '.join(strangers)}, which is not among the methods to tune.")
        given = {name: raw[key] for name, key in by_name.items()}
    else:
        given = dict.fromkeys(_methods_with(raw, methods, quantity) if automatic else methods, raw)
        spaces = {}
    for method, settings in given.items():
        if not isinstance(settings, Mapping):
            raise _invalid(f"search_space for {method} must be an object of settings.")
        types = _settings_of(method, quantity)
        spaces[method] = {
            str(name): _read_setting(f"{method}.{name}", spec, types.get(str(name), "")) for name, spec in settings.items()
        }
    return spaces


def _invalid(message: str) -> BacktestRefused:
    return BacktestRefused({
        "error": message,
        "error_code": "invalid_search_space",
        "remediation": (
            "Give each setting a list of values to choose from, or limits such as "
            "{\"min\": 8, \"max\": 48, \"type\": \"int\"}. A single value keeps the setting fixed."
        ),
    })


def _read_setting(path: str, spec: Any, declared: str) -> Union[Choices, Range]:
    """Read a list of values, a range, or one fixed value of a setting with this type."""
    if isinstance(spec, Mapping):
        if unknown := sorted(set(map(str, spec)) - {"type", "min", "max", "log", "choices"}):
            raise _invalid(f"{path} has unknown entries: {', '.join(unknown)}.")
        if "choices" not in spec:
            return _read_range(path, spec, declared)
        spec = spec["choices"]
        if not isinstance(spec, (list, tuple)):
            raise _invalid(f"{path}.choices must be a list.")
    if isinstance(spec, (list, tuple)):
        if not spec:
            raise _invalid(f"{path} needs at least one value.")
        return Choices(tuple(spec))
    return Choices((spec,))


def _read_range(path: str, spec: Mapping[str, Any], declared: str) -> Range:
    low, high = finite_real(spec.get("min")), finite_real(spec.get("max"))
    if low is None or high is None or low > high:
        raise _invalid(f"{path} needs min and max as numbers, with min not above max.")
    whole = low == int(low) and high == int(high)
    # A weight from 0 to 1 means the numbers between them. If both kinds are allowed, whole ones are counts.
    decimals = not whole or ("float" in declared and "int" not in declared)
    kind = str(spec.get("type") or ("float" if decimals else "int")).strip().lower()
    if kind not in ("int", "float") or (kind == "int" and not whole):
        raise _invalid(f"{path}.type must be int, with whole numbers as limits, or float.")
    log = parse_bool_like(spec.get("log", False))
    if log is UNPARSED_BOOL or (log and low <= 0):
        raise _invalid(f"{path}.log must be true or false, and needs a min above 0.")
    return Range(low, high, whole=kind == "int", log=log)


def settings_text(settings: Mapping[str, Any]) -> str:
    """Write settings in the form that ``--params`` takes."""
    if not settings:
        return "default"
    return " ".join(
        f"{name}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'), default=str)}"
        for name, value in settings.items()
    )


def number_of_settings(space: Space) -> float:
    """How many different settings there are."""
    values = [setting.values for setting in space.values()]
    return math.prod(math.inf if found is None else len(found) for found in values)


def extremes(space: Space) -> List[Params]:
    """Settings among which one needs the longest history: the largest numbers, with each choice once."""
    largest = {name: setting.largest for name, setting in space.items()}
    others = [
        {**largest, name: value}
        for name, setting in space.items() if isinstance(setting, Choices)
        for value in setting.values[1:]
    ]
    return [largest, *others]


@dataclass(frozen=True)
class SearchPlan:
    """How to look for better settings."""

    trials: int
    sampler: SamplerName = "tpe"
    seed: int = 42
    # Search time for all methods together.
    seconds: Optional[float] = None
    # For the genetic sampler only.
    population: int = 10
    crossover_rate: float = 0.6
    mutation_rate: Optional[float] = None


# So many settings are drawn at random before tpe can learn from their errors.
_RANDOM_TRIES = 10


class SettingsSearch:
    """Proposes settings one after the other. ``learn`` tells it how good the last ones were."""

    def __init__(self, space: Space, plan: SearchPlan) -> None:
        self.space = space
        self.plan = plan
        self._error: Optional[float] = None

    @property
    def sampler(self) -> Optional[SamplerName]:
        """What chooses the settings. None if all are tried, or a single number at even distances."""
        plan = self.plan
        if number_of_settings(self.space) <= plan.trials or (plan.sampler != "genetic" and self._single_number()):
            return None
        return "random" if plan.sampler == "tpe" and plan.trials <= _RANDOM_TRIES else plan.sampler

    def _single_number(self) -> Optional[str]:
        """The name of the only setting that varies, if it is a number between two limits."""
        varying = [name for name, setting in self.space.items() if setting.values is None or len(setting.values) > 1]
        return varying[0] if len(varying) == 1 and isinstance(self.space[varying[0]], Range) else None

    def learn(self, error: Optional[float]) -> None:
        """Take the error of the last settings, or None if they failed."""
        self._error = error

    def __iter__(self) -> Iterator[Params]:
        if self.sampler:
            yield from self._guided_settings()
        elif number_of_settings(self.space) <= self.plan.trials:
            yield from self._all_settings()
        else:
            yield from self._evenly_spread()

    def _all_settings(self) -> Iterator[Params]:
        if self.space:
            for values in itertools.product(*(setting.values or () for setting in self.space.values())):
                yield dict(zip(self.space, values, strict=True))

    def _evenly_spread(self) -> Iterator[Params]:
        """Try a single number at even distances. The first tries already cover the whole range, if the time ends early.

        In 35 searches on past data, the best one had errors 3.7% above those of the default setting later on, and the
        best one of tpe 4.9%.
        """
        name, trials = str(self._single_number()), self.plan.trials
        number, spread = self.space[name], np.geomspace if self.space[name].log else np.linspace
        values = spread(number.low, number.high, trials) if trials > 1 else spread(number.low, number.high, 3)[1:2]
        order = sorted(range(trials), key=lambda position: f"{position:09b}"[::-1])
        for value in dict.fromkeys(number.tidy(values[position]) for position in order):
            yield {other: value if other == name else setting.values[0] for other, setting in self.space.items()}

    def _guided_settings(self) -> Iterator[Params]:
        import optuna
        from optuna.distributions import FloatDistribution, IntDistribution

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(sampler=self._sampler())
        distributions = {}
        for name, setting in self.space.items():
            if isinstance(setting, Choices):
                # The position stands for the value, which can be of any type.
                distributions[name] = optuna.distributions.CategoricalDistribution(range(len(setting.values)))
            elif setting.whole:
                distributions[name] = IntDistribution(int(setting.low), int(setting.high), log=setting.log)
            else:
                distributions[name] = FloatDistribution(setting.low, setting.high, log=setting.log)
        for _ in range(self.plan.trials):
            trial = study.ask(distributions)
            self._error = None
            yield {
                name: setting.values[number] if isinstance(setting, Choices) else setting.tidy(number)
                for name, setting in self.space.items() for number in (trial.params[name],)
            }
            if self._error is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(trial, self._error)

    def _sampler(self) -> Any:
        from optuna.samplers import NSGAIISampler, RandomSampler, TPESampler

        plan = self.plan
        if plan.sampler == "genetic":
            return NSGAIISampler(
                population_size=plan.population, crossover_prob=plan.crossover_rate, mutation_prob=plan.mutation_rate,
                seed=plan.seed,
            )
        if plan.sampler == "random":
            return RandomSampler(seed=plan.seed)
        return TPESampler(seed=plan.seed, n_startup_trials=_RANDOM_TRIES)
