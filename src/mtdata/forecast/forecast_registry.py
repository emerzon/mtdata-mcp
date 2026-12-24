"""
Forecast method registry and metadata management.

Centralizes method definitions, requirements, and availability checking.
"""

import importlib as _importlib
import importlib.metadata as _importlib_metadata
import importlib.util as _importlib_util
from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type

from packaging.requirements import Requirement
from packaging.version import Version

from .interface import ForecastMethod

# Methods that need at most a few hundredths of a second per forecast, so that
# hundreds of historical forecasts stay affordable.
QUICK_METHODS = frozenset(
    {"naive", "drift", "seasonal_naive", "fourier_ols", "theta", "ses", "holt", "mc_gbm"}
)

# Models that need no training, only a download. The first one is the default among them.
PRETRAINED_METHODS = ("chronos3", "chronos2", "chronos_bolt", "timesfm", "timesfm3", "timestral")

# Methods that can need seconds per forecast. The first three only do if the history
# repeats every day.
_SLOW_METHODS = frozenset({"sarima", "sf_autoarima", "skt_autoets", "statsforecast", "mlforecast", "sktime"})
_SLOW_CATEGORIES = frozenset({"neural", "pretrained"})


class ForecastRegistry:
    """Registry for forecasting methods."""

    _methods: Dict[str, Type[ForecastMethod]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a forecast method class.

        Registering two *different* classes under the same name is almost
        always a mistake (a copy-paste name clash or an accidental shadow) and
        would silently drop the earlier method, so it raises instead. Re-running
        the same registration (e.g. a re-imported module) is a no-op.
        """
        def decorator(method_cls: Type[ForecastMethod]):
            existing = cls._methods.get(name)
            if existing is method_cls:
                return method_cls
            if existing is not None and existing is not method_cls:
                raise ValueError(
                    f"Forecast method '{name}' is already registered to "
                    f"'{existing.__name__}'; refusing to overwrite it with "
                    f"'{method_cls.__name__}'."
                )
            cls._methods[name] = method_cls
            _cached_forecast_methods_snapshot.cache_clear()
            return method_cls
        return decorator

    @classmethod
    def get(cls, name: str) -> ForecastMethod:
        """Get an instance of a registered forecast method."""
        _ensure_registry_loaded()
        if name not in cls._methods:
            raise ValueError(f"Unknown method: {name}")
        return cls._methods[name]()

    @classmethod
    def get_class(cls, name: str) -> Type[ForecastMethod]:
        """Get the class of a registered forecast method."""
        _ensure_registry_loaded()
        if name not in cls._methods:
            raise ValueError(f"Unknown method: {name}")
        return cls._methods[name]

    @classmethod
    def get_all_method_names(cls) -> List[str]:
        """Get all available forecast method names from the registered classes."""
        _ensure_registry_loaded()
        return sorted(cls._methods.keys())

    @classmethod
    def get_method_info(cls, name: str) -> Dict[str, Any]:
        """Return capability metadata for a single registered method."""
        inst = cls.get(name)
        return {
            "name": name,
            "category": inst.category,
            "supports_training": inst.supports_training,
            "supports_historical_exog": bool(
                getattr(inst, "supports_historical_exog", False)
            ),
            "supports_future_exog": bool(
                getattr(inst, "supports_future_exog", False)
            ),
            "train_supports_cancel": inst.train_supports_cancel,
            "train_supports_progress": inst.train_supports_progress,
            "training_category": inst.training_category,
        }

DEFAULT_METHOD_SUPPORTS: Dict[str, bool] = {
    "price": True,
    "return": True,
    "volatility": False,
    "ci": False,
}
METHOD_DESCRIPTIONS: Dict[str, str] = {
    "arima": "ARIMA statistical model for autoregressive, differenced, moving-average forecasts.",
    "sarima": "Seasonal ARIMA model for trend, autocorrelation, and repeating seasonal structure.",
    "drift": "Linear drift baseline that extrapolates the historical start-to-end slope.",
    "fourier_ols": "Fourier regression with optional trend for smooth seasonal cycles.",
    "naive": "Naive baseline that repeats the latest observed value.",
    "seasonal_naive": "Seasonal naive baseline that repeats the last observed seasonal cycle.",
    "theta": "Classical Theta method combining linear trend and exponential smoothing.",
    "holt": "Holt exponential smoothing with level and trend components.",
    "holt_winters_add": "Holt-Winters exponential smoothing with additive seasonality.",
    "holt_winters_mul": "Holt-Winters exponential smoothing with multiplicative seasonality.",
    "ses": "Simple exponential smoothing for level-only series without explicit trend.",
    "mlf_lightgbm": "MLForecast adapter using LightGBM regressors with lag features.",
    "mlf_rf": "MLForecast adapter using random forests with lag features.",
    "hmm_mc": "Simulated paths that switch between calm and wild market phases (hidden Markov model).",
    "mc_gbm": "Random walk with a trend and a volatility that you can assume (geometric Brownian motion).",
    "nbeatsx": "NeuralForecast NBEATSx deep model for exogenous-aware time-series forecasts.",
    "nhits": "NeuralForecast NHITS deep model for hierarchical interpolation forecasts.",
    "patchtst": "NeuralForecast PatchTST transformer model for patched time-series windows.",
    "tft": "NeuralForecast Temporal Fusion Transformer for multivariate sequence forecasts.",
}

_FORECAST_METHOD_MODULES = (
    "classical",
    "ets_arima",
    "statsforecast",
    "mlforecast",
    "pretrained",
    "neural",
    "sktime",
    "analog",
    "ensemble",
    "monte_carlo",
)
_OPTIONAL_FORECAST_METHOD_MODULES = frozenset(
    {
        "statsforecast",
        "mlforecast",
        "pretrained",
        "neural",
        "sktime",
    }
)
_LOADED_FORECAST_METHOD_MODULES: set[str] = set()
_FAILED_OPTIONAL_FORECAST_MODULES: Dict[str, str] = {}


def _build_forecast_methods_snapshot() -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    methods: List[Dict[str, Any]] = []
    categories: Dict[str, List[str]] = {}

    for method in ForecastRegistry.get_all_method_names():
        try:
            cls = ForecastRegistry.get_class(method)
            inst = cls()
        except Exception:
            continue

        supports = dict(inst.supports_features or DEFAULT_METHOD_SUPPORTS)
        supports["volatility"] = method in {"arima", "sarima", "ets", "theta"}
        requires = list(getattr(inst, "required_packages", []) or [])
        params = getattr(inst, "PARAMS", None)
        if not isinstance(params, list):
            params = []
        desc = _extract_description(cls, method)
        available, reqs = _check_requirements(method, requires)
        problem = _installation_problem(reqs) if available else None
        cat = str(getattr(inst, "category", "unknown") or "unknown").lower()

        entry = {
            "method": method,
            "category": cat,
            "available": bool(available) and problem is None,
            "requires": sorted(set(reqs)),
            "description": desc,
            "params": params,
            "supports": supports,
            "supports_historical_exog": bool(
                getattr(inst, "supports_historical_exog", False)
            ),
            "supports_future_exog": bool(
                getattr(inst, "supports_future_exog", False)
            ),
            "supports_training": bool(getattr(inst, "supports_training", False)),
            "training_category": str(getattr(inst, "training_category", "instant") or "instant"),
        }
        if problem:
            entry["unavailable_reason"] = problem
        methods.append(entry)
        categories.setdefault(cat, []).append(method)

    return methods, categories


@lru_cache(maxsize=1)
def _cached_forecast_methods_snapshot() -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Build registry metadata once until a method registration changes it."""
    return _build_forecast_methods_snapshot()


def get_forecast_methods_data() -> Dict[str, Any]:
    """Return metadata about available forecast methods and their requirements.

    This is derived from ForecastRegistry to avoid drift.
    """
    _ensure_registry_loaded()
    methods, categories = deepcopy(_cached_forecast_methods_snapshot())

    return {
        "methods": methods,
        "total": len(methods),
        "categories": categories,
    }


def get_forecast_method_availability_snapshot() -> Dict[str, bool]:
    """Return method availability derived from the registry-backed method snapshot."""
    _ensure_registry_loaded()
    methods, _ = _cached_forecast_methods_snapshot()
    return {
        str(method_def.get("method")): bool(method_def.get("available"))
        for method_def in methods
        if isinstance(method_def, dict) and method_def.get("method")
    }



def get_available_forecast_methods() -> tuple[str, ...]:
    """Return registered methods whose runtime requirements are available."""
    availability = get_forecast_method_availability_snapshot()
    return tuple(
        method
        for method in ForecastRegistry.get_all_method_names()
        if availability.get(method, False)
    )


def _extract_description(cls: Any, fallback: str) -> str:
    doc = getattr(cls, "__doc__", None)
    if isinstance(doc, str):
        line = doc.strip().splitlines()
        if line and line[0].strip():
            return line[0].strip()
    fallback_text = str(fallback)
    return METHOD_DESCRIPTIONS.get(fallback_text, fallback_text)


def _installation_problem(requires: List[str]) -> Optional[str]:
    """Why installed packages do not work, and the command that repairs them.

    Read from their metadata, because loading them takes seconds and can reserve memory on a GPU.
    """
    problems: List[str] = []
    repair: List[str] = []
    for text in requires:
        try:
            needed = Requirement(text)
            installed = _importlib_metadata.version(needed.name)
        except (ValueError, _importlib_metadata.PackageNotFoundError):
            continue
        if not needed.specifier.contains(installed, prereleases=True):
            problems.append(f"{needed.name} {installed} is installed, but {needed} is needed.")
            repair.append(f'"{needed}"')
        if needed.name == "chronos-forecasting" and (mismatch := _torchvision_mismatch()):
            problems.append(mismatch[0])
            repair.append(mismatch[1])
    return f"{' '.join(problems)} Run: python -m pip install --upgrade {' '.join(repair)}" if problems else None


def _torchvision_mismatch() -> Optional[Tuple[str, str]]:
    """Chronos loads torchvision if it is there, and fails if it was built for another torch."""
    try:
        torch, torchvision = (Version(_importlib_metadata.version(name)) for name in ("torch", "torchvision"))
        pins = [Requirement(text) for text in _importlib_metadata.requires("torchvision") or []]
    except (ValueError, _importlib_metadata.PackageNotFoundError):
        return None
    built_for = next((str(pin.specifier) for pin in pins if pin.name == "torch"), "")
    if not built_for.startswith("==") or built_for.startswith(f"=={torch.major}.{torch.minor}."):
        return None
    return (
        f"torchvision {torchvision} was built for torch {built_for[2:]}, but torch {torch} is installed.",
        f'torchvision "torch=={torch.public}"',
    )


@lru_cache(maxsize=1)
def _check_neuralforecast_runtime_support() -> Tuple[bool, List[str]]:
    """Check for the modern NeuralForecast API without importing torch."""
    try:
        if _importlib_util.find_spec("neuralforecast") is None:
            return False, ["neuralforecast>=1.0.0"]
    except Exception:
        return False, ["neuralforecast>=1.0.0"]

    try:
        version = _importlib_metadata.version("neuralforecast")
    except Exception:
        return True, []

    parts: List[int] = []
    for token in str(version).replace("-", ".").split("."):
        if not token.isdigit():
            break
        parts.append(int(token))
    if parts and tuple(parts[:2]) < (1, 0):
        return False, ["neuralforecast>=1.0.0"]
    return True, []


def _check_requirements(method: str, requires: List[str]) -> Tuple[bool, List[str]]:
    available = True
    reqs: List[str] = []
    seen: set[str] = set()
    for req in list(requires or []):
        name = str(req).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        reqs.append(name)

    module_name_overrides = {
        "scikit-learn": "sklearn",
        "chronos-forecasting": "chronos",
        "python-dotenv": "dotenv",
    }
    for req in list(reqs):
        name = str(req).strip()
        if not name:
            continue
        if name.lower().startswith("python "):
            continue
        for sep in (" @ ", ">=", "==", "<=", "~=", ">", "<"):
            if sep in name:
                name = name.split(sep, 1)[0].strip()
                break
        name = module_name_overrides.get(name, name)
        try:
            if _importlib_util.find_spec(name) is None:
                available = False
        except Exception:
            available = False

    extra_reqs: List[str] = []
    if method in ("nhits", "nbeatsx", "tft", "patchtst"):
        neural_ok, neural_reqs = _check_neuralforecast_runtime_support()
        if not neural_ok:
            available = False
            extra_reqs.extend(neural_reqs)
    for extra in extra_reqs:
        name = str(extra).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        reqs.append(name)

    return available, reqs


def _ensure_registry_loaded() -> None:
    """Ensure ForecastRegistry is populated by importing method modules."""
    base_package = f"{__package__}.methods"
    for module_name in _FORECAST_METHOD_MODULES:
        if module_name in _LOADED_FORECAST_METHOD_MODULES:
            continue
        if module_name in _FAILED_OPTIONAL_FORECAST_MODULES:
            continue
        try:
            _importlib.import_module(f"{base_package}.{module_name}")
        except ModuleNotFoundError as exc:
            if module_name not in _OPTIONAL_FORECAST_METHOD_MODULES:
                raise
            _FAILED_OPTIONAL_FORECAST_MODULES[module_name] = str(exc)
            continue
        except ImportError as exc:
            if module_name not in _OPTIONAL_FORECAST_METHOD_MODULES:
                raise
            _FAILED_OPTIONAL_FORECAST_MODULES[module_name] = str(exc)
            continue
        _LOADED_FORECAST_METHOD_MODULES.add(module_name)


def is_slow_method(method: str) -> bool:
    """Whether dozens of past forecasts with a method would take minutes."""
    try:
        return method in _SLOW_METHODS or ForecastRegistry.get(method).category in _SLOW_CATEGORIES
    except ValueError:
        return False


def license_notes(methods: Iterable[str]) -> List[str]:
    """What the licenses of downloaded models forbid, for the methods that use such a model."""
    _ensure_registry_loaded()
    notes = (getattr(ForecastRegistry._methods.get(name), "LICENSE_NOTE", None) for name in methods)
    return list(dict.fromkeys(note for note in notes if note))


__all__ = [
    "PRETRAINED_METHODS",
    "QUICK_METHODS",
    'ForecastRegistry',
    'get_available_forecast_methods',
    'get_forecast_methods_data',
    'get_forecast_method_availability_snapshot',
    'is_slow_method',
    'license_notes',
]
