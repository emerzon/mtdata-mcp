"""What a pattern request says about its search: settings of the detectors, smoothing and timeframes.

All of it is checked before the terminal is asked for bars. A wrong setting is an error, never a default in its place.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Set, get_args

import numpy as np

from ..patterns.classic import (
    ClassicDetectorConfig,
    validate_classic_detector_config,
)
from ..patterns.common import SMOOTHED
from ..patterns.elliott import ElliottWaveConfig, validate_elliott_wave_config
from ..patterns.ensemble import classic_engine_config_error
from ..patterns.fractal import (
    FractalDetectorConfig,
    validate_fractal_detector_config,
)
from ..patterns.harmonic import (
    HarmonicDetectorConfig,
    validate_harmonic_detector_config,
)
from ..shared.constants import TIMEFRAME_MAP
from ..shared.error_envelope import build_error_payload
from ..shared.validators import invalid_timeframe_error, unknown_mapping_keys_error
from ..utils.coercion import UNPARSED_BOOL, exact_integer, finite_real, parse_bool_like
from ..utils.denoise import normalize_denoise_spec
from .level_inputs import WrongSetting, whole_number
from .patterns_requests import PatternsDetectRequest
from .volume_profile import (
    _MAX_TICK_WINDOW_DAYS,
    _MAX_TICKS,
    VolumeProfileSourceLiteral,
)

MODES = ("candlestick", "classic", "harmonic", "elliott", "fractal")
_TIMEFRAMES = {"all": ("M30", "H1", "H4", "D1", "W1"), "elliott": ("H1", "H4", "D1")}
_DETECTORS = {
    "classic": (ClassicDetectorConfig, validate_classic_detector_config),
    "harmonic": (HarmonicDetectorConfig, validate_harmonic_detector_config),
    "elliott": (ElliottWaveConfig, validate_elliott_wave_config),
    "fractal": (FractalDetectorConfig, validate_fractal_detector_config),
}
# Settings that the tool uses itself, and those that do nothing in a scan of all modes
_OPTIONS = {"classic": {"native_multiscale", "native_scale_factors", "native_scales"}}
_OPTIONS_OF_ONE_MODE = {
    "classic": {"stock_bars_left", "stock_bars_right"},
    "elliott": {"scan_timeframes"},
    "fractal": {
        "volume_profile", "volume_profile_source", "volume_profile_tolerance_points",
        "volume_profile_max_tick_window_days", "volume_profile_max_ticks",
    },
}


class PatternsError(ValueError):
    """Why a request has no patterns to show. ``payload`` is the answer to it."""

    def __init__(
        self, problem: str, *, code: str = "invalid_parameter", payload: Optional[Dict[str, Any]] = None, **advice: Any
    ) -> None:
        super().__init__(problem)
        self.payload = payload or build_error_payload(problem, code=code, operation="patterns_detect", **advice)


@dataclass(frozen=True)
class ModeSettings:
    detector: Any = None
    options: Dict[str, Any] = field(default_factory=dict)


def read_settings(mode: str, config: Optional[Dict[str, Any]]) -> Dict[str, ModeSettings]:
    """The settings of every mode that is searched. With mode=all, a key belongs to each mode that knows it, or below
    the name of a mode to that one alone."""
    modes = MODES if mode == "all" else (mode,)
    known = {name: _known_keys(name, is_alone=mode != "all") for name in modes}
    shared = dict(config or {})
    own = {name: shared.pop(name, {}) for name in modes} if mode == "all" else {mode: {}}
    _refuse_unknown_keys("config", shared, set().union(*known.values(), modes if mode == "all" else ()))
    for name, section in own.items():
        _refuse_unknown_keys(f"config.{name}", section, known[name])
    return {
        name: _checked(name, {**{key: value for key, value in shared.items() if key in known[name]}, **own[name]})
        for name in modes
    }


def _known_keys(mode: str, *, is_alone: bool) -> Set[str]:
    detector = {entry.name for entry in fields(_DETECTORS[mode][0])} if mode in _DETECTORS else set()
    return detector | _OPTIONS.get(mode, set()) | (_OPTIONS_OF_ONE_MODE.get(mode, set()) if is_alone else set())


def _refuse_unknown_keys(subject: str, values: Any, known: Set[str]) -> None:
    if not isinstance(values, dict):
        raise PatternsError(f"{subject} must hold the settings of this mode, got {values!r}.")
    if problem := unknown_mapping_keys_error(values, known, subject=subject, error_code="unknown_config_key"):
        raise PatternsError(problem["error"], payload=problem)


def _checked(mode: str, values: Dict[str, Any]) -> ModeSettings:
    if mode not in _DETECTORS:
        return ModeSettings()
    make, problems_of = _DETECTORS[mode]
    detector = make()
    options = {key: value for key, value in values.items() if not hasattr(detector, key)}
    wrong = apply_settings(detector, {key: value for key, value in values.items() if key not in options})
    problems = [f"{key} cannot be {values[key]!r}" for key in wrong] or problems_of(detector) or _option_problems(options)
    if problems:
        raise PatternsError(f"Invalid {mode} config: {problems[0].rstrip('.')}.")
    return ModeSettings(detector, options)


def _option_problems(options: Dict[str, Any]) -> List[str]:
    problems = [problem for problem in [classic_engine_config_error(options)] if problem]
    if parse_bool_like(options.get("volume_profile", False)) is UNPARSED_BOOL:
        problems.append(f"volume_profile must be true or false, got {options['volume_profile']!r}")
    if (source := options.get("volume_profile_source", "auto")) not in get_args(VolumeProfileSourceLiteral):
        problems.append(f"volume_profile_source must be auto, ticks or m1_bars, got {source!r}")
    if not (finite_real(points := options.get("volume_profile_tolerance_points", 25)) or 0) > 0:
        problems.append(f"volume_profile_tolerance_points must be a number above 0, got {points!r}")
    for name, highest in (
        ("volume_profile_max_tick_window_days", _MAX_TICK_WINDOW_DAYS), ("volume_profile_max_ticks", _MAX_TICKS),
    ):
        try:
            whole_number(name, options.get(name, 1), highest=highest)
        except WrongSetting as exc:
            problems.append(str(exc))
    if "scan_timeframes" in options:
        names = _like([], options["scan_timeframes"])
        unknown = [str(name) for name in names if str(name).upper() not in TIMEFRAME_MAP]
        if unknown or not names:
            problems.append(invalid_timeframe_error(", ".join(unknown) or "none", TIMEFRAME_MAP))
    return problems


def apply_settings(target: Any, values: Dict[str, Any]) -> List[str]:
    """Give the attributes of a config object new values of the same types. Returns the keys that this fails for."""
    wrong = []
    for key, value in values.items():
        try:
            setattr(target, key, _like(getattr(target, key), value))
        except (AttributeError, TypeError, ValueError):
            wrong.append(key)
    return wrong


def _like(default: Any, value: Any) -> Any:
    """A value of the type of the default, also from the text of a command line such as "impulse,correction"."""
    if isinstance(default, list):
        parts = value.replace(";", ",").split(",") if isinstance(value, str) else value
        parts = parts if isinstance(parts, (list, tuple, set)) else [parts]
        return [part for part in (part.strip() if isinstance(part, str) else part for part in parts) if part != ""]
    if isinstance(default, bool):
        parsed = parse_bool_like(value)
        if parsed is UNPARSED_BOOL or not isinstance(value, str) and value not in (0, 1):
            raise ValueError(f"{value!r} is neither true nor false")
        return bool(parsed)
    if isinstance(default, int):
        return exact_integer(value)
    if isinstance(default, float):
        if isinstance(value, bool) or not np.isfinite(float(value)):
            raise ValueError(f"{value!r} is no number")
        return float(value)
    return type(default)(value)


def read_smoothing(denoise: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The filter that a request asks for, for all four prices of a bar: one with a smoothed close and a raw high never
    existed."""
    try:
        spec = normalize_denoise_spec(denoise)
    except ValueError as exc:
        raise PatternsError(str(exc)) from exc
    if not spec or spec["method"] == "none":
        return None
    columns = spec["columns"]
    if denoise.get("columns") and columns not in ("ohlc", "ohlcv", "all"):
        if not {"open", "high", "low", "close"} <= {name.lower() for name in columns}:
            raise PatternsError("denoise.columns must be ohlc or left out, because patterns need all four prices of a bar.")
    return {**spec, "columns": "ohlc", "keep_original": True, "suffix": SMOOTHED}


def searched_timeframes(request: PatternsDetectRequest, settings: Dict[str, ModeSettings]) -> List[str]:
    chosen = settings["elliott"].options.get("scan_timeframes") if request.mode == "elliott" else None
    if request.timeframe is not None:
        if chosen:
            raise PatternsError("Pass either timeframe or config.scan_timeframes, not both.")
        return [request.timeframe]
    if chosen:
        return list(dict.fromkeys(name.upper() for name in _like([], chosen)))
    return list(_TIMEFRAMES.get(request.mode, ("H1",)))
