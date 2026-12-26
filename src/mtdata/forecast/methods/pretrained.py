"""Models that learned from many other series before, so that they need no training here.

An adapter only loads a model with its own library, shows it the latest bars, and returns the
quantiles that come out. Settings, features, ranges and errors are the same for all of them.

They are worth it for volume and for the size of bars: at 840 past points of 15 markets, their
errors were 40 to 46% and 34 to 37% smaller than those of repeating the last value, and those of
theta 30% and 22%. On prices, none of them was better than the last price. Larger models of a
family made errors that were at most 2% smaller, so the defaults are small ones.
"""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
from scipy.stats import laplace

from ...utils.coercion import finite_real
from ..forecast_registry import ForecastRegistry
from ..forecast_validation import forecast_count
from ..interface import ForecastMethod, ForecastResult
from ..model_cache import model_cache

# Values of the features in the past and in the coming bars, with a row per feature.
_Features = Optional[Tuple[np.ndarray, np.ndarray]]
_DECILES = tuple(k / 10 for k in range(1, 10))
# TimesFM 2.5 is prepared for one length of history and one horizon at a time.
_TIMESFM_LOCK = threading.Lock()


def _settings(model: str) -> List[Dict[str, Any]]:
    return [
        {"name": "model_name", "type": "str", "description": f"Model on Hugging Face, or a local folder (default: {model})."},
        {"name": "context_length", "type": "int", "description": "Latest bars to show the model (default: the whole history)."},
        {"name": "quantiles", "type": "list", "description": "Quantiles to add to the answer, such as [0.1, 0.9]."},
        {"name": "device", "type": "str", "description": "cpu, cuda or cuda:1 (default: the GPU if PyTorch can use one)."},
    ]


class PretrainedMethod(ForecastMethod):
    """Base class of the pretrained models."""

    NAME = ""
    MODEL = ""
    LIBRARY = ""
    PACKAGE = ""
    READS_FEATURES = False
    LICENSE_NOTE: Optional[str] = None

    @property
    def name(self) -> str:
        return self.NAME

    @property
    def category(self) -> str:
        return "pretrained"

    @property
    def required_packages(self) -> List[str]:
        return [self.PACKAGE, "torch"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": True}

    @property
    def supports_historical_exog(self) -> bool:
        return self.READS_FEATURES

    @property
    def supports_future_exog(self) -> bool:
        return self.READS_FEATURES

    def _model_name(self, params: Dict[str, Any]) -> str:
        """The model that a request names, but never one on another computer.

        The libraries first look whether there is such a folder. For that, Windows would connect to the computer and send it
        the login of the user, in a form from which the password can be guessed.
        """
        name = str(params.get("model_name") or self.MODEL).strip()
        # Windows reads \??\UNC\server\share as a network path, too. No file and no model has a question mark in its name.
        if name.replace("/", "\\").startswith("\\\\") or "://" in name or "?" in name:
            raise ValueError(f"model_name must be a model on Hugging Face, such as {self.MODEL}, or a folder on this computer.")
        return name

    def settings_for(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        self._model_name(params)
        return super().settings_for(params)

    def load(self, library: Any, model_name: str, device: str) -> Any:
        """The model, ready to use."""
        raise NotImplementedError

    def predict(
        self, model: Any, history: np.ndarray, horizon: int, features: _Features,
    ) -> Tuple[Sequence[float], np.ndarray]:
        """Quantile levels, and their values with a row per bar."""
        raise NotImplementedError

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        *,
        exog_used: Any = None,
        ci_alpha: Optional[float] = None,
        **kwargs: Any,
    ) -> ForecastResult:
        params = params or {}
        extra = _quantile_levels(params.get("quantiles"))
        history = np.asarray(series, dtype=float)
        if params.get("context_length") is not None:
            history = history[-forecast_count("context_length", params["context_length"]):]
        features = _features(exog_used, exog_future, len(history), horizon) if self.READS_FEATURES else None
        model_name = self._model_name(params)
        device = _device(params.get("device"))
        model = model_cache.get_or_load(f"{self.LIBRARY}:{model_name}:{device}", lambda: self._load(model_name, device))

        levels, values = self.predict(model, history, horizon, features)
        if values.shape != (horizon, len(levels)):
            raise ValueError(f"{model_name} returned an array of shape {values.shape} for {horizon} bars and {len(levels)} quantiles.")
        wanted = [0.5, *extra, *((ci_alpha / 2, 1 - ci_alpha / 2) if ci_alpha else ())]
        paths = _values_at(wanted, levels, values)

        metadata: Dict[str, Any] = {}
        if extra:
            # The engine does the same with the forecast and its range, and says so.
            lowest = 0.0 if history.min() >= 0 else -np.inf
            metadata["quantiles"] = {f"{level:g}": np.maximum(path, lowest).tolist() for level, path in zip(extra, paths[1:])}
        if self.LICENSE_NOTE:
            metadata["warnings"] = [self.LICENSE_NOTE]
        if features:
            count = len(features[0])
            metadata["diagnostics"] = {"feature_consumption": {
                "status": "consumed", "historical_consumed": True, "future_consumed": True,
                "historical_rows": len(exog_used), "future_rows": horizon, "n_features": count,
                "adapter_columns": [f"x{index}" for index in range(count)],
            }}
        return ForecastResult(
            forecast=paths[0],
            ci_values=(paths[-2], paths[-1]) if ci_alpha else None,
            params_used={"model_name": model_name, "device": device, "context_length": len(history)},
            metadata=metadata,
        )

    def _load(self, model_name: str, device: str) -> Any:
        try:
            library = importlib.import_module(self.LIBRARY)
        except Exception as exc:
            raise RuntimeError(
                f"The package {self.LIBRARY} cannot be loaded: {_reasons(exc)}. "
                "Run python -m pip check to see which packages do not fit together."
            ) from exc
        try:
            return self.load(library, model_name, device)
        except Exception as exc:
            raise RuntimeError(
                f"The model {model_name} cannot be loaded: {_first_line(exc)}. Its first use downloads it from "
                "huggingface.co. Check the name and the connection, or set model_name to a local folder."
            ) from exc


def _first_line(exc: BaseException) -> str:
    return (str(exc).strip() or type(exc).__name__).splitlines()[0].strip().rstrip(".")


def _reasons(exc: BaseException) -> str:
    """The error, and the one that started it, which the libraries hide behind others."""
    first = exc
    while first.__cause__ or first.__context__:
        first = first.__cause__ or first.__context__
    return "; caused by: ".join(dict.fromkeys((_first_line(exc), _first_line(first))))


def _device(requested: Any) -> str:
    import torch

    device = str(requested or "auto").strip().lower()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(
            f"device={requested} needs a GPU, but the installed PyTorch ({torch.__version__}) cannot use one. "
            "Leave device out to run on the CPU, or install PyTorch with CUDA (https://pytorch.org/get-started)."
        )
    return device


def _quantile_levels(given: Any) -> List[float]:
    if given is None:
        return []
    levels = [finite_real(level) for level in given] if isinstance(given, (list, tuple)) else [None]
    if any(level is None or not 0 < level < 1 for level in levels):
        raise ValueError("quantiles must be a list of numbers between 0 and 1, such as [0.1, 0.9].")
    return levels


def _values_at(wanted: Sequence[float], levels: Sequence[float], values: np.ndarray) -> np.ndarray:
    """The path of each wanted quantile, from the values that a model returns for its own levels.

    TimesFM and Chronos-Bolt only know the quantiles from 10 to 90%. With these as limits, a 95% range
    of volume held in 80% of the cases. Beyond them, each halving of the chance to end further outside
    adds the distance between the last two quantiles, as in a Laplace distribution. Then it held in 95%.
    """
    ordered = np.sort(np.asarray(values, dtype=float), axis=1)
    return make_interp_spline(laplace.ppf(levels), ordered, k=1, axis=1)(laplace.ppf(wanted)).T


def _features(exog_used: Any, exog_future: Any, bars: int, horizon: int) -> _Features:
    if exog_used is None and exog_future is None:
        return None
    if exog_used is None or exog_future is None:
        raise ValueError("Features need values for the past bars and for the coming ones.")
    past, future = (np.asarray(part, dtype=float).reshape(len(part), -1).T for part in (exog_used, exog_future))
    if past.shape[1] < bars or future.shape != (len(past), horizon):
        raise ValueError(
            f"Each feature needs values for {bars} past and {horizon} coming bars, but there are "
            f"{len(past)} features with {past.shape[1]} past bars and {len(future)} with {future.shape[1]} coming ones."
        )
    return past[:, -bars:], future


class ChronosMethod(PretrainedMethod):
    """All Chronos models share one package, which finds the right class for a checkpoint."""

    LIBRARY = "chronos"
    PACKAGE = "chronos-forecasting>=2.3.1"

    def load(self, library: Any, model_name: str, device: str) -> Any:
        return library.BaseChronosPipeline.from_pretrained(model_name, device_map=device)

    def predict(
        self, model: Any, history: np.ndarray, horizon: int, features: _Features,
    ) -> Tuple[Sequence[float], np.ndarray]:
        import torch

        series: Any = torch.as_tensor(history)
        if features:
            past, future = ({f"x{index}": row for index, row in enumerate(part)} for part in features)
            series = {"target": series, "past_covariates": past, "future_covariates": future}
        levels = list(getattr(model, "quantiles", _DECILES))
        values, _ = model.predict_quantiles([series], prediction_length=horizon, quantile_levels=levels)
        # One series: a list with an array per variable in the newer models, else one array.
        return levels, np.asarray(values[0]).reshape(-1, len(levels))


@ForecastRegistry.register("chronos3")
class Chronos3Method(ChronosMethod):
    """Chronos-3 by Amazon (2026), good for volume and free for any use. Reads features."""

    NAME = "chronos3"
    MODEL = "amazon/chronos-3-mini"
    PACKAGE = "chronos-forecasting>=3.0.0"
    READS_FEATURES = True
    PARAMS = _settings(MODEL)


@ForecastRegistry.register("chronos2")
class Chronos2Method(ChronosMethod):
    """Chronos-2 by Amazon (2025), replaced by chronos3. Reads features."""

    NAME = "chronos2"
    MODEL = "amazon/chronos-2"
    READS_FEATURES = True
    PARAMS = _settings(MODEL)


@ForecastRegistry.register("chronos_bolt")
class ChronosBoltMethod(ChronosMethod):
    """Chronos-Bolt by Amazon (2024), less accurate than the newer models. No features."""

    NAME = "chronos_bolt"
    MODEL = "amazon/chronos-bolt-base"
    PARAMS = _settings(MODEL)


@ForecastRegistry.register("timesfm")
class TimesFMMethod(PretrainedMethod):
    """TimesFM 2.5 by Google (2025), free for any use. No features."""

    NAME = "timesfm"
    MODEL = "google/timesfm-2.5-200m-pytorch"
    LIBRARY = "timesfm"
    PACKAGE = "timesfm>=3.0.1"
    PARAMS = _settings(MODEL)

    def load(self, library: Any, model_name: str, device: str) -> Any:
        import torch
        from huggingface_hub import hf_hub_download

        # Compiling saves little time for one forecast and needs a C++ compiler on Windows.
        model = library.TimesFM_2p5_200M_torch(torch_compile=False)
        model.model.device, model.model.device_count = torch.device(device), 1
        folder = Path(model_name)
        model.load_checkpoint(str(folder) if folder.exists() else hf_hub_download(model_name, model.WEIGHTS_FILENAME))
        return model

    def predict(
        self, model: Any, history: np.ndarray, horizon: int, features: _Features,
    ) -> Tuple[Sequence[float], np.ndarray]:
        from timesfm import ForecastConfig

        # The limit counts the history and the horizon.
        longest = model.model.config.context_limit - 1024
        with _TIMESFM_LOCK:
            model.compile(ForecastConfig(
                max_context=min(len(history), longest), max_horizon=horizon, normalize_inputs=True,
                use_continuous_quantile_head=True, force_flip_invariance=True, fix_quantile_crossing=True,
            ))
            _, values = model.forecast(horizon, [history])
        # The first column repeats the point forecast.
        return _DECILES, values[0, :, 1:]


@ForecastRegistry.register("timesfm3")
class TimesFM3Method(PretrainedMethod):
    """TimesFM 3 by Google (2026), for tests and research only, not commercially. Reads features."""

    NAME = "timesfm3"
    MODEL = "google/timesfm-3.0-pytorch"
    LIBRARY = "timesfm3"
    PACKAGE = "timesfm>=3.0.1"
    READS_FEATURES = True
    LICENSE_NOTE = (
        "The weights of TimesFM 3 may only be used for tests and research, not commercially or in production "
        "(timesfm-non-commercial-license-v1.0). chronos3 and timesfm have no such limit."
    )
    PARAMS = _settings(MODEL)

    def load(self, library: Any, model_name: str, device: str) -> Any:
        return library.TimesFM3Forecaster.from_pretrained(model_name, device=device)

    def predict(
        self, model: Any, history: np.ndarray, horizon: int, features: _Features,
    ) -> Tuple[Sequence[float], np.ndarray]:
        answer = model.predict(
            history, horizon=horizon, return_quantiles=True,
            past_future_covariates=np.hstack(features) if features else None,
        )
        return model.config.quantiles, answer.quantiles


@ForecastRegistry.register("timestral")
class TimestralMethod(PretrainedMethod):
    """Timestral by Mistral AI (2026), good for volume and fast. No license if your company or employer has a revenue over $20 million a month. Reads features."""

    NAME = "timestral"
    MODEL = "mistralai/Timestral-28M"
    LIBRARY = "timestral"
    # Not on PyPI, where anybody could still take the name.
    PACKAGE = "timestral @ https://github.com/mistralai/timestral/archive/refs/tags/v1.0.0.zip"
    READS_FEATURES = True
    PARAMS = _settings(MODEL)

    def load(self, library: Any, model_name: str, device: str) -> Any:
        return library.TimestralForecaster.from_pretrained(model_name, device=device)

    def predict(
        self, model: Any, history: np.ndarray, horizon: int, features: _Features,
    ) -> Tuple[Sequence[float], np.ndarray]:
        answer = model.forecast(
            history, prediction_length=horizon,
            known_covariates=np.hstack(features)[None] if features else None,
        )
        # One series with one variable.
        return answer.quantile_levels, answer.quantiles[0, 0].cpu().numpy()
