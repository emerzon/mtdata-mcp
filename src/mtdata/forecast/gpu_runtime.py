from __future__ import annotations

import gc
import logging
import runpy
import sys
import warnings
from functools import lru_cache
from importlib import metadata
from typing import Any, Iterable, Mapping

from .forecast_registry import PRETRAINED_METHODS

logger = logging.getLogger(__name__)

GPU_BACKED_FORECAST_METHODS = frozenset({*PRETRAINED_METHODS, "nhits", "nbeatsx", "tft", "patchtst"})


def _method_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [token.strip().lower() for token in value.replace(",", " ").split() if token.strip()]
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray, Mapping)):
        return [str(token).strip().lower() for token in value if str(token).strip()]
    return [str(value).strip().lower()] if str(value).strip() else []


@lru_cache(maxsize=1)
def _pytorch_is_built_for_a_gpu() -> bool:
    """Read from a small file of the package, because importing PyTorch takes seconds."""
    try:
        version = runpy.run_path(str(metadata.distribution("torch").locate_file("torch/version.py")))
    except (metadata.PackageNotFoundError, OSError):
        return False
    return bool(version.get("cuda") or version.get("hip"))


def forecast_method_may_use_gpu(method: Any, params: Any = None) -> bool:
    name = str(method or "").strip().lower().rsplit(":", 1)[-1]
    params = params if isinstance(params, Mapping) else {}
    if name == "ensemble":
        settings = params.get("method_params")
        return forecast_methods_may_use_gpu(params.get("methods"), params_per_method=settings)
    on_cpu = str(params.get("device") or "").strip().lower().startswith("cpu")
    return name in GPU_BACKED_FORECAST_METHODS and not on_cpu and _pytorch_is_built_for_a_gpu()


def forecast_methods_may_use_gpu(
    methods: Any,
    *,
    params_per_method: Any = None,
    params: Any = None,
) -> bool:
    method_params = params_per_method if isinstance(params_per_method, Mapping) else {}
    for method in _method_tokens(methods):
        specific_params = method_params.get(method)
        if specific_params is None:
            specific_params = params
        if forecast_method_may_use_gpu(method, specific_params):
            return True
    return False


def cleanup_forecast_gpu_runtime(*, clear_model_cache: bool = False) -> None:
    """Release forecast model cache entries and idle CUDA allocator memory.

    The function intentionally does not import torch. Importing torch just to
    clean up can initialize CUDA in otherwise CPU-only runs.
    """
    if clear_model_cache:
        try:
            from .model_cache import model_cache

            model_cache.clear()
        except Exception as exc:
            logger.debug("Forecast model cache cleanup failed: %s", exc)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            gc.collect()
    except Exception as exc:
        logger.debug("Forecast garbage collection cleanup failed: %s", exc)

    torch_module = sys.modules.get("torch")
    if torch_module is None:
        return

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None:
        return

    try:
        is_initialized = getattr(cuda, "is_initialized", None)
        if callable(is_initialized) and not bool(is_initialized()):
            return
    except Exception as exc:
        logger.debug("CUDA initialization check failed during cleanup: %s", exc)
        return

    try:
        synchronize = getattr(cuda, "synchronize", None)
        if callable(synchronize):
            synchronize()
    except Exception as exc:
        logger.debug("CUDA synchronize failed during cleanup: %s", exc)

    try:
        empty_cache = getattr(cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
    except Exception as exc:
        logger.debug("CUDA cache cleanup failed: %s", exc)

    try:
        ipc_collect = getattr(cuda, "ipc_collect", None)
        if callable(ipc_collect):
            ipc_collect()
    except Exception as exc:
        logger.debug("CUDA IPC cleanup failed: %s", exc)
