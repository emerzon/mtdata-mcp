"""Canonical denoise package."""

from __future__ import annotations

# Side-effect import: registers all filter implementations via @register_filter
from . import filters as _filters  # noqa: F401
from .api import (
    DenoiseCausalityError,
    DenoiseColumnError,
    DenoiseFailed,
    apply_denoise,
    apply_denoise_companion_params,
    consume_denoise_warnings,
    denoise_series,
    effective_denoise_base_col,
    filtered_closes,
    normalize_denoise_pipeline_values,
    normalize_denoise_spec,
    split_denoise_companion_params,
)
from .base import get_filter, list_filters, register_filter
from .catalog import get_denoise_methods_data

__all__ = [
    "DenoiseCausalityError",
    "DenoiseColumnError",
    "DenoiseFailed",
    "register_filter",
    "get_filter",
    "list_filters",
    "denoise_series",
    "apply_denoise",
    "apply_denoise_companion_params",
    "consume_denoise_warnings",
    "filtered_closes",
    "effective_denoise_base_col",
    "normalize_denoise_spec",
    "normalize_denoise_pipeline_values",
    "split_denoise_companion_params",
    "get_denoise_methods_data",
]

del _filters

