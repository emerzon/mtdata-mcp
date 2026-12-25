"""Denoising filters package - refactored from monolithic denoise.py."""

from typing import Any, Callable, Dict, Iterator, Optional

import numpy as np
import pandas as pd

# Registry of filter methods
_FILTER_REGISTRY: Dict[str, Callable[[pd.Series, np.ndarray, Dict[str, Any], str], pd.Series]] = {}
_WINDOW_BATCH_CELLS = 1_000_000
USUAL_BARS = 100


def usual_size(values: np.ndarray, *, centered: bool = False, fewest: int = 1) -> np.ndarray:
    """The usual size of the last 100 values at each bar, as a standard deviation that single large ones do not move.

    Filters measure prices in it, for example in usual one-bar changes, so that the unit of a price does not matter.
    """
    nearby = pd.Series(np.abs(values)).rolling(USUAL_BARS, min_periods=fewest, center=centered)
    size = 1.4826 * nearby.median()
    # If more than half of the values are zero, the median would take every other one for unusual.
    return size.where(size > 0, nearby.mean()).to_numpy()


def window_batches(windows: np.ndarray) -> Iterator[slice]:
    """Slice a strided view before elementwise work materializes dense arrays."""
    size = max(1, _WINDOW_BATCH_CELLS // windows.shape[1])
    for start in range(0, len(windows), size):
        yield slice(start, start + size)


class DenoiseParameterError(ValueError):
    """A deterministic filter configuration error."""

    def __init__(self, method: str, parameter: str, received: Any, allowed: str, text: str = "") -> None:
        self.details = {"method": method, "parameter": parameter, "received": received, "allowed": allowed}
        super().__init__(text or f"Denoise {method} parameter {parameter}={received!r} must satisfy {allowed}.")


class DenoiseExecutionError(ValueError):
    """Filtering failed after history retrieval."""


def register_filter(name: str) -> Callable:
    """Decorator to register a filter method."""
    def decorator(func: Callable) -> Callable:
        _FILTER_REGISTRY[name] = func
        return func
    return decorator


def get_filter(name: str) -> Optional[Callable]:
    """Get a registered filter by name."""
    return _FILTER_REGISTRY.get(name)


def list_filters() -> Dict[str, Callable]:
    """Return all registered filters."""
    return dict(_FILTER_REGISTRY)


def _series_like(s: pd.Series, values: np.ndarray) -> pd.Series:
    """Create a Series with same index as input."""
    return pd.Series(values, index=s.index)


__all__ = [
    "register_filter",
    "get_filter", 
    "list_filters",
]
