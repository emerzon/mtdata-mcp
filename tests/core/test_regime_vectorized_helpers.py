from __future__ import annotations

import pytest

from mtdata.core.regime.detect import _coerce_param


def test_coerce_param_raises_on_invalid_cast_without_error() -> None:
    with pytest.raises(ValueError, match="Invalid value for 'cp_threshold'"):
        _coerce_param({"cp_threshold": "oops"}, "cp_threshold", default=0.5, cast=float)


def test_coerce_param_returns_provided_error_on_invalid_cast() -> None:
    value, error = _coerce_param(
        {"min_size": "ten"},
        "min_size",
        default=2,
        cast=int,
        error="params.min_size must be an integer >= 2.",
    )
    assert value is None
    assert error == "params.min_size must be an integer >= 2."
