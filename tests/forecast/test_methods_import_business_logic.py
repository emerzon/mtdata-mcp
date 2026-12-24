from __future__ import annotations

import importlib
import sys
import types

import pytest

import mtdata.forecast.methods


def _blocking_module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)

    def _raise(attr: str):
        raise AssertionError(f"unexpected access to {name}.{attr}")

    module.__getattr__ = _raise  # type: ignore[attr-defined]
    return module


@pytest.fixture
def methods_pkg(monkeypatch):
    """The package, imported as if for the first time. Afterwards, other tests get the former one back."""
    monkeypatch.setattr(mtdata.forecast, "methods", mtdata.forecast.methods)
    monkeypatch.delitem(sys.modules, "mtdata.forecast.methods")
    monkeypatch.setitem(
        sys.modules,
        "mtdata.forecast.methods.pretrained",
        _blocking_module("mtdata.forecast.methods.pretrained"),
    )
    return importlib.import_module("mtdata.forecast.methods")


def test_importing_methods_package_does_not_touch_pretrained(methods_pkg):
    assert methods_pkg.__name__ == "mtdata.forecast.methods"


def test_methods_package_no_longer_exposes_pretrained_wrapper_exports(methods_pkg):
    assert methods_pkg.__all__ == []
    for name in ("forecast_timesfm", "forecast_chronos_bolt"):
        with pytest.raises(AttributeError):
            getattr(methods_pkg, name)
