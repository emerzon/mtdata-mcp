import json
import subprocess
import sys

import pytest

from mtdata.forecast import forecast_registry as fr
from mtdata.forecast import gpu_runtime
from mtdata.forecast.forecast_validation import forecast_method_resolution_error


def test_method_discovery_does_not_import_feature_reduction():
    code = """
import json
import sys
from mtdata.forecast.forecast_registry import get_forecast_methods_data

data = get_forecast_methods_data()
print(json.dumps({
    "total": data["total"],
    "dimred": "mtdata.utils.dimred" in sys.modules,
    "umap": "umap" in sys.modules,
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])

    assert result["total"] >= 45
    assert result["dimred"] is False
    assert result["umap"] is False


def test_check_requirements_marks_mlf_rf_unavailable_and_normalizes_sklearn(monkeypatch):
    class FakeMlfRf:
        required_packages = ["mlforecast", "scikit-learn>=1.6"]

    checked_names = []

    def fake_find_spec(name):
        checked_names.append(name)
        return object() if name == "sklearn" else None

    monkeypatch.setattr(fr._importlib_util, "find_spec", fake_find_spec)

    available, reqs = fr._check_requirements(FakeMlfRf.required_packages)

    assert available is False
    assert reqs == ["mlforecast", "scikit-learn>=1.6"]
    assert all("," not in item for item in reqs)
    assert "mlforecast" in checked_names
    assert "sklearn" in checked_names


def test_check_requirements_strips_versions_and_maps_python_dotenv(monkeypatch):
    class FakeCustomMethod:
        required_packages = ["python-dotenv>=1.0.0", "numpy==2.0.0", "numpy==2.0.0"]

    checked_names = []

    def fake_find_spec(name):
        checked_names.append(name)
        return object()

    monkeypatch.setattr(fr._importlib_util, "find_spec", fake_find_spec)

    available, reqs = fr._check_requirements(FakeCustomMethod.required_packages)

    assert available is True
    assert reqs == ["python-dotenv>=1.0.0", "numpy==2.0.0"]
    assert "dotenv" in checked_names
    assert "numpy" in checked_names


@pytest.fixture
def installed(monkeypatch):
    """Pretend that these packages are installed: versions, and what torchvision asks for."""
    fr.get_forecast_methods_data()  # loads the libraries, which look for packages themselves
    versions = {"chronos-forecasting": "3.0.0", "timesfm": "3.0.2", "torch": "2.13.0+cpu", "torchvision": "0.28.0"}
    pins = ["numpy", "torch (==2.13.0)", "scipy ; extra == 'scipy'"]

    def version(name):
        if name not in versions:
            raise fr._importlib_metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(fr._importlib_util, "find_spec", lambda _name: object())
    monkeypatch.setattr(fr._importlib_metadata, "version", version)
    monkeypatch.setattr(fr._importlib_metadata, "requires", lambda _name: pins)
    fr._cached_forecast_methods_snapshot.cache_clear()
    yield versions, pins
    fr._cached_forecast_methods_snapshot.cache_clear()


def _row(method):
    return next(row for row in fr.get_forecast_methods_data()["methods"] if row["method"] == method)


def test_pretrained_methods_are_checked_without_loading_them(installed, monkeypatch):
    def fail(name):
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr(fr._importlib, "import_module", fail)

    for method in fr.PRETRAINED_METHODS:
        assert _row(method)["available"] is True
        assert "unavailable_reason" not in _row(method)


def test_broken_installation_is_reported_with_one_command_that_repairs_all_of_it(installed):
    versions, pins = installed
    versions.update({"chronos-forecasting": "2.3.1", "torchvision": "0.26.0+cu128"})
    pins[1] = "torch (==2.11.0)"

    assert _row("chronos3")["available"] is False
    assert _row("chronos3")["unavailable_reason"] == (
        "chronos-forecasting 2.3.1 is installed, but chronos-forecasting>=3.0.0 is needed. "
        "torchvision 0.26.0+cu128 was built for torch 2.11.0, but torch 2.13.0+cpu is installed. "
        'Run: python -m pip install --upgrade "chronos-forecasting>=3.0.0" torchvision "torch==2.13.0"'
    )
    # The older models work with this version of Chronos, and TimesFM does not load torchvision.
    assert _row("chronos2")["unavailable_reason"].startswith("torchvision 0.26.0+cu128 was built")
    assert _row("timesfm")["available"] is True


@pytest.mark.parametrize("torch, pin", [
    ("2.13.1", "torch (==2.13.0)"),
    ("2.13.0+cu130", "torch (==2.13.0)"),
    ("2.14.0", "torch (>=2.13)"),
    ("2.14.0", "numpy"),
    ("unknown", "torch (==2.13.0)"),
])
def test_torchvision_that_fits_or_cannot_be_judged_is_no_problem(installed, torch, pin):
    versions, pins = installed
    versions["torch"], pins[1] = torch, pin

    assert _row("chronos3")["available"] is True


@pytest.mark.parametrize("torch_uses_cuda", [False, True])
def test_torchvision_with_cuda_needs_a_torch_with_cuda(installed, monkeypatch, torch_uses_cuda):
    versions, pins = installed
    # Since 0.29.1, any later torch satisfies the requirement, also the one from PyPI, which cannot use a GPU on Windows.
    versions.update({"torch": "2.16.0", "torchvision": "0.29.2+cu132"})
    pins[1] = "torch (>=2.14.0)"
    monkeypatch.setattr(gpu_runtime, "_pytorch_is_built_for_a_gpu", lambda: torch_uses_cuda)

    assert _row("chronos3")["available"] is torch_uses_cuda
    assert _row("chronos3").get("unavailable_reason") == (None if torch_uses_cuda else (
        "torchvision 0.29.2+cu132 needs a torch with CUDA, but torch 2.16.0 is installed for the CPU only. "
        'Run: python -m pip install --upgrade "torchvision===0.29.2"'
    ))


def test_torchvision_is_not_needed(installed):
    versions, _ = installed
    del versions["torchvision"]

    assert _row("chronos3")["available"] is True


@pytest.mark.parametrize("method", ["nhits", "nbeatsx", "tft", "patchtst"])
def test_neural_methods_say_that_installing_their_library_does_not_help(installed, method):
    versions, _ = installed
    for version in ("1.7.4", "3.4.1", None):
        versions["neuralforecast"] = version
        fr._cached_forecast_methods_snapshot.cache_clear()
        assert _row(method)["available"] is False
        assert _row(method)["unavailable_reason"].endswith("Installing the package does not help.")
    error = forecast_method_resolution_error(method)
    assert "current versions of NeuralForecast" in error["error"]
    assert "pip install" not in error["error"]
    assert error["required_packages"] == []


def test_requirement_with_an_address_is_found_by_its_name(monkeypatch):
    checked = []
    monkeypatch.setattr(fr._importlib_util, "find_spec", lambda name: checked.append(name))

    available, reqs = fr._check_requirements(["timestral @ https://example.com/timestral-1.0.zip"])

    assert available is False
    assert checked == ["timestral"]
    assert reqs == ["timestral @ https://example.com/timestral-1.0.zip"]


@pytest.mark.parametrize("method, slow", [
    ("theta", False), ("mlf_lightgbm", False), ("mlf_rf", False), ("sf_autoets", False), ("ensemble", False),
    ("sarima", True), ("sf_autoarima", True), ("skt_autoets", True), ("chronos2", True),
    ("nonsense", False),
])
def test_methods_that_take_long_per_forecast_are_known(method, slow):
    assert fr.is_slow_method(method) is slow


def test_registry_get_method_info_loads_methods_on_demand():
    info = fr.ForecastRegistry.get_method_info("mlf_lightgbm")

    assert info["name"] == "mlf_lightgbm"
    assert info["supports_training"] is True
    assert info["supports_historical_exog"] is True
    assert info["supports_future_exog"] is True


def test_ensure_registry_loaded_continues_after_one_module_import_failure(monkeypatch):
    imported = []

    def fake_import(name):
        imported.append(name)
        if name.endswith(".sktime"):
            raise ImportError("unsupported runtime")
        return object()

    monkeypatch.setattr(fr, "_FORECAST_METHOD_MODULES", ("classical", "sktime", "analog"))
    monkeypatch.setattr(fr, "_OPTIONAL_FORECAST_METHOD_MODULES", frozenset({"sktime"}))
    monkeypatch.setattr(fr, "_LOADED_FORECAST_METHOD_MODULES", set())
    monkeypatch.setattr(fr, "_FAILED_OPTIONAL_FORECAST_MODULES", {})
    monkeypatch.setattr(fr._importlib, "import_module", fake_import)

    fr._ensure_registry_loaded()

    assert imported == [
        "mtdata.forecast.methods.classical",
        "mtdata.forecast.methods.sktime",
        "mtdata.forecast.methods.analog",
    ]
    assert fr._LOADED_FORECAST_METHOD_MODULES == {"classical", "analog"}
    assert fr._FAILED_OPTIONAL_FORECAST_MODULES == {"sktime": "unsupported runtime"}


def test_ensure_registry_loaded_memoizes_optional_import_failures(monkeypatch):
    imported = []

    def fake_import(name):
        imported.append(name)
        if name.endswith(".sktime"):
            raise ImportError("unsupported runtime")
        return object()

    monkeypatch.setattr(fr, "_FORECAST_METHOD_MODULES", ("classical", "sktime", "analog"))
    monkeypatch.setattr(fr, "_OPTIONAL_FORECAST_METHOD_MODULES", frozenset({"sktime"}))
    monkeypatch.setattr(fr, "_LOADED_FORECAST_METHOD_MODULES", set())
    monkeypatch.setattr(fr, "_FAILED_OPTIONAL_FORECAST_MODULES", {})
    monkeypatch.setattr(fr._importlib, "import_module", fake_import)

    fr._ensure_registry_loaded()
    fr._ensure_registry_loaded()

    assert imported == [
        "mtdata.forecast.methods.classical",
        "mtdata.forecast.methods.sktime",
        "mtdata.forecast.methods.analog",
    ]


def test_ensure_registry_loaded_reraises_non_optional_import_errors(monkeypatch):
    def fake_import(name):
        if name.endswith(".classical"):
            raise ImportError("core import broke")
        return object()

    monkeypatch.setattr(fr, "_FORECAST_METHOD_MODULES", ("classical",))
    monkeypatch.setattr(fr, "_OPTIONAL_FORECAST_METHOD_MODULES", frozenset({"sktime"}))
    monkeypatch.setattr(fr, "_LOADED_FORECAST_METHOD_MODULES", set())
    monkeypatch.setattr(fr, "_FAILED_OPTIONAL_FORECAST_MODULES", {})
    monkeypatch.setattr(fr._importlib, "import_module", fake_import)

    with pytest.raises(ImportError, match="core import broke"):
        fr._ensure_registry_loaded()


def test_get_forecast_methods_data_assembles_categories_and_skips_broken(monkeypatch):
    fr._cached_forecast_methods_snapshot.cache_clear()

    class GoodMethod:
        """Good method summary."""

        supports_features = {"price": True, "return": True, "volatility": False, "ci": True}
        required_packages = ["numpy>=1.0"]
        PARAMS = [{"name": "window", "type": "int"}]
        category = "Classic"

    class MissingParamsMethod:
        supports_features = None
        required_packages = ["some_pkg"]
        PARAMS = {"invalid": "shape"}
        category = None

    from mtdata.forecast.methods.ensemble import EnsembleMethod

    class BrokenMethod:
        def __init__(self):
            raise RuntimeError("construction failed")

    class FakeRegistry:
        @staticmethod
        def get_all_method_names():
            return ["good", "broken", "ensemble", "missing_params"]

        @staticmethod
        def get_class(name):
            mapping = {
                "good": GoodMethod,
                "ensemble": EnsembleMethod,
                "broken": BrokenMethod,
                "missing_params": MissingParamsMethod,
            }
            return mapping[name]

    def fake_check_requirements(requires):
        return "some_pkg" not in requires, list(requires)

    monkeypatch.setattr(fr, "ForecastRegistry", FakeRegistry)
    monkeypatch.setattr(fr, "_ensure_registry_loaded", lambda: None)
    monkeypatch.setattr(fr, "_check_requirements", fake_check_requirements)

    data = fr.get_forecast_methods_data()
    fr._cached_forecast_methods_snapshot.cache_clear()
    methods = {m["method"]: m for m in data["methods"]}

    assert data["total"] == 3
    assert "broken" not in methods

    assert methods["good"]["category"] == "classic"
    assert methods["good"]["description"] == "Good method summary."
    assert methods["good"]["params"] == [{"name": "window", "type": "int"}]
    assert methods["good"]["available"] is True

    assert methods["missing_params"]["available"] is False
    assert methods["missing_params"]["category"] == "unknown"
    assert methods["missing_params"]["params"] == []
    assert methods["missing_params"]["supports"] == {
        "price": True,
        "return": True,
        "volatility": False,
        "ci": False,
    }

    assert "good" in data["categories"]["classic"]
    assert "missing_params" in data["categories"]["unknown"]
    assert "ensemble" in data["categories"]["ensemble"]


def test_get_forecast_method_availability_snapshot_reuses_shared_snapshot_builder(monkeypatch):
    monkeypatch.setattr(fr, "_ensure_registry_loaded", lambda: None)
    monkeypatch.setattr(
        fr,
        "_build_forecast_methods_snapshot",
        lambda: (
            [
                {"method": "theta", "available": True},
                {"method": "timesfm", "available": False},
                {"method": "", "available": True},
                "invalid",
            ],
            {"classic": ["theta"]},
        ),
    )
    fr._cached_forecast_methods_snapshot.cache_clear()
    try:
        assert fr.get_forecast_method_availability_snapshot() == {
            "theta": True,
            "timesfm": False,
        }
    finally:
        fr._cached_forecast_methods_snapshot.cache_clear()


def test_register_rejects_duplicate_name_with_different_class():
    from mtdata.forecast.interface import ForecastMethod

    unique = "dup_guard_test_method"
    try:
        @fr.ForecastRegistry.register(unique)
        class _A(ForecastMethod):
            pass

        # Re-registering the identical class under the same name is a no-op.
        assert fr.ForecastRegistry.register(unique)(_A) is _A

        with pytest.raises(ValueError, match="already registered"):
            @fr.ForecastRegistry.register(unique)
            class _B(ForecastMethod):
                pass
    finally:
        fr.ForecastRegistry._methods.pop(unique, None)
        fr._cached_forecast_methods_snapshot.cache_clear()


def test_method_metadata_snapshot_is_cached_and_registration_invalidates(monkeypatch):
    constructions = 0

    class FirstMethod:
        supports_features = {"price": True}
        required_packages = []
        PARAMS = []
        category = "test"
        supports_training = False
        training_category = "instant"

        def __init__(self):
            nonlocal constructions
            constructions += 1

    class SecondMethod(FirstMethod):
        pass

    monkeypatch.setattr(fr, "_ensure_registry_loaded", lambda: None)
    monkeypatch.setattr(fr.ForecastRegistry, "_methods", {"first": FirstMethod})
    fr._cached_forecast_methods_snapshot.cache_clear()
    try:
        first = fr.get_forecast_methods_data()
        first["methods"][0]["method"] = "mutated-by-caller"
        second = fr.get_forecast_methods_data()

        assert constructions == 1
        assert second["methods"][0]["method"] == "first"

        fr.ForecastRegistry.register("second")(SecondMethod)
        refreshed = fr.get_forecast_methods_data()

        assert constructions == 3
        assert [row["method"] for row in refreshed["methods"]] == ["first", "second"]
    finally:
        fr._cached_forecast_methods_snapshot.cache_clear()


def test_available_methods_excludes_missing_and_unavailable_entries(monkeypatch):
    monkeypatch.setattr(
        fr.ForecastRegistry, "get_all_method_names", lambda: ("naive", "missing", "sf_autoarima"),
    )
    monkeypatch.setattr(
        fr, "get_forecast_method_availability_snapshot",
        lambda: {"naive": True, "sf_autoarima": False},
    )
    assert fr.get_available_forecast_methods() == ("naive",)
