"""The adapters of the pretrained models, with stand-ins for the libraries, networks and weights."""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import backtest_engine, forecast_engine, forecast_registry
from mtdata.forecast.forecast_registry import PRETRAINED_METHODS, ForecastRegistry
from mtdata.forecast.forecast_validation import forecast_parameter_error
from mtdata.forecast.gpu_runtime import GPU_BACKED_FORECAST_METHODS
from mtdata.forecast.methods import pretrained
from mtdata.forecast.model_cache import model_cache
from mtdata.forecast.tuning_space import default_space
from mtdata.shared.schema import _FORECAST_METHODS
from tests.forecast.methods._bars import hourly

HISTORY = pd.Series([100.0, 102.0, 101.0, 105.0, 104.0])
CHRONOS = ("chronos3", "chronos2", "chronos_bolt")
WITH_FEATURES = ("chronos3", "chronos2", "timesfm3", "timestral")
DECILES = [k / 10 for k in range(1, 10)]
WIDE = [0.01, 0.05, *DECILES, 0.95, 0.99]


def _paths(history, horizon, levels):
    """Forecasts that show what went in: the last value, one more per bar, and ten times the quantile."""
    return float(history[-1]) + np.arange(horizon)[:, None] + 10 * (np.array(levels) - 0.5)


class FakeTensor(np.ndarray):
    """An array that has to be fetched from the device, as with PyTorch."""

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


class FakeModel:
    """Records what it is asked."""

    def __init__(self, name, device):
        self.name, self.device, self.asked = name, device, []


class FakeChronos(FakeModel):
    @property
    def quantiles(self):
        return DECILES if "bolt" in self.name else WIDE

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.asked.append(inputs[0])
        history = inputs[0]["target"] if isinstance(inputs[0], dict) else inputs[0]
        values = _paths(history, prediction_length, quantile_levels)
        # Bolt returns one array for all series, the newer models a list with one per series.
        return (values[None] if "bolt" in self.name else [values[None]]), None


class FakeTimesFM(FakeModel):
    WEIGHTS_FILENAME = "model.safetensors"

    def __init__(self, torch_compile):
        super().__init__(None, None)
        assert torch_compile is False
        self.model = types.SimpleNamespace(device=None, device_count=2, config=types.SimpleNamespace(context_limit=16384))

    def load_checkpoint(self, path):
        self.name = path

    def compile(self, config):
        self.config = config

    def forecast(self, horizon, inputs):
        self.asked.append(inputs[0])
        values = _paths(inputs[0], horizon, DECILES)
        return values[None, :, 4], np.concatenate([values[:, 4:5], values], axis=1)[None]


class FakeTimesFM3(FakeModel):
    config = types.SimpleNamespace(quantiles=DECILES)

    def predict(self, history, horizon, return_quantiles, past_future_covariates):
        self.asked.append({"target": history, "features": past_future_covariates})
        return types.SimpleNamespace(quantiles=_paths(history, horizon, DECILES))


class FakeTimestral(FakeModel):
    def forecast(self, history, prediction_length, known_covariates):
        self.asked.append({"target": history, "features": None if known_covariates is None else known_covariates[0]})
        values = _paths(history, prediction_length, WIDE)[None, None].view(FakeTensor)
        return types.SimpleNamespace(quantile_levels=tuple(WIDE), quantiles=values)


@pytest.fixture(autouse=True)
def loaded(monkeypatch):
    """Install the stand-ins, and list the models that get loaded."""
    models = []

    def keep(model):
        models.append(model)
        return model

    cuda = types.SimpleNamespace(is_available=lambda: False)
    modules = {
        "torch": types.SimpleNamespace(cuda=cuda, as_tensor=np.asarray, device=str, __version__="2.0+cpu"),
        "chronos": types.SimpleNamespace(BaseChronosPipeline=types.SimpleNamespace(
            from_pretrained=lambda name, device_map: keep(FakeChronos(name, device_map)))),
        "timesfm": types.SimpleNamespace(
            TimesFM_2p5_200M_torch=lambda **settings: keep(FakeTimesFM(**settings)),
            ForecastConfig=lambda **settings: types.SimpleNamespace(**settings)),
        "timesfm3": types.SimpleNamespace(TimesFM3Forecaster=types.SimpleNamespace(
            from_pretrained=lambda name, device: keep(FakeTimesFM3(name, device)))),
        "timestral": types.SimpleNamespace(TimestralForecaster=types.SimpleNamespace(
            from_pretrained=lambda name, device: keep(FakeTimestral(name, device)))),
        "huggingface_hub": types.SimpleNamespace(hf_hub_download=lambda repo, file: f"{repo}/{file}"),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    model_cache.clear()
    yield models
    model_cache.clear()


def _forecast(method, params=None, *, history=HISTORY, horizon=3, exog_future=None, **kwargs):
    # The engine passes these with every call.
    settings = {"ci_alpha": None, "as_of": None, "quantity": "price", "timeframe": "H1", **kwargs}
    return ForecastRegistry.get(method).forecast(history, horizon, 24, params or {}, exog_future=exog_future, **settings)


def test_every_list_of_these_methods_is_the_same():
    in_registry = {
        name for name in ForecastRegistry.get_all_method_names() if ForecastRegistry.get(name).category == "pretrained"
    }

    assert in_registry == set(PRETRAINED_METHODS) <= set(_FORECAST_METHODS)
    for name in PRETRAINED_METHODS:
        assert ForecastRegistry.get(name).name == name
        assert name in GPU_BACKED_FORECAST_METHODS
        assert list(default_space(name, "price")) == ["context_length"]


@pytest.mark.parametrize("method", PRETRAINED_METHODS)
def test_forecast_is_the_median_of_the_default_model(method, loaded):
    result = _forecast(method)

    assert result.forecast.tolist() == pytest.approx([104.0, 105.0, 106.0])
    assert result.ci_values is None
    assert "quantiles" not in result.metadata and "diagnostics" not in result.metadata
    assert result.params_used == {
        "model_name": ForecastRegistry.get(method).MODEL, "device": "cpu", "context_length": 5,
    }
    assert len(loaded) == 1


@pytest.mark.parametrize("method", PRETRAINED_METHODS)
def test_model_is_loaded_once_and_sees_the_latest_bars(method, loaded):
    _forecast(method)
    result = _forecast(method, {"context_length": 3})

    assert len(loaded) == 1
    seen = loaded[0].asked[-1]
    assert np.asarray(seen["target"] if isinstance(seen, dict) else seen).tolist() == [101.0, 105.0, 104.0]
    assert result.params_used["context_length"] == 3


@pytest.mark.parametrize("method", CHRONOS)
def test_any_chronos_checkpoint_can_be_chosen(method, loaded):
    result = _forecast(method, {"model_name": "amazon/chronos-bolt-tiny"})

    assert loaded[0].name == result.params_used["model_name"] == "amazon/chronos-bolt-tiny"
    assert result.forecast.tolist() == pytest.approx([104.0, 105.0, 106.0])


@pytest.mark.parametrize("name", [
    r"\\files.example\share\model", "//files.example/share/model", r"\/files.example\share", r"/\files.example\share",
    " //files.example/share", "https://files.example/model", "file://files.example/model",
    r"\??\UNC\files.example\share", r"\\?\UNC\files.example\share",
])
@pytest.mark.parametrize("method", ["chronos3", "timesfm"])
def test_a_model_on_another_computer_is_refused_before_anybody_looks_for_it(method, name, monkeypatch):
    """For one look at such a folder, Windows sends that computer the login of the user."""
    monkeypatch.setattr(pretrained.PretrainedMethod, "_load", lambda *_: pytest.fail("The library looked for it."))
    words = "or a folder on this computer"
    with pytest.raises(ValueError, match=words):
        _forecast(method, {"model_name": name})
    refused = forecast_parameter_error(method, {"model_name": name})
    assert refused["error_code"] == "invalid_forecast_model" and words in refused["error"]


def test_timesfm_reads_a_local_folder_or_downloads_the_weights(loaded, tmp_path):
    _forecast("timesfm")
    _forecast("timesfm", {"model_name": str(tmp_path)})

    assert [model.name for model in loaded] == ["google/timesfm-2.5-200m-pytorch/model.safetensors", str(tmp_path)]
    assert loaded[0].model.device == "cpu"
    assert (loaded[0].config.max_context, loaded[0].config.max_horizon) == (5, 3)


@pytest.mark.parametrize("method", PRETRAINED_METHODS)
def test_range_and_extra_quantiles_come_from_the_model(method):
    result = _forecast(method, {"quantiles": ["0.2", 0.9]}, ci_alpha=0.2)

    lower, upper = result.ci_values
    assert lower.tolist() == pytest.approx([100.0, 101.0, 102.0])
    assert upper.tolist() == pytest.approx([108.0, 109.0, 110.0])
    assert list(result.metadata["quantiles"]) == ["0.2", "0.9"]
    assert result.metadata["quantiles"]["0.2"] == pytest.approx([101.0, 102.0, 103.0])


@pytest.mark.parametrize("method", ["chronos_bolt", "timesfm", "timesfm3"])
def test_range_beyond_the_deciles_is_extended_and_not_cut_off(method):
    wide, wider = (_forecast(method, ci_alpha=alpha).ci_values for alpha in (0.1, 0.05))

    # The chance to end further outside halves from 20 to 10% between the last two deciles, which are 1 apart.
    assert wide[1].tolist() == pytest.approx([109.0, 110.0, 111.0])
    assert wide[0].tolist() == pytest.approx([99.0, 100.0, 101.0])
    assert wider[1].tolist() == pytest.approx([110.0, 111.0, 112.0])


def test_quantiles_in_the_wrong_order_are_sorted():
    values = np.array([[5.0, 4.0, 6.0]])

    assert pretrained._values_at([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], values).ravel().tolist() == pytest.approx([4.0, 5.0, 6.0])


@pytest.mark.parametrize("method", PRETRAINED_METHODS)
def test_forecast_of_volume_is_never_negative_but_a_return_can_be(monkeypatch, method):
    monkeypatch.setattr(forecast_engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    monkeypatch.setattr(forecast_engine, "_get_available_methods", lambda: (method,))
    volume = np.array([1.0, 0.0, 9.0, 0.0])

    def ask(**changes):
        return forecast_engine.forecast_engine("EURUSD", "H1", method, 3, ci_alpha=0.2, params={"quantiles": [0.2]}, **{
            "prefetched_df": hourly(np.full(4, 1.1), volume), "target_spec": {"column": "tick_volume"}, **changes,
        })

    answer = ask()
    assert (answer["forecast_target"], answer["lower_target"]) == ([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])
    assert answer["quantiles"]["0.2"] == [0.0, 0.0, 0.0]
    assert ask(target_spec={"column": "tick_volume", "transform": "diff"})["lower_target"][0] == pytest.approx(-13.0)
    # A model that fails is not called a zero.
    monkeypatch.setattr(type(ForecastRegistry.get(method)), "predict", lambda *_: (DECILES, np.full((3, 9), -1e8)))
    assert ask()["error_code"] == "invalid_forecast_path"


def test_noncommercial_weights_are_named_in_the_answer():
    warnings = {method: _forecast(method).metadata.get("warnings", []) for method in PRETRAINED_METHODS}

    assert "timesfm-non-commercial-license-v1.0" in warnings.pop("timesfm3")[0]
    assert not any(warnings.values())


def test_noncommercial_weights_are_named_by_what_uses_them(monkeypatch):
    monkeypatch.setattr(forecast_registry, "get_available_forecast_methods", lambda: ("naive", "timesfm3", "chronos3"))
    monkeypatch.setattr(backtest_engine, "read_methods", lambda methods, quantity: methods)
    monkeypatch.setattr(backtest_engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    note = [pretrained.TimesFM3Method.LICENSE_NOTE]
    settings = dict.fromkeys(("lookback", "steps", "spacing", "start", "end", "features", "dimred_method", "dimred_params"))

    def of_ensemble(*members):
        return _forecast("ensemble", {"methods": list(members)}).metadata.get("warnings")

    def of_backtest(method, **params):
        return backtest_engine.read_setup("EURUSD", "H1", 3, "price", [method], params=params, **settings).warnings

    assert of_ensemble("naive", "timesfm3") == of_backtest("timesfm3") == of_backtest("ensemble", methods="naive,timesfm3") == note
    assert of_ensemble("naive", "chronos3") is None
    assert of_backtest("chronos3") == []


@pytest.mark.parametrize("method", WITH_FEATURES)
def test_features_reach_the_model_with_a_row_per_feature(method, loaded):
    past, future = np.arange(10.0).reshape(5, 2), np.arange(10.0, 16.0).reshape(3, 2)
    result = _forecast(method, {"context_length": 4}, exog_used=past, exog_future=future)

    asked = loaded[0].asked[0]
    if method in CHRONOS:
        assert {name: row.tolist() for name, row in asked["past_covariates"].items()} == {"x0": [2, 4, 6, 8], "x1": [3, 5, 7, 9]}
        assert {name: row.tolist() for name, row in asked["future_covariates"].items()} == {"x0": [10, 12, 14], "x1": [11, 13, 15]}
    else:
        assert asked["features"].tolist() == [[2, 4, 6, 8, 10, 12, 14], [3, 5, 7, 9, 11, 13, 15]]
    # What the engine checks before it reports a forecast with features.
    assert result.metadata["diagnostics"]["feature_consumption"] == {
        "status": "consumed", "historical_consumed": True, "future_consumed": True,
        "historical_rows": 5, "future_rows": 3, "n_features": 2, "adapter_columns": ["x0", "x1"],
    }


@pytest.mark.parametrize("method", PRETRAINED_METHODS)
def test_only_models_that_read_features_announce_and_confirm_it(method):
    adapter = ForecastRegistry.get(method)
    result = _forecast(method, exog_used=np.ones((5, 1)), exog_future=np.ones((3, 1)))

    assert adapter.supports_historical_exog is adapter.supports_future_exog is (method in WITH_FEATURES)
    assert ("diagnostics" in result.metadata) is (method in WITH_FEATURES)


@pytest.mark.parametrize("past, future, message", [
    (None, np.ones((3, 1)), "the past bars and for the coming ones"),
    (np.ones((5, 1)), None, "the past bars and for the coming ones"),
    (np.ones((4, 1)), np.ones((3, 1)), "for 5 past and 3 coming bars, but there are 1 features with 4 past"),
    (np.ones((5, 2)), np.ones((3, 1)), "2 features with 5 past bars and 1 with 3 coming ones"),
])
def test_incomplete_features_are_refused(past, future, message):
    with pytest.raises(ValueError, match=message):
        _forecast("chronos3", exog_used=past, exog_future=future)


@pytest.mark.parametrize("quantiles", ["0.5", [0], [1.0], [float("nan")], ["high"], [None]])
def test_impossible_quantiles_are_refused(quantiles):
    with pytest.raises(ValueError, match="numbers between 0 and 1"):
        _forecast("chronos3", {"quantiles": quantiles})


def test_impossible_context_length_is_refused():
    with pytest.raises(ValueError, match="context_length must be an integer"):
        _forecast("chronos3", {"context_length": 0})


def test_gpu_is_the_default_if_there_is_one(monkeypatch):
    monkeypatch.setattr(sys.modules["torch"].cuda, "is_available", lambda: True)

    assert [pretrained._device(name) for name in (None, "auto", "cuda", "cuda:1", "CPU")] == ["cuda", "cuda", "cuda", "cuda:1", "cpu"]


def test_missing_gpu_is_explained():
    assert pretrained._device(None) == pretrained._device("auto") == "cpu"
    with pytest.raises(ValueError, match="cannot use one.*Leave device out"):
        _forecast("chronos3", {"device": "cuda"})


def test_broken_library_is_reported_with_its_error_and_first_cause(monkeypatch):
    def fail(name):
        try:
            raise RuntimeError("operator torchvision::nms does not exist")
        except RuntimeError as exc:
            raise ModuleNotFoundError("Could not import module 'PreTrainedModel'") from exc

    monkeypatch.setattr(pretrained.importlib, "import_module", fail)
    with pytest.raises(RuntimeError) as error:
        _forecast("chronos3")
    assert str(error.value) == (
        "The package chronos cannot be loaded: Could not import module 'PreTrainedModel'; caused by: "
        "operator torchvision::nms does not exist. Run python -m pip check to see which packages do not fit together."
    )


def test_model_that_cannot_be_downloaded_is_explained(monkeypatch):
    def fail(name, device_map):
        raise OSError("We couldn't connect to 'https://huggingface.co'.\nMore details")

    monkeypatch.setattr(sys.modules["chronos"].BaseChronosPipeline, "from_pretrained", fail)
    with pytest.raises(RuntimeError, match="amazon/chronos-9 cannot be loaded: We couldn't connect to 'https://huggingface.co'. Its first.*local folder"):
        _forecast("chronos3", {"model_name": "amazon/chronos-9"})


def test_answer_of_the_wrong_length_is_refused(monkeypatch):
    monkeypatch.setattr(FakeTimesFM3, "predict", lambda self, *args, **kwargs: types.SimpleNamespace(quantiles=np.ones((2, 9))))
    with pytest.raises(ValueError, match=r"returned an array of shape \(2, 9\) for 3 bars and 9 quantiles"):
        _forecast("timesfm3")
