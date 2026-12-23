from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import common as common_mod
from mtdata.forecast.methods import statsforecast as sfm


class _DummyStatsMethod(sfm.StatsForecastMethod):
    @property
    def name(self) -> str:
        return "dummy_stats"

    def _get_model(self, seasonality: int, params):
        return {"model": "dummy", "seasonality": seasonality}


def test_statsforecast_param_coercion_uses_shared_cli_rules():
    assert sfm._coerce_params(
        {
            "enabled": "true",
            "missing": "null",
            "code": '"001"',
            "rate": "1e-3",
            "invalid": "nan",
            "nested": '{"period": "12", "flags": ["false", "2"]}',
            "tuple": ("3", "none"),
        }
    ) == {
        "enabled": True,
        "missing": None,
        "code": "001",
        "rate": 0.001,
        "invalid": "nan",
        "nested": {"period": 12, "flags": [False, 2]},
        "tuple": (3, None),
    }


def test_statsforecast_forecast_rejects_invalid_ci_alpha(monkeypatch):
    fake_stats_mod = ModuleType("statsforecast")
    fake_stats_mod.StatsForecast = object
    monkeypatch.setitem(sys.modules, "statsforecast", fake_stats_mod)
    monkeypatch.setattr(
        common_mod,
        "_create_training_dataframes",
        lambda *args, **kwargs: (pd.DataFrame({"y": [1.0]}), None, None),
    )

    with pytest.raises(ValueError, match="ci_alpha must be between 0 and 1"):
        _DummyStatsMethod().forecast(pd.Series([1.0, 2.0, 3.0]), horizon=1, seasonality=1, params={}, ci_alpha=1.0)


def test_statsforecast_forecast_requires_unique_id_rows(monkeypatch):
    class FakeStatsForecast:
        def __init__(self, models, freq):
            self.models = models

        def fit(self, Y_df, X_df=None):
            return None

        def predict(self, h, X_df=None, level=None):
            return pd.DataFrame({"dummy_stats": [1.0]})

    fake_stats_mod = ModuleType("statsforecast")
    fake_stats_mod.StatsForecast = FakeStatsForecast
    monkeypatch.setitem(sys.modules, "statsforecast", fake_stats_mod)
    monkeypatch.setattr(
        common_mod,
        "_create_training_dataframes",
        lambda *args, **kwargs: (pd.DataFrame({"y": [1.0]}), None, None),
    )

    monkeypatch.setattr(
        common_mod,
        "_extract_forecast_values",
        lambda *args, **kwargs: pd.Series([1.0]).to_numpy(),
    )

    result = _DummyStatsMethod().forecast(
        pd.Series([1.0, 2.0, 3.0]), horizon=1, seasonality=1, params={}
    )
    assert list(result.forecast) == [1.0]


def test_statsforecast_forecast_records_ci_diagnostics_when_columns_missing(monkeypatch):
    class FakeStatsForecast:
        def __init__(self, models, freq):
            self.models = models

        def fit(self, Y_df, X_df=None):
            return None

        def predict(self, h, X_df=None, level=None):
            return pd.DataFrame(
                {
                    "unique_id": ["ts"],
                    "dummy_stats": [1.0],
                }
            )

    fake_stats_mod = ModuleType("statsforecast")
    fake_stats_mod.StatsForecast = FakeStatsForecast
    monkeypatch.setitem(sys.modules, "statsforecast", fake_stats_mod)
    monkeypatch.setattr(
        common_mod,
        "_create_training_dataframes",
        lambda *args, **kwargs: (pd.DataFrame({"y": [1.0]}), None, None),
    )
    monkeypatch.setattr(
        common_mod,
        "_extract_forecast_values",
        lambda *args, **kwargs: pd.Series([1.0]).to_numpy(),
    )

    res = _DummyStatsMethod().forecast(pd.Series([1.0, 2.0, 3.0]), horizon=1, seasonality=1, params={}, ci_alpha=0.05)

    assert res.ci_values is None
    assert res.metadata["diagnostics"]["ci"]["available"] is False
    assert res.metadata["diagnostics"]["ci"]["status"] == "unavailable"
    assert res.metadata["diagnostics"]["ci"]["level"] == 95


def test_generic_statsforecast_get_model_wraps_constructor_type_errors(monkeypatch):
    fake_stats_mod = ModuleType("statsforecast")
    models_mod = ModuleType("statsforecast.models")

    class NeedsArg:
        def __init__(self, required):
            self.required = required

    models_mod.NeedsArg = NeedsArg
    fake_stats_mod.models = models_mod

    monkeypatch.setitem(sys.modules, "statsforecast", fake_stats_mod)
    monkeypatch.setitem(sys.modules, "statsforecast.models", models_mod)

    method = sfm.GenericStatsForecastMethod()

    with pytest.raises(ValueError, match="Invalid parameters for StatsForecast model NeedsArg"):
        method._get_model(1, {"model_name": "NeedsArg"})


@pytest.mark.parametrize(
    ("model", "day", "given", "season"),
    [
        ("AutoARIMA", 24, {}, 24),
        ("AutoARIMA", 96, {}, 1),  # would take minutes
        ("AutoARIMA", 96, {"season_length": 96}, 96),
        ("AutoETS", 288, {}, 1),
        ("HoltWinters", 288, {}, 288),
        ("SeasonalNaive", 1_440, {}, 1_440),
        ("AutoTheta", 0, {}, 1),
    ],
)
def test_slow_models_leave_out_a_long_season_unless_it_is_given(model, day, given, season):
    pytest.importorskip("statsforecast")
    built = sfm.GenericStatsForecastMethod()._get_model(day, {"model_name": model, **given})
    assert built.season_length == season


def test_a_model_that_cannot_do_without_a_long_season_says_so():
    pytest.importorskip("statsforecast")
    with pytest.raises(ValueError, match="takes minutes with a season of 1440 bars. Give a shorter season_length"):
        sfm.GenericStatsForecastMethod()._get_model(1_440, {"model_name": "HoltWinters"})


@pytest.mark.parametrize(("given", "approximation"), [({}, True), ({"approximation": False}, False)])
def test_auto_arima_compares_its_candidates_by_approximation(given, approximation):
    pytest.importorskip("statsforecast")
    assert sfm.GenericStatsForecastMethod()._get_model(1, given).approximation is approximation


def test_the_answer_names_the_season_that_was_used():
    pytest.importorskip("statsforecast")
    prices = pd.Series(100 + np.cumsum(np.random.default_rng(1).normal(size=250)))
    method = sfm.GenericStatsForecastMethod()
    answer = method.forecast(prices, 3, 96, {"model_name": "AutoETS"})
    assert answer.params_used == {"seasonality": 1, "model_name": "AutoETS"}
    assert np.isfinite(answer.forecast).all()


def test_statsforecast_legacy_wrapper_removed():
    assert not hasattr(sfm, "forecast_statsforecast")
