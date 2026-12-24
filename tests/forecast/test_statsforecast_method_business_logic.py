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

    NeedsArg.__module__ = "statsforecast.models"
    models_mod.NeedsArg = NeedsArg
    fake_stats_mod.models = models_mod

    monkeypatch.setitem(sys.modules, "statsforecast", fake_stats_mod)
    monkeypatch.setitem(sys.modules, "statsforecast.models", models_mod)

    method = sfm.GenericStatsForecastMethod()

    with pytest.raises(ValueError, match="Invalid parameters for StatsForecast model NeedsArg"):
        method._get_model(1, {"model_name": "NeedsArg"})


def _walk(bars: int = 300) -> pd.Series:
    return pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 1e-3, bars))))


def _daily(period: int, bars: int = 300) -> pd.Series:
    """Prices that are higher in the first half of every season."""
    return _walk(bars) * (1 + 0.01 * (np.arange(bars) % period < period // 2))


@pytest.mark.parametrize(
    ("model", "prices", "day", "given", "season"),
    [
        ("AutoTheta", _daily(24), 24, {}, 24),
        ("AutoTheta", _walk(), 24, {}, 0),  # the history shows none
        ("AutoTheta", _walk(), 24, {"season_length": 24}, 24),
        ("AutoTheta", _walk(), 0, {}, 0),
        ("AutoETS", _daily(48), 48, {}, 0),  # would take long
        ("AutoETS", _daily(24), 24, {}, 24),
        ("SeasonalNaive", _walk(), 48, {}, 48),
        ("Naive", _daily(24), 24, {}, 0),
        ("TBATS", _daily(24), 24, {}, 24),  # knows a list of seasons
        ("AutoTBATS", _walk(), 24, {}, 0),
        ("MFLES", _walk(), 24, {}, 0),
    ],
)
def test_a_season_is_used_if_it_was_asked_for_or_shows(model, prices, day, given, season):
    pytest.importorskip("statsforecast")
    answer = sfm.GenericStatsForecastMethod().forecast(prices, 3, day, {"model_name": model, **given})
    assert answer.params_used == {"seasonality": season, "model_name": model, **given}
    assert np.isfinite(answer.forecast).all()


@pytest.mark.parametrize(("model", "without"), [("HoltWinters", "Holt"), ("MSTL", "AutoETS")])
def test_seasonal_models_also_work_without_a_season(model, without):
    pytest.importorskip("statsforecast")
    method = sfm.GenericStatsForecastMethod()
    assert type(method._get_model(1, {"model_name": model})).__name__ == without
    assert type(method._get_model(1, {"model_name": model, "season_length": 1})).__name__ == without
    assert type(method._get_model(24, {"model_name": model})).__name__ == model
    plain = method.forecast(_walk(), 5, 24, {"model_name": model})
    assert plain.params_used["seasonality"] == 0
    assert plain.forecast == pytest.approx([_walk().iloc[-1]] * 5, rel=0.01)


def test_tbats_draws_no_line_through_old_prices():
    pytest.importorskip("statsforecast")
    model = sfm.GenericStatsForecastMethod()._get_model(1, {"model_name": "TBATS"})
    assert (model.use_trend, model.use_boxcox) == (False, False)
    asked = sfm.GenericStatsForecastMethod()._get_model(1, {"model_name": "tbats", "use_trend": True})
    assert (asked.use_trend, asked.use_boxcox) == (True, False)


def test_arima_takes_differences_by_default():
    # The library's own default is the average of the whole history.
    pytest.importorskip("statsforecast")
    prices = _walk() * np.linspace(1, 1.5, 300)
    answer = sfm.GenericStatsForecastMethod().forecast(prices, 3, 24, {"model_name": "ARIMA"})
    assert answer.forecast == pytest.approx([prices.iloc[-1]] * 3, rel=0.02)


@pytest.mark.parametrize(("given", "approximation"), [({}, True), ({"approximation": False}, False)])
def test_auto_arima_compares_its_candidates_by_approximation(given, approximation):
    pytest.importorskip("statsforecast")
    assert sfm.GenericStatsForecastMethod()._get_model(1, given).approximation is approximation


def test_unknown_models_are_refused_with_the_known_names():
    pytest.importorskip("statsforecast")
    with pytest.raises(ValueError, match="Unknown StatsForecast model: Thetaa. Available: ADIDA, .*Theta.*ZeroModel"):
        sfm.GenericStatsForecastMethod()._get_model(1, {"model_name": "Thetaa"})
    with pytest.raises(ValueError, match="Unknown StatsForecast model: ConformalIntervals"):
        sfm.GenericStatsForecastMethod()._get_model(1, {"model_name": "ConformalIntervals"})


@pytest.mark.parametrize("model", ["CrostonClassic", "GARCH", "ZeroModel", "AutoMFLES", "HoltWinters"])
def test_models_that_cannot_forecast_prices_have_no_method_name(model):
    from mtdata.forecast.forecast_validation import forecast_method_resolution_error

    error = forecast_method_resolution_error(f"sf_{model.lower()}")["error"]
    assert error.startswith(f"Invalid method: sf_{model.lower()}. StatsForecast's {model} ")
    assert error.endswith(f"To use it anyway, set library to statsforecast and method to {model}.")
    assert sfm.dropped_alias_note("sf_theta") is None


def test_statsforecast_legacy_wrapper_removed():
    assert not hasattr(sfm, "forecast_statsforecast")
