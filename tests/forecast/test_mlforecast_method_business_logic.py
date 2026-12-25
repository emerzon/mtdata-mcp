from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import common as common_mod
from mtdata.forecast.methods import mlforecast as mlm


class _DummyMLMethod(mlm.MLForecastMethod):
    @property
    def name(self) -> str:
        return "dummy_ml"

    def _get_model(self, params):
        return {"model": "dummy"}


def _install(monkeypatch, forecaster):
    """Stand in for the mlforecast package."""
    package, transforms = ModuleType("mlforecast"), ModuleType("mlforecast.target_transforms")
    package.MLForecast = forecaster
    transforms.Differences, transforms.LocalStandardScaler = list, lambda: "scaled"
    monkeypatch.setitem(sys.modules, "mlforecast", package)
    monkeypatch.setitem(sys.modules, "mlforecast.target_transforms", transforms)


def test_mlforecast_base_metadata_on_concrete_method():
    method = _DummyMLMethod()
    assert method.name == "dummy_ml"
    assert method.category == "machine_learning"
    assert method.required_packages == ["mlforecast"]
    assert method.supports_features == {
        "price": True,
        "return": True,
        "volatility": True,
        "ci": False,
    }


def test_mlforecast_forecast_raises_runtime_on_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlforecast", ModuleType("mlforecast"))
    with pytest.raises(RuntimeError, match="Failed to import mlforecast"):
        _DummyMLMethod().forecast(pd.Series([1.0, 2.0, 3.0]), horizon=1, seasonality=0, params={})


def test_mlforecast_forecast_with_default_lags_and_exog(monkeypatch):
    calls = {}

    class FakeMLForecast:
        def __init__(self, models, freq, lags, target_transforms=None):
            calls["init"] = {"models": models, "freq": freq, "lags": lags, "target_transforms": target_transforms}

        def fit(self, df, static_features=None, **kwargs):
            calls["fit"] = {"df": df, "static_features": static_features, "kwargs": kwargs}

        def predict(self, h, X_df=None, **kwargs):
            calls["predict"] = {"h": h, "X_df": X_df, **kwargs}
            return pd.DataFrame(
                {
                    "unique_id": ["ts", "ts", "ts"],
                    "ds": [6, 7, 8],
                    "dummy_ml": [11.0, 12.0, 13.0],
                }
            )

    _install(monkeypatch, FakeMLForecast)

    exog_used = np.arange(6, dtype=float).reshape(-1, 1)
    exog_future = np.array([[10.0], [11.0], [12.0]])
    out = _DummyMLMethod().forecast(
        pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        horizon=3,
        seasonality=5,
        params={"custom": 7},
        exog_future=exog_future,
        exog_used=exog_used,
    )

    assert np.allclose(out.forecast, [11.0, 12.0, 13.0])
    assert out.ci_values is None
    assert out.params_used == {"custom": 7, "lags": list(range(1, 11)), "differences": 1}
    assert calls["init"]["freq"] == 1
    assert calls["init"]["lags"] == list(range(1, 11))
    assert calls["init"]["target_transforms"] == [[1], "scaled"]
    # MLForecast 1.x: historical exog are merged into the train frame
    assert list(calls["fit"]["df"].columns) == ["unique_id", "ds", "y", "x0"]
    assert calls["fit"]["df"]["x0"].tolist() == exog_used[:, 0].tolist()
    assert calls["fit"]["static_features"] == []
    assert calls["predict"]["h"] == 3
    assert calls["predict"]["X_df"]["x0"].tolist() == exog_future[:, 0].tolist()
    assert out.metadata == {
        "diagnostics": {
            "feature_consumption": {
                "status": "consumed",
                "historical_consumed": True,
                "future_consumed": True,
                "historical_rows": 6,
                "future_rows": 3,
                "n_features": 1,
                "adapter_columns": ["x0"],
            }
        }
    }


def test_mlforecast_train_accepts_historical_exog_without_future_exog(monkeypatch):
    calls = {}

    class FakeMLForecast:
        def __init__(self, models, freq, lags, target_transforms=None):
            calls["init"] = {"models": models, "freq": freq, "lags": lags}

        def fit(self, df, static_features=None, **kwargs):
            calls["fit"] = {"df": df, "static_features": static_features, "kwargs": kwargs}

    _install(monkeypatch, FakeMLForecast)

    method = _DummyMLMethod()
    monkeypatch.setattr(method, "serialize_artifact", lambda _artifact: b"artifact")
    exog_used = np.arange(8, dtype=float).reshape(-1, 1)

    result = method.train(
        pd.Series(np.linspace(1.0, 2.0, 8)),
        horizon=2,
        seasonality=3,
        params={},
        exog=exog_used,
    )

    assert result.artifact_bytes == b"artifact"
    assert result.params_used == {"lags": list(range(1, 11)), "differences": 1}
    assert calls["fit"]["df"]["x0"].tolist() == exog_used[:, 0].tolist()
    assert calls["fit"]["static_features"] == []
    assert result.metadata == {
        "diagnostics": {
            "feature_consumption": {
                "status": "historical_consumed",
                "historical_consumed": True,
                "future_consumed": False,
                "historical_rows": 8,
                "future_rows": 0,
                "n_features": 1,
                "adapter_columns": ["x0"],
            }
        }
    }


@pytest.mark.parametrize(
    ("exog_used", "exog_future", "expected_message"),
    [
        (
            np.ones((4, 1)),
            None,
            "historical exog present but future exog absent",
        ),
        (
            None,
            np.ones((2, 1)),
            "historical exog absent but future exog present",
        ),
    ],
)
def test_mlforecast_prediction_rejects_exog_presence_mismatch(
    exog_used,
    exog_future,
    expected_message,
):
    with pytest.raises(ValueError, match=expected_message):
        _DummyMLMethod().predict_with_model(
            object(),
            pd.Series([1.0, 2.0, 3.0, 4.0]),
            horizon=2,
            seasonality=1,
            params={},
            exog_used=exog_used,
            exog_future=exog_future,
        )


def test_mlforecast_forecast_without_exog_uses_simple_fit_and_predict(monkeypatch):
    calls = {}

    class FakeMLForecast:
        def __init__(self, models, freq, lags, target_transforms=None):
            calls["lags"] = lags

        def fit(self, df, static_features=None, **kwargs):
            calls["fit_df"] = df
            calls["static_features"] = static_features

        def predict(self, h, X_df=None, **kwargs):
            calls["predict_x"] = X_df
            return pd.DataFrame({"unique_id": ["ts"], "dummy_ml": [9.0]})

    _install(monkeypatch, FakeMLForecast)

    monkeypatch.setattr(
        common_mod,
        "_create_training_dataframes",
        lambda *args, **kwargs: (pd.DataFrame({"y": [1.0]}), None, None),
    )
    monkeypatch.setattr(common_mod, "_extract_forecast_values", lambda Yf, horizon, method_name: np.array([9.0], dtype=float))

    out = _DummyMLMethod().forecast(
        pd.Series([1.0, 2.0]),
        horizon=1,
        seasonality=0,
        params={"lags": [2, 4], "differences": 0},
    )

    assert np.allclose(out.forecast, [9.0])
    assert out.params_used == {"lags": [2, 4], "differences": 0}
    assert calls["lags"] == [2, 4]
    assert list(calls["fit_df"].columns) == ["y"]
    assert calls["static_features"] is None
    assert calls["predict_x"] is None


def test_mlforecast_forecast_wraps_runtime_errors(monkeypatch):
    class FakeMLForecast:
        def __init__(self, models, freq, lags, target_transforms=None):
            pass

        def fit(self, df, static_features=None, **kwargs):
            raise ValueError("fit exploded")

    _install(monkeypatch, FakeMLForecast)
    monkeypatch.setattr(
        common_mod,
        "_create_training_dataframes",
        lambda *args, **kwargs: (pd.DataFrame({"y": [1.0]}), None, None),
    )

    with pytest.raises(ValueError, match="fit exploded"):
        _DummyMLMethod().forecast(pd.Series([1.0, 2.0]), horizon=1, seasonality=0, params={})


def test_mlforecast_forecast_requires_unique_id_rows(monkeypatch):
    class FakeMLForecast:
        def __init__(self, models, freq, lags, target_transforms=None):
            pass

        def fit(self, df, static_features=None, **kwargs):
            return None

        def predict(self, h, X_df=None, **kwargs):
            return pd.DataFrame({"dummy_ml": [9.0]})

    _install(monkeypatch, FakeMLForecast)
    monkeypatch.setattr(
        common_mod,
        "_create_training_dataframes",
        lambda *args, **kwargs: (pd.DataFrame({"y": [1.0]}), None, None),
    )

    monkeypatch.setattr(
        common_mod,
        "_extract_forecast_values",
        lambda Yf, horizon, method_name: np.array([9.0], dtype=float),
    )
    result = _DummyMLMethod().forecast(
        pd.Series([1.0, 2.0]), horizon=1, seasonality=0, params={}
    )
    assert list(result.forecast) == [9.0]


def test_mlforecast_random_forest_get_model(monkeypatch):
    captured = {}
    sklearn_mod = ModuleType("sklearn")
    ensemble_mod = ModuleType("sklearn.ensemble")

    class FakeRF:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

    ensemble_mod.RandomForestRegressor = FakeRF
    monkeypatch.setitem(sys.modules, "sklearn", sklearn_mod)
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", ensemble_mod)

    model = mlm.MLFRandomForest()._get_model({"n_estimators": "55", "max_depth": 4})
    assert isinstance(model, FakeRF)
    assert captured["kwargs"] == {
        "n_estimators": 55, "max_depth": 4, "min_samples_leaf": 0.05, "max_features": 1 / 3, "random_state": 42,
    }
    assert mlm.MLFRandomForest().required_packages == ["mlforecast", "scikit-learn"]


def test_mlforecast_lightgbm_get_model(monkeypatch):
    captured = {}
    lgbm_mod = ModuleType("lightgbm")

    class FakeLGBM:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

    lgbm_mod.LGBMRegressor = FakeLGBM
    monkeypatch.setitem(sys.modules, "lightgbm", lgbm_mod)

    model = mlm.MLFLightGBM()._get_model(
        {"n_estimators": "10", "learning_rate": "0.1", "num_leaves": "16", "max_depth": "6"}
    )
    assert isinstance(model, FakeLGBM)
    assert captured["kwargs"] == {
        "n_estimators": 10,
        "learning_rate": 0.1,
        "num_leaves": 16,
        "max_depth": 6,
        "min_child_samples": 50,
        "random_state": 42,
        "verbosity": -1,
    }
    assert mlm.MLFLightGBM().required_packages == ["mlforecast", "lightgbm"]


def test_generic_mlforecast_uses_approved_models_only(monkeypatch):
    method = mlm.GenericMLForecastMethod()
    assert type(method._get_model({})).__name__ == "Ridge"

    with pytest.raises(ValueError, match="not allowed"):
        method._get_model({"model": "missing.module.Class"})

    with pytest.raises(ValueError, match="not allowed"):
        method._get_model({"model": "fake_models.FakeModel"})

    original_import_module = mlm.importlib.import_module

    def fake_import_module(name, package=None):
        if name == "sklearn.ensemble":
            raise ImportError("forced import failure")
        return original_import_module(name, package)

    monkeypatch.setattr(mlm.importlib, "import_module", fake_import_module)
    with pytest.raises(ValueError, match="Could not import ML model"):
        method._get_model({"model": "sklearn.ensemble.RandomForestRegressor"})


def test_settings_that_a_model_names_only_in_get_params_reach_it(monkeypatch):
    class XGBRegressor:
        """Names its settings like the original, which is not installed everywhere."""

        def __init__(self, *, objective="reg:squarederror", **kwargs):
            self.settings = {"objective": objective, "n_estimators": None, **kwargs}

        def get_params(self):
            return self.settings

    monkeypatch.setitem(sys.modules, "xgboost", ModuleType("xgboost"))
    sys.modules["xgboost"].XGBRegressor = XGBRegressor
    method, params = mlm.GenericMLForecastMethod(), {"model": "xgboost.XGBRegressor", "n_estimators": 7, "lags": 3}
    assert {"objective", "n_estimators", "lags"} < {setting["name"] for setting in method.settings_for(params)}
    assert method._get_model({**params, "symbol": "EURUSD"}).settings == {
        "objective": "reg:squarederror", "n_estimators": 7,
    }


@pytest.mark.parametrize("verbosity", [None, 1])
def test_lightgbm_prints_only_on_request(capfd, verbosity):
    pytest.importorskip("lightgbm")
    pytest.importorskip("mlforecast")
    params = {"model": "lightgbm.LGBMRegressor", "n_estimators": 2}
    if verbosity is not None:
        params["verbosity"] = verbosity
    mlm.GenericMLForecastMethod().forecast(_walk(), 2, 24, params)
    assert ("[LightGBM]" in capfd.readouterr().out) is (verbosity is not None)


@pytest.mark.parametrize("module, setting", [
    ("lightgbm.sklearn", {"verbosity": -1}), ("xgboost.sklearn", {"verbosity": 0}), ("catboost.core", {"verbose": False}),
    ("sklearn.ensemble._forest", {}),
])
def test_libraries_that_print_are_asked_not_to(module, setting):
    assert mlm._quiet(type("Model", (), {"__module__": module})) == setting


@pytest.mark.parametrize("name", ["forecast_mlf_rf", "forecast_mlf_lightgbm"])
def test_mlforecast_legacy_wrappers_removed(name):
    with pytest.raises(AttributeError):
        getattr(mlm, name)


def test_mlforecast_public_params_do_not_advertise_rolling_agg():
    for method_cls in (mlm.MLFRandomForest, mlm.MLFLightGBM, mlm.GenericMLForecastMethod):
        names = {row["name"] for row in method_cls.PARAMS}
        assert "rolling_agg" not in names


def _walk(bars: int = 400, seed: int = 1) -> pd.Series:
    return pd.Series(100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 1e-3, bars))))


@pytest.mark.parametrize("method", [mlm.MLFLightGBM, mlm.MLFRandomForest, mlm.GenericMLForecastMethod])
def test_price_forecasts_start_at_the_last_price(method):
    pytest.importorskip("mlforecast")
    # Prices end far above everything seen before. A tree that learns prices never forecasts such a level.
    prices = pd.concat([_walk(), _walk(20) * 1.2], ignore_index=True)
    answer = method().forecast(prices, 5, 24, {})
    assert answer.params_used["differences"] == 1
    assert answer.forecast == pytest.approx([prices.iloc[-1]] * 5, rel=0.02)
    levels = method().forecast(prices, 5, 24, {"differences": 0})
    if method is not mlm.GenericMLForecastMethod:
        assert (levels.forecast < 0.95 * prices.iloc[-1]).all()


@pytest.mark.parametrize("quantity", ["price", "return"])
def test_no_model_depends_on_the_unit_of_the_prices(quantity):
    pytest.importorskip("mlforecast")
    # SVR ignores errors below 0.1. It took all changes of EURUSD for nothing and ran away from the price.
    prices = 1.1 * _walk() / 100
    series = prices if quantity == "price" else np.log(prices).diff().dropna().reset_index(drop=True)
    small, large = (
        mlm.GenericMLForecastMethod().forecast(unit * series, 12, 24, {"model": "sklearn.svm.SVR"}, quantity=quantity).forecast
        for unit in (1, 1e5)
    )
    np.testing.assert_allclose(small, large / 1e5, rtol=1e-6)
    ends_at = small[-1] / prices.iloc[-1] - 1 if quantity == "price" else small.sum()
    assert abs(ends_at) < 0.004


@pytest.mark.parametrize("bars, changes", [(3, 1), (40, 0)])
def test_other_targets_are_learned_from_changes_only_if_they_stay_away_from_their_average(bars, changes):
    pytest.importorskip("mlforecast")
    # An average over 14 bars, like the ATR, keeps its level for some bars, but not for forty.
    smooth = pd.Series(np.random.default_rng(3).lognormal(0, 0.5, 600)).ewm(alpha=1 / 14).mean()
    used = [mlm.MLFLightGBM().forecast(smooth, bars, 24, {}, quantity=name).params_used["differences"] for name in ("other", "price")]
    assert used == [changes, 1]


def test_returns_are_learned_as_they_are():
    pytest.importorskip("mlforecast")
    returns = pd.Series(np.random.default_rng(2).normal(0, 1e-3, 400))
    returns.iloc[-1] = 0.05
    answer = mlm.MLFLightGBM().forecast(returns, 5, 24, {})
    assert answer.params_used["differences"] == 0
    assert np.abs(answer.forecast).max() < 0.002


def test_a_season_is_learned_only_if_the_history_shows_one():
    pytest.importorskip("mlforecast")
    dips = _walk() * (1 - 0.003 * (np.arange(400) % 24 == 21))
    assert mlm.MLFLightGBM().forecast(dips, 5, 24, {}).params_used["lags"] == [*range(1, 11), 24]
    assert mlm.MLFLightGBM().forecast(_walk(), 5, 24, {}).params_used["lags"] == [*range(1, 11)]


@pytest.mark.parametrize("value", [2, -1, "often"])
def test_impossible_differences_are_refused(value):
    pytest.importorskip("mlforecast")
    with pytest.raises(ValueError):
        mlm.MLFLightGBM().forecast(_walk(), 5, 24, {"differences": value})


def test_lags_can_be_a_number():
    pytest.importorskip("mlforecast")
    assert mlm.MLFLightGBM().forecast(_walk(), 2, 24, {"lags": 3}).params_used["lags"] == [1, 2, 3]
