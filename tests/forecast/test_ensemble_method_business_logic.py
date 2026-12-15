from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_registry as registry
from mtdata.forecast.interface import ForecastResult
from mtdata.forecast.methods.ensemble import EnsembleMethod


@pytest.fixture
def components(monkeypatch):
    def install(predictors):
        calls = []

        def get(name):
            def forecast(series, horizon, seasonality, params):
                calls.append((name, len(series), dict(params)))
                return ForecastResult(
                    forecast=predictors[name](series, horizon, params),
                )

            return SimpleNamespace(forecast=forecast)

        monkeypatch.setattr(registry.ForecastRegistry, "get", get)
        monkeypatch.setattr(registry.ForecastRegistry, "get_all_method_names", lambda: tuple(predictors))
        monkeypatch.setattr(
            registry,
            "get_forecast_method_availability_snapshot",
            lambda: dict.fromkeys(predictors, True),
        )
        return calls

    return install


def _future_index(series, horizon, params):
    return np.arange(len(series), len(series) + horizon, dtype=float)


def test_ensemble_rmse_weights_remain_non_degenerate(components):
    components({
        "naive": _future_index,
        "theta": lambda s, h, p: _future_index(s, h, p) * 1.000001,
    })
    out = EnsembleMethod().forecast(
        pd.Series(np.arange(40, dtype=float)),
        horizon=2,
        seasonality=1,
        params={"methods": ["naive", "theta"], "mode": "rmse_weighted"},
    )

    weights = out.metadata["weights"]
    assert weights[0] > 0.5
    assert weights[1] > 0.05
    assert sum(weights) == pytest.approx(1.0)
    assert out.metadata["cv_total_rows"] == 12
    assert out.metadata["cv_points_used"] == 6


def test_last_complete_anchor_is_included_when_history_just_fits(components):
    calls = components({"naive": _future_index})
    out = EnsembleMethod().forecast(
        pd.Series(range(33)), 1, 1, {"methods": ["naive"], "mode": "rmse_weighted", "cv_points": 3},
    )
    assert [size for _, size, _ in calls] == [30, 31, 32, 33]
    assert out.metadata["cv_rmse"] == [0.0]


@pytest.mark.parametrize("key", ["cv_points", "min_train_size"])
@pytest.mark.parametrize("value", [0, False, -1, 3.5, "10.0000000000000001"])
def test_invalid_validation_budget_cannot_trigger_unbounded_fits(components, key, value):
    calls = components({"naive": _future_index})
    with pytest.raises(ValueError, match=key):
        EnsembleMethod().forecast(
            pd.Series(range(40)), 1, 1, {"methods": ["naive"], "mode": "rmse_weighted", key: value},
        )
    assert calls == []


def test_ensemble_rmse_weighting_requires_cv_for_every_member(components):
    components({
        "naive": _future_index,
        "theta": lambda s, h, p: np.full(h, np.nan),
    })
    with pytest.raises(ValueError, match="theta"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(40, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "theta"], "mode": "rmse_weighted"},
        )


def test_ensemble_rejects_component_dispatch_exceptions(components):
    def broken(series, horizon, params):
        raise RuntimeError("boom")

    components({"naive": _future_index, "bad": broken})
    with pytest.raises(ValueError, match="bad: boom"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(20, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "bad"], "mode": "average"},
        )


@pytest.mark.parametrize("invalid", (
    None, [1.0], [1.0, np.nan], [1, True], [1, 2, 3], [[1], [2]],
    np.ma.array([1, 2], mask=[True, False]), np.array([1, 2j]),
))
def test_ensemble_rejects_invalid_component_forecasts(components, invalid):
    components({"naive": _future_index, "bad": lambda s, h, p: invalid})
    with pytest.raises(ValueError, match="bad:"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(20, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "bad"]},
        )


def test_intermittent_component_is_compared_on_shared_validation_anchors(components):
    components({
        "naive": lambda s, *_: [1000 if len(s) == 37 else 1],
        "theta": lambda s, *_: [np.nan if len(s) == 37 else 1],
    })
    result = EnsembleMethod().forecast(
        pd.Series(np.zeros(40)), 1, 1, {"methods": ["naive", "theta"], "mode": "rmse_weighted"},
    )
    assert result.metadata["cv_valid_per_method"] == [6, 5]
    assert result.metadata["cv_total_rows"] == 6
    assert result.metadata["cv_points_used"] == result.metadata["cv_rows_used"] == 5
    assert result.metadata["cv_rmse"] == [1.0, 1.0]
    assert result.metadata["weights"] == [0.5, 0.5]


@pytest.mark.parametrize("scale", [1e-200, 1e200, 7e307])
def test_rmse_weighting_is_independent_of_target_units(components, scale):
    components({"naive": lambda *_: [scale], "theta": lambda *_: [2 * scale]})
    result = EnsembleMethod().forecast(
        pd.Series(np.zeros(40)), 1, 1, {"methods": ["naive", "theta"], "mode": "rmse_weighted"},
    )
    np.testing.assert_allclose(np.array(result.metadata["cv_rmse"]) / scale, [1, 2])
    assert result.metadata["weights"][0] == pytest.approx(1 / (1 + np.exp(-2 / 3)))


@pytest.mark.parametrize("invalid", [[1, 2, 3], [True, 2], [[1, 2]]])
def test_invalid_cv_path_cannot_train_weights_even_if_final_forecast_is_valid(components, invalid):
    components({"naive": _future_index, "bad": lambda s, h, p: invalid if len(s) < 40 else [1, 2]})
    with pytest.raises(ValueError, match="valid CV forecasts for: bad"):
        EnsembleMethod().forecast(
            pd.Series(range(40)), 2, 1, {"methods": ["naive", "bad"], "mode": "rmse_weighted"},
        )


@pytest.mark.parametrize(
    "coefficients,semantics,weights",
    [([2.0, 1.0], "normalized_coefficients", [2.0 / 3.0, 1.0 / 3.0]),
     ([1.0, -2.0], "raw_coefficients", [1.0, -2.0])],
)
def test_ensemble_stacking_preserves_fitted_coefficients(components, coefficients, semantics, weights):
    components({
        "linear": _future_index,
        "quadratic": lambda s, h, p: _future_index(s, h, p) ** 2,
    })
    index = np.arange(50, dtype=float)
    series = pd.Series(0.5 + coefficients[0] * index + coefficients[1] * index ** 2)
    out = EnsembleMethod().forecast(
        series,
        horizon=2,
        seasonality=1,
        params={"methods": ["linear", "quadratic"], "mode": "stacking"},
    )

    future = np.array([50.0, 51.0])
    np.testing.assert_allclose(
        out.forecast, 0.5 + coefficients[0] * future + coefficients[1] * future ** 2,
    )
    assert out.metadata["coefficients"] == pytest.approx(coefficients)
    assert out.metadata["weights"] == pytest.approx(weights)
    assert out.metadata["weight_semantics"] == semantics
    assert out.metadata["intercept"] == pytest.approx(0.5)


def test_stacking_cannot_attribute_coefficients_to_collinear_forecasts(components):
    components({"linear": _future_index, "offset": lambda *args: _future_index(*args) + 1})
    with pytest.raises(ValueError, match="full-rank"):
        EnsembleMethod().forecast(
            pd.Series(range(40)), 1, 1, {"methods": ["linear", "offset"], "mode": "stacking"},
        )


def test_ensemble_averages_registered_components_and_deduplicates_names(components):
    calls = components({
        "naive": lambda s, h, p: np.array([1.0, 2.0]),
        "theta": lambda s, h, p: np.array([3.0, 4.0]),
    })
    out = EnsembleMethod().forecast(
        pd.Series(np.arange(20, dtype=float)),
        horizon=2,
        seasonality=1,
        params={"methods": ["naive", "theta", "naive"], "weights": [1.0, 3.0]},
    )

    assert [call[0] for call in calls] == ["naive", "theta"]
    assert out.forecast.tolist() == [2.5, 3.5]
    assert out.metadata["components"] == {"naive": [1.0, 2.0], "theta": [3.0, 4.0]}


@pytest.mark.parametrize("weights", ([0.25], [0.2, 0.3, 0.5], [True, 1], [-1, 2], "1,,2"))
def test_ensemble_rejects_invalid_manual_weights(components, weights):
    components({"naive": _future_index, "theta": _future_index})
    with pytest.raises(ValueError, match="exactly 2"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(20, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "theta"], "weights": weights},
        )


def test_ensemble_does_not_silently_replace_overflowing_weights_with_an_equal_average(components):
    components({"naive": lambda *_: [1], "theta": lambda *_: [4]})
    out = EnsembleMethod().forecast(
        pd.Series([3, 4]), 1, 1, {"methods": ["naive", "theta"], "weights": [1.6e308, 8e307]},
    )
    assert out.metadata["weights"] == pytest.approx([2 / 3, 1 / 3])
    assert out.forecast.tolist() == pytest.approx([2])


def test_learned_ensemble_weights_cannot_silently_override_manual_ones(components):
    components({"naive": _future_index, "theta": _future_index})
    with pytest.raises(ValueError, match="mode=average"):
        EnsembleMethod().forecast(
            pd.Series(range(40)), 1, 1, {"methods": ["naive", "theta"], "mode": "stacking", "weights": [1, 2]},
        )


def test_ensemble_rejects_unavailable_requested_components(components):
    components({"naive": _future_index})
    with pytest.raises(ValueError, match="sf_autoarima"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(20, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "sf_autoarima"]},
        )


def test_ensemble_rejects_insufficient_cv_instead_of_downgrading(components):
    components({"naive": _future_index, "theta": _future_index})
    with pytest.raises(ValueError, match="requires at least 3"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(20, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "theta"], "mode": "rmse_weighted"},
        )


def test_ensemble_rejects_removed_bma_mode(components):
    components({"naive": _future_index, "theta": _future_index})
    with pytest.raises(ValueError, match="rmse_weighted"):
        EnsembleMethod().forecast(
            pd.Series(np.arange(20, dtype=float)),
            horizon=2,
            seasonality=1,
            params={"methods": ["naive", "theta"], "mode": "bma"},
        )


def test_ensemble_params_applied_metadata(components):
    calls = components({"naive": _future_index, "theta": _future_index})
    out = EnsembleMethod().forecast(
        pd.Series(np.arange(20, dtype=float)),
        horizon=2,
        seasonality=1,
        params={
            "methods": ["naive", "theta"],
            "method_params": {"naive": {"alpha": 0.5}, "theta": {}},
        },
    )

    assert out.metadata["params_applied"] == {"naive": {"alpha": 0.5}}
    assert calls == [("naive", 20, {"alpha": 0.5}), ("theta", 20, {})]
