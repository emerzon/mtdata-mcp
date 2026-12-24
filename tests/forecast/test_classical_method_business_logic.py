from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.methods import classical as cl


def test_classical_base_metadata_via_naive_method():
    method = cl.NaiveMethod()
    assert method.name == "naive"
    assert method.category == "classical"
    assert method.supports_features == {
        "price": True,
        "return": True,
        "volatility": True,
        "ci": False,
    }
    assert cl.ThetaMethod().supports_features["ci"] is False


def test_naive_and_drift_forecasts_return_expected_values():
    series = pd.Series([10.0, 12.0, 15.0])

    naive = cl.NaiveMethod().forecast(series, horizon=3, seasonality=0, params={})
    assert np.allclose(naive.forecast, [15.0, 15.0, 15.0])
    assert naive.params_used == {}

    with pytest.raises(ValueError, match="requires at least 1 data point"):
        cl.NaiveMethod().forecast(pd.Series(dtype=float), horizon=2, seasonality=0, params={})

    drift = cl.DriftMethod().forecast(series, horizon=3, seasonality=0, params={})
    assert np.allclose(drift.forecast, [17.5, 20.0, 22.5])
    assert drift.params_used == {"slope": 2.5}

    with pytest.raises(ValueError, match="requires at least 2 data points"):
        cl.DriftMethod().forecast(pd.Series([5.0]), horizon=2, seasonality=0, params={})

    with pytest.raises(ValueError, match="requires at least 2 data points"):
        cl.DriftMethod().forecast(pd.Series(dtype=float), horizon=2, seasonality=0, params={})

    with pytest.raises(ValueError, match="finite"):
        cl.DriftMethod().forecast(pd.Series([5.0, np.nan, 9.0]), horizon=2, seasonality=0, params={})


def test_an_unchanged_price_has_no_return_and_a_steady_one_the_average_return():
    prices = pd.Series([100.0, 101.0, 99.0, 104.0])
    returns = np.log(prices).diff().dropna()
    assert cl.NaiveMethod().forecast(returns, 3, 0, {}, quantity="return").forecast.tolist() == [0.0, 0.0, 0.0]
    drift = cl.DriftMethod().forecast(returns, 3, 0, {}, quantity="return").forecast
    np.testing.assert_allclose(drift, np.log(104 / 100) / 3)
    # Other values, such as volume, keep the last one.
    assert cl.NaiveMethod().forecast(returns, 2, 0, {}, quantity="price").forecast.tolist() == [returns.iloc[-1]] * 2


def test_seasonal_naive_validation_and_repeating_pattern():
    method = cl.SeasonalNaiveMethod()
    with pytest.raises(ValueError, match="Insufficient data"):
        method.forecast(pd.Series([1.0, 2.0]), horizon=1, seasonality=3, params={})
    with pytest.raises(ValueError, match="Insufficient data"):
        method.forecast(pd.Series([1.0, 2.0]), horizon=1, seasonality=0, params={})
    with pytest.raises(ValueError, match="finite"):
        method.forecast(pd.Series([1.0, 2.0, np.nan, 4.0]), horizon=2, seasonality=2, params={})

    out = method.forecast(pd.Series([1.0, 2.0, 3.0, 4.0]), horizon=5, seasonality=2, params={})
    assert np.allclose(out.forecast, [3.0, 4.0, 3.0, 4.0, 3.0])
    assert out.params_used == {"seasonality": 2}


def test_theta_forecast_tracks_trend_and_reports_alpha_and_slope():
    method = cl.ThetaMethod()
    series = pd.Series([2.0, 4.0, 6.0, 8.0])
    out = method.forecast(series, horizon=2, seasonality=0, params={})

    # On linear data y=2t, OLS slope should be near 2.
    assert out.params_used is not None
    assert 0.0 < out.params_used["alpha"] <= 1.0
    assert out.params_used["trend_slope"] == pytest.approx(2.0, abs=1e-10)
    assert out.params_used["seasonality"] == 0
    assert out.forecast.shape == (2,)
    assert np.all(out.forecast > 0.0)


def test_theta_forecast_rejects_non_finite_series_values():
    method = cl.ThetaMethod()

    with pytest.raises(ValueError, match="finite"):
        method.forecast(pd.Series([2.0, np.nan, 6.0]), horizon=2, seasonality=0, params={})


def test_theta_forecast_deseasonalizes_and_restores_a_cycle():
    method = cl.ThetaMethod()
    trend = 10.0 + 0.5 * np.arange(24, dtype=float)
    seasonal = np.tile(np.array([-2.0, 1.0, 3.0, -2.0]), 6)
    series = pd.Series(trend + seasonal)

    out = method.forecast(series, horizon=8, seasonality=4, params={})
    nonseasonal = method.forecast(series, horizon=8, seasonality=0, params={"seasonality": 0})

    assert (out.params_used["seasonality"], nonseasonal.params_used["seasonality"]) == (4, 0)
    assert not np.allclose(out.forecast, nonseasonal.forecast)
    assert np.allclose(np.diff(out.forecast[:4]), np.diff(out.forecast[4:]))


def test_theta_uses_a_season_only_if_asked_to_or_if_the_history_shows_one():
    prices = pd.Series(100 + np.cumsum(np.random.default_rng(3).normal(0, 0.1, 300)))
    seasons = [
        cl.ThetaMethod().forecast(prices, 5, 24, params).params_used["seasonality"] for params in ({}, {"seasonality": 24})
    ]
    assert seasons == [0, 24]


def test_theta_forecast_rejects_noncanonical_parameters():
    with pytest.raises(ValueError, match="takes no parameter but seasonality"):
        cl.ThetaMethod().forecast(
            pd.Series([1.0, 2.0, 3.0]),
            horizon=2,
            seasonality=1,
            params={"alpha": 0.2},
        )


def test_theta_forecast_uses_native_statsmodels_backend():
    out = cl.ThetaMethod().forecast(
        pd.Series([2.0, 4.0, 6.0, 8.0]),
        horizon=2,
        seasonality=0,
        params={},
    )

    assert np.all(np.isfinite(out.forecast))
    assert out.ci_values is None
    assert out.params_used["model_name"] == "ThetaModel"
    assert out.params_used["backend"] == "statsmodels"


def test_theta_forecast_reports_native_fit_parameters():
    out = cl.ThetaMethod().forecast(
        pd.Series([2.0, 4.0, 6.0, 8.0]),
        horizon=2,
        seasonality=0,
        params={},
    )

    assert out.params_used["theta"] == 2.0
    assert out.params_used["seasonality"] == 0
    assert out.params_used["trend_slope"] == pytest.approx(2.0, abs=1e-10)

def test_fourier_ols_default_and_custom_params():
    method = cl.FourierOLSMethod()
    series = pd.Series(np.linspace(10.0, 20.0, 24))

    default = method.forecast(series, horizon=3, seasonality=12, params={})
    assert default.params_used == {"seasonality": 0, "terms": 0, "trend": False}
    assert default.forecast == pytest.approx([20.0] * 3)

    asked = method.forecast(series, horizon=3, seasonality=12, params={"seasonality": 12})
    assert asked.params_used == {"seasonality": 12, "terms": 1, "trend": False}
    shown = method.forecast(series + np.tile([1.0, -1.0], 12), horizon=3, seasonality=2, params={})
    assert shown.params_used == {"seasonality": 2, "terms": 1, "trend": False}

    no_seasonality = method.forecast(series, horizon=2, seasonality=0, params={"terms": 2, "trend": None})
    assert no_seasonality.params_used == {"seasonality": 0, "terms": 0, "trend": False}
    assert no_seasonality.forecast == pytest.approx([20.0, 20.0])

    custom = method.forecast(series, horizon=2, seasonality=12, params={"seasonality": 12, "terms": 9, "trend": "true"})
    assert custom.params_used == {"seasonality": 12, "terms": 6, "trend": True}
    assert custom.forecast.shape == (2,)

    seasonality_one = method.forecast(series, horizon=2, seasonality=1, params={"terms": 3, "trend": True})
    assert seasonality_one.params_used == {"seasonality": 0, "terms": 0, "trend": True}
    assert seasonality_one.forecast.shape == (2,)

    with pytest.raises(ValueError, match="finite"):
        method.forecast(pd.Series([10.0, 11.0, np.nan, 13.0]), horizon=2, seasonality=2, params={})
    with pytest.raises(ValueError, match="trend must be true or false"):
        method.forecast(series, horizon=2, seasonality=12, params={"trend": "maybe"})


def test_fourier_ols_continues_a_price_from_its_last_value():
    # The fitted curve ends far below a price that has moved to a new level.
    prices = pd.Series([100.0] * 180 + [110.0] * 20)

    out = cl.FourierOLSMethod().forecast(prices, horizon=5, seasonality=24, params={})

    assert out.forecast == pytest.approx(np.full(5, 110.0), abs=1.0)


def test_fourier_ols_does_not_repeat_the_last_return():
    returns = np.random.default_rng(3).normal(0.0, 0.001, 240)
    returns[-1] = 0.02

    out = cl.FourierOLSMethod().forecast(pd.Series(returns), horizon=5, seasonality=24, params={})

    assert np.max(np.abs(out.forecast)) < 0.002


def test_fourier_ols_continues_a_trend_and_a_seasonal_pattern():
    t = np.arange(1, 109)
    wave = 100.0 + 0.01 * t + np.sin(2.0 * np.pi * t / 24.0)

    out = cl.FourierOLSMethod().forecast(pd.Series(wave[:96]), horizon=12, seasonality=24, params={"trend": True})

    assert out.forecast == pytest.approx(wave[96:], abs=1e-8)


def test_fourier_ols_needs_two_full_cycles_for_a_seasonal_pattern():
    prices = 100.0 + np.cumsum(np.random.default_rng(5).normal(0.0, 0.1, 60))

    out = cl.FourierOLSMethod().forecast(pd.Series(prices), horizon=12, seasonality=288, params={"seasonality": 288, "terms": 3})

    assert out.params_used["terms"] == 0
    assert np.max(np.abs(out.forecast - prices[-1])) < 1.0


@pytest.mark.parametrize(
    "name",
    [
        "forecast_naive",
        "forecast_drift",
        "forecast_seasonal_naive",
        "forecast_theta",
        "forecast_fourier_ols",
    ],
)
def test_classical_legacy_wrappers_removed(name):
    with pytest.raises(AttributeError):
        getattr(cl, name)
