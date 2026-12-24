from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.methods import ets_arima as ea


def test_ets_arima_method_metadata_on_concrete_method():
    method = ea.SESMethod()
    assert method.name == "ses"
    assert method.category == "ets_arima"
    assert method.required_packages == ["statsmodels"]
    assert method.supports_features == {
        "price": True,
        "return": True,
        "volatility": False,
        "ci": False,
    }


def _prices(bars: int = 300, seed: int = 0) -> pd.Series:
    """Prices such as those of EURUSD, which wander at random."""
    return pd.Series(1.1 + np.cumsum(np.random.default_rng(seed).normal(0, 0.001, bars)))


def _trending(bars: int = 200) -> pd.Series:
    return pd.Series(1.1 + 0.002 * np.arange(bars) + np.random.default_rng(1).normal(0, 0.0005, bars))


def _seasonal(period: int, bars: int = 300) -> pd.Series:
    return pd.Series(
        1.1 + 0.01 * np.sin(2 * np.pi * np.arange(bars) / period) + np.random.default_rng(2).normal(0, 0.0005, bars)
    )


@pytest.mark.parametrize("method", [ea.SESMethod, ea.HoltMethod, ea.HoltWintersAddMethod, ea.ETSMethod])
def test_smoothing_requires_statsmodels(monkeypatch, method):
    monkeypatch.setattr(ea, "_SM_ETS_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="requires statsmodels"):
        method().forecast(_prices(), horizon=2, seasonality=24, params={})


def test_ses_repeats_a_weighted_average():
    estimated = ea.SESMethod().forecast(_prices(), horizon=3, seasonality=0, params={})
    assert 0 < estimated.params_used["alpha"] <= 1
    assert np.ptp(estimated.forecast) == 0
    latest = ea.SESMethod().forecast(_prices(), horizon=2, seasonality=0, params={"alpha": "1"})
    assert latest.params_used == {"alpha": 1.0}
    assert latest.forecast == pytest.approx([_prices().iloc[-1]] * 2)


def test_the_trend_of_holt_fades_out_unless_told_otherwise():
    fading = np.diff(ea.HoltMethod().forecast(_trending(), horizon=20, seasonality=0, params={}).forecast)
    assert (fading > 0).all()
    assert fading[-1] < fading[0]
    for damped in (False, "false"):
        lasting = ea.HoltMethod().forecast(_trending(), horizon=20, seasonality=0, params={"damped": damped})
        assert lasting.params_used["damped"] is False
        assert np.ptp(np.diff(lasting.forecast)) == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="damped must be true or false"):
        ea.HoltMethod().forecast(_trending(), horizon=2, seasonality=0, params={"damped": "maybe"})


@pytest.mark.parametrize(("method", "params"), [
    (ea.HoltMethod, {"alpha": 0.3}), (ea.HoltMethod, {"beta": "0.1", "damped": False}),
    (ea.HoltWintersAddMethod, {"gamma": 0.2}), (ea.ETSMethod, {"alpha": 0.4, "trend": "add", "seasonal": "add"}),
    (ea.HoltWintersMulMethod, {"alpha": 0.3, "beta": 0.05, "gamma": 0.1}),
])
def test_given_weights_are_kept_and_the_others_estimated(method, params):
    result = method().forecast(_seasonal(24), horizon=5, seasonality=24, params=params)
    assert np.isfinite(result.forecast).all()
    weights = {name: result.params_used[name] for name in ("alpha", "beta", "gamma") if name in result.params_used}
    assert len(weights) >= 2
    for name, weight in weights.items():
        assert weight == pytest.approx(float(params[name])) if name in params else 0 <= weight <= 1


@pytest.mark.parametrize(("prices", "trend", "seasonal"), [
    (_prices(), None, None), (_trending(), "add", None), (_seasonal(24), None, "add"),
])
def test_ets_uses_a_trend_or_a_season_only_if_the_history_shows_one(prices, trend, seasonal):
    used = ea.ETSMethod().forecast(prices, horizon=5, seasonality=24, params={}).params_used
    assert (used["trend"], used["seasonal"], used["seasonality"]) == (trend, seasonal, 24 if seasonal else 0)
    assert used["damped"] is (trend is not None)


def test_ets_continues_a_season():
    pattern = _seasonal(24, 324)
    result = ea.ETSMethod().forecast(pattern[:300], horizon=24, seasonality=24, params={})
    assert result.forecast == pytest.approx(pattern[300:].to_numpy(), abs=0.003)


@pytest.mark.parametrize(("params", "trend", "damped", "seasonal"), [
    ({"trend": "none", "seasonal": None}, None, False, None),
    ({"trend": "M", "seasonal": "null", "damped": "no"}, "mul", False, None),
    ({"trend": "additive", "seasonal": "multiplicative"}, "add", True, "mul"),
])
def test_the_parts_of_ets_can_be_set(params, trend, damped, seasonal):
    used = ea.ETSMethod().forecast(_seasonal(12), horizon=2, seasonality=12, params=params).params_used
    assert (used["trend"], used["damped"], used["seasonal"]) == (trend, damped, seasonal)


def test_ets_refuses_unknown_parts():
    with pytest.raises(ValueError, match="Invalid ETS trend: 'bad'"):
        ea.ETSMethod().forecast(_prices(), horizon=1, seasonality=0, params={"trend": "bad"})


@pytest.mark.parametrize(("method", "params"), [
    (ea.ETSMethod, {"seasonal": "add"}), (ea.HoltWintersAddMethod, {}), (ea.HoltWintersMulMethod, {}),
])
def test_a_season_that_was_asked_for_has_to_occur_twice(method, params):
    with pytest.raises(ValueError, match="seasonality of at least 2"):
        method().forecast(_prices(), horizon=1, seasonality=1, params={"seasonality": 1, **params})
    with pytest.raises(ValueError, match=r"at least 192 observations \(2 full cycles of 96 bars on M15\); got 150"):
        method().forecast(_prices(150), horizon=12, seasonality=96, params={"seasonality": 96, **params}, timeframe="M15")


@pytest.mark.parametrize(("method", "seasonal"), [(ea.HoltWintersAddMethod, "add"), (ea.HoltWintersMulMethod, "mul")])
def test_holt_winters_without_a_season_is_holt(method, seasonal):
    plain = method().forecast(_prices(), horizon=5, seasonality=24, params={})
    assert (plain.params_used["seasonal"], plain.params_used["seasonality"]) == (None, 0)
    assert plain.forecast == pytest.approx(ea.HoltMethod().forecast(_prices(), horizon=5, seasonality=24, params={}).forecast)
    for prices, params in ((_seasonal(24), {}), (_prices(), {"seasonality": 24})):
        used = method().forecast(prices, horizon=5, seasonality=24, params=params).params_used
        assert (used["seasonal"], used["seasonality"]) == (seasonal, 24)


def test_ets_leaves_out_a_season_that_the_history_cannot_show():
    used = ea.ETSMethod().forecast(_prices(150), horizon=12, seasonality=96, params={}).params_used
    assert used["seasonal"] is None


def test_smoothing_accepts_prices_that_never_move():
    for method in (ea.SESMethod, ea.HoltMethod, ea.ETSMethod):
        assert method().forecast(pd.Series([1.5] * 60), 3, 24, {}).forecast == pytest.approx([1.5] * 3)


def test_arima_requires_statsmodels(monkeypatch):
    monkeypatch.setattr(ea, "_SM_SARIMAX_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="requires statsmodels"):
        ea.ARIMAMethod().forecast(
            pd.Series([1.0, 2.0]),
            horizon=1,
            seasonality=0,
            params={"p": 1, "d": 1, "q": 1},
        )


def test_arima_uses_a_fixed_order_by_default():
    result = ea.ARIMAMethod().forecast(_prices(), horizon=2, seasonality=0, params={"q": None})
    assert result.params_used == {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 0), "trend": "n"}


def test_arima_builds_orders_ci_and_exog_metadata(monkeypatch):
    calls = {}

    class FakePred:
        predicted_mean = np.array([30.0, 31.0], dtype=float)

        def conf_int(self, alpha):
            calls["ci_alpha"] = alpha
            return pd.DataFrame({"lower": [29.0, 30.0], "upper": [31.0, 32.0]})

    class FakeRes:
        def get_forecast(self, steps, exog=None):
            calls["forecast"] = {"steps": steps, "exog": exog}
            return FakePred()

    class FakeSarimax:
        k_params = 2

        def __init__(self, vals, **kwargs):
            calls["init"] = {"vals": vals, **kwargs}

        def fit(self, **kwargs):
            calls["fit"] = kwargs
            return FakeRes()

    monkeypatch.setattr(ea, "_SM_SARIMAX_AVAILABLE", True)
    monkeypatch.setattr(ea, "_SARIMAX", FakeSarimax)

    exog_used = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "x2": [4.0, 5.0, 6.0]})
    exog_future = pd.DataFrame({"x1": [7.0, 8.0], "x2": [9.0, 10.0]})
    out = ea.ARIMAMethod().forecast(
        pd.Series([10.0, 11.0, 12.0]),
        horizon=2,
        seasonality=12,
        params={"p": 2, "d": 0, "q": 1, "trend": "n", "alpha": 0.1},
        exog_future=exog_future,
        exog_used=exog_used,
    )

    assert np.allclose(out.forecast, [30.0, 31.0])
    assert out.ci_values is not None
    assert np.allclose(out.ci_values[0], [29.0, 30.0])
    assert np.allclose(out.ci_values[1], [31.0, 32.0])
    assert out.params_used == {
        "order": (2, 0, 1),
        "seasonal_order": (0, 0, 0, 0),
        "trend": "n",
        "exog": {"n_features": 2},
    }
    assert tuple(calls["init"]["order"]) == (2, 0, 1)
    assert tuple(calls["init"]["seasonal_order"]) == (0, 0, 0, 0)
    assert isinstance(calls["init"]["exog"], np.ndarray)
    assert calls["fit"] == {"method": "lbfgs", "disp": False, "maxiter": 100}
    assert calls["forecast"]["steps"] == 2
    assert isinstance(calls["forecast"]["exog"], np.ndarray)
    assert calls["ci_alpha"] == 0.1


@pytest.mark.parametrize(("prices", "params", "seasonal_order"), [
    (_seasonal(6, 100), {}, (0, 1, 1, 6)), (_prices(100), {}, (0, 0, 0, 0)),
    (_prices(100), {"seasonality": 6}, (0, 1, 1, 6)), (_prices(100), {"Q": 1}, (0, 0, 1, 6)),
    (_prices(100), {"P": 1, "D": None}, (1, 0, 0, 6)), (_seasonal(6, 100), {"P": 0, "D": 0, "Q": 0}, (0, 0, 0, 0)),
    (_seasonal(6, 100), {"seasonal_order": (0, 0, 0, 0)}, (0, 0, 0, 0)), (_prices(100), {"seasonal_order": [0, 1, 0, 4]}, (0, 1, 0, 4)),
])
def test_sarima_has_a_seasonal_part_if_it_is_asked_for_or_the_history_shows_one(prices, params, seasonal_order):
    result = ea.SARIMAMethod().forecast(prices, horizon=1, seasonality=6, params=params)
    assert result.params_used["seasonal_order"] == seasonal_order


def test_arima_without_weights_repeats_the_last_price():
    prices = pd.Series(100 + np.cumsum(np.random.default_rng(2).normal(size=60)))
    answer = ea.ARIMAMethod().forecast(prices, 4, 1, {"p": 0, "q": 0}, ci_alpha=0.05)
    assert answer.forecast == pytest.approx([prices.iloc[-1]] * 4)
    # The band widens with the square root of the time ahead.
    half = (answer.ci_values[1] - answer.ci_values[0]) / 2
    assert half / half[0] == pytest.approx(np.sqrt([1, 2, 3, 4]))
    assert half[0] == pytest.approx(1.96 * np.sqrt(np.mean(np.diff(prices) ** 2)), rel=0.01)


def test_sarima_uses_a_season_that_takes_minutes_only_if_asked_to():
    assert ea.SARIMAMethod().forecast(_seasonal(30, 200), 3, 30, {}).params_used["seasonal_order"] == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="season of 96 bars takes minutes to fit. Give a shorter seasonality"):
        ea.SARIMAMethod().forecast(_prices(60), 3, 96, {"Q": 1})
    asked = {"seasonality": 30, "p": 0, "q": 0, "D": 1}
    assert ea.SARIMAMethod().forecast(_prices(60), 3, 30, asked).params_used["seasonal_order"] == (0, 1, 0, 30)


def test_arima_conf_int_errors_are_reported_in_metadata(monkeypatch):
    class FakePred:
        predicted_mean = np.array([1.0], dtype=float)  # above the average of 2

        def conf_int(self, alpha):
            raise RuntimeError("no ci")

    class FakeRes:
        def get_forecast(self, steps, exog=None):
            return FakePred()

    class FakeSarimax:
        k_params = 2

        def __init__(self, vals, **kwargs):
            pass

        def fit(self, **kwargs):
            return FakeRes()

    monkeypatch.setattr(ea, "_SM_SARIMAX_AVAILABLE", True)
    monkeypatch.setattr(ea, "_SARIMAX", FakeSarimax)
    monkeypatch.setattr(
        "mtdata.forecast.methods.statsforecast.GenericStatsForecastMethod.forecast",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("auto unavailable")),
    )

    out = ea.ARIMAMethod().forecast(pd.Series([1.0, 2.0, 3.0]), horizon=1, seasonality=0, params={})
    assert np.allclose(out.forecast, [3.0])
    assert out.ci_values is None
    assert out.metadata is not None
    assert out.metadata["ci_warning"] == "Failed to compute confidence intervals: no ci"
    assert out.metadata["diagnostics"]["ci"] == {
        "provider": "arima",
        "requested": True,
        "available": False,
        "status": "failed",
        "alpha": 0.05,
        "warning": "Failed to compute confidence intervals: no ci",
        "error": "no ci",
        "error_type": "RuntimeError",
    }


@pytest.mark.parametrize(
    "name",
    ["forecast_ses", "forecast_holt", "forecast_holt_winters", "forecast_sarimax"],
)
def test_legacy_wrappers_removed(name):
    with pytest.raises(AttributeError):
        getattr(ea, name)


@pytest.mark.parametrize("method", [ea.ARIMAMethod, ea.SARIMAMethod])
@pytest.mark.parametrize("seasonality", [1, 0, None])
def test_a_season_of_one_bar_means_no_season(method, seasonality):
    # statsmodels refuses a period of one, so "no season" must reach it as zero.
    series = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=60)))
    result = method().forecast(series, horizon=2, seasonality=seasonality, params={})
    assert result.params_used["seasonal_order"] == (0, 0, 0, 0)
    assert np.isfinite(result.forecast).all()


@pytest.mark.parametrize("params", [{}, {"d": 0}, {"trend": "c"}])
def test_arima_does_not_depend_on_the_size_of_prices(params):
    # EURUSD moves by 0.001 and BTCUSD by 100, but the pattern can be the same.
    expected = ea.ARIMAMethod().forecast(_prices(), horizon=5, seasonality=24, params=params)
    for factor in (1e-3, 1e5):
        result = ea.ARIMAMethod().forecast(_prices() * factor, horizon=5, seasonality=24, params=params)
        assert result.forecast / factor == pytest.approx(expected.forecast)
        assert np.divide(result.ci_values, factor) == pytest.approx(np.asarray(expected.ci_values))


def test_arima_reaches_an_answer_for_small_prices():
    # One in six of these fits used to give up.
    for seed in range(20):
        assert np.isfinite(ea.ARIMAMethod().forecast(_prices(100, seed), 5, 24, {}).forecast).all()


@pytest.mark.parametrize(("params", "trend"), [
    ({}, "n"), ({"trend": None}, "n"), ({"d": 0}, "c"), ({"order": [1, 0, 1]}, "c"), ({"d": 0, "trend": "n"}, "n"),
    ({"trend": "c"}, "c"),
])
def test_arima_adds_a_constant_only_without_differences(params, trend):
    assert ea.ARIMAMethod().forecast(_prices(), 2, 24, params).params_used["trend"] == trend


def test_seasonal_differences_need_no_constant_either():
    assert ea.SARIMAMethod().forecast(_prices(100), 2, 6, {"d": 0, "D": 1}).params_used["trend"] == "n"


def test_arima_does_not_depend_on_the_size_of_its_inputs():
    rng = np.random.default_rng(4)
    volume = rng.normal(5.0, 1.0, 205)
    prices = pd.Series(1.1 + 0.002 * volume[:200] + rng.normal(0, 0.0001, 200))
    paths = [
        ea.ARIMAMethod().forecast(
            prices, 5, 0, {"p": 0, "d": 0, "q": 0}, exog_used=volume[:200, None] * factor,
            exog_future=volume[200:, None] * factor,
        ).forecast
        for factor in (1.0, 1e6)
    ]
    assert paths[0] == pytest.approx(paths[1])
    assert paths[0] == pytest.approx(1.1 + 0.002 * volume[200:], abs=0.0005)
