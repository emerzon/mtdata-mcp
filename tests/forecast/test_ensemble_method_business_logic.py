from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine as fe
from mtdata.forecast import forecast_registry as registry
from mtdata.forecast.interface import ForecastMethod, ForecastResult
from mtdata.forecast.methods.ensemble import EnsembleMethod


@pytest.fixture
def components(monkeypatch):
    """Replace the methods by functions of the history, and record how they were called."""
    def install(predictors):
        calls = []

        def get(name):
            def forecast(series, horizon, seasonality, params, **settings):
                calls.append((name, len(series), dict(params), settings))
                return ForecastResult(forecast=predictors[name](series, horizon))

            return SimpleNamespace(forecast=forecast, settings_for=lambda params: [{"name": "seasonality"}])

        monkeypatch.setattr(registry.ForecastRegistry, "get", get)
        monkeypatch.setattr(registry.ForecastRegistry, "get_all_method_names", lambda: tuple(predictors))
        monkeypatch.setattr(
            registry, "get_forecast_method_availability_snapshot", lambda: dict.fromkeys(predictors, True),
        )
        return calls

    return install


def combine(values, horizon=1, settings=None, **params):
    return EnsembleMethod().forecast(pd.Series(values, dtype=float), horizon, 1, params, **(settings or {}))


def ahead(series, horizon):
    """Continues the numbers 0, 1, 2 ... exactly."""
    return np.arange(len(series), len(series) + horizon, dtype=float)


def test_the_default_is_the_plain_average_of_three_methods():
    prices = 100 + np.cumsum(np.random.default_rng(1).normal(size=300))
    answer = combine(prices, 5)
    assert list(answer.metadata["components"]) == ["naive", "theta", "fourier_ols"]
    # Three times 0.3333 says no more than the names.
    assert answer.metadata["methods"] == ["naive", "theta", "fourier_ols"]
    assert "weights" not in answer.metadata
    assert answer.forecast == pytest.approx(np.mean(list(answer.metadata["components"].values()), axis=0))
    assert answer.params_used == {
        "methods": ["naive", "theta", "fourier_ols"], "mode": "average", "expose_components": True,
    }


@pytest.mark.parametrize("names", ["naive,theta", "naive theta", " Naive , THETA ", ["naive", "theta", "naive"]])
def test_methods_can_be_a_list_or_text_and_count_once(components, names):
    calls = components({"naive": lambda *_: [1, 2], "theta": lambda *_: [3, 4]})
    answer = combine(range(20), 2, methods=names, weights=[1, 3], expose_components="false")
    assert [call[0] for call in calls] == ["naive", "theta"]
    assert answer.forecast.tolist() == [2.5, 3.5]
    assert answer.metadata == {"weights": {"naive": 0.25, "theta": 0.75}}


def test_methods_hear_what_is_forecast_but_not_which_range_was_asked_for(components):
    calls = components({"naive": lambda *_: [1]})
    combine(range(20), methods="naive", settings={"quantity": "return", "timeframe": "H1", "ci_alpha": 0.1})
    assert calls == [("naive", 20, {}, {"quantity": "return", "timeframe": "H1"})]


def test_settings_reach_their_method(components):
    calls = components({"theta": lambda *_: [1], "naive": lambda *_: [1]})
    answer = combine(range(20), methods="naive,theta", method_params={"Theta": {"seasonality": 24}, "naive": {}})
    assert [call[2] for call in calls] == [{}, {"seasonality": 24}]
    assert answer.params_used["method_params"] == {"theta": {"seasonality": 24}}


@pytest.mark.parametrize(("settings", "message"), [
    ({"holt": {"damped": False}}, "settings for methods that are not combined: holt"),
    ({"theta": {"season": 24}}, "season"),
    ({"theta": 24}, "must name settings per method"),
    ("theta", "must name settings per method"),
])
def test_wrong_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        combine(range(60), methods="naive,theta", method_params=settings)


@pytest.mark.parametrize(("params", "message"), [
    ({"methods": []}, "list of method names"),
    ({"methods": ""}, "list of method names"),
    ({"methods": 3}, "list of method names"),
    ({"methods": "naive,ensemble"}, "unavailable or unknown: ensemble"),
    ({"methods": "naive,thetaa"}, "unavailable or unknown: thetaa"),
    ({"mode": "stacking"}, "average or rmse_weighted"),
    ({"mode": "bma"}, "average or rmse_weighted"),
    ({"mode": "rmse_weighted", "weights": [1, 1, 1]}, "require mode=average"),
    ({"expose_components": "maybe"}, "true or false"),
])
def test_wrong_requests_are_refused(params, message):
    with pytest.raises(ValueError, match=message):
        combine(range(60), **params)


@pytest.mark.parametrize("weights", ([0.25], [0.2, 0.3, 0.5], [True, 1], [-1, 2], [0, 0], "1,,2"))
def test_invalid_weights_are_refused(components, weights):
    components({"naive": ahead, "theta": ahead})
    with pytest.raises(ValueError, match="exactly 2 numbers"):
        combine(range(20), methods="naive,theta", weights=weights)


def test_huge_weights_keep_their_ratio(components):
    components({"naive": lambda *_: [1], "theta": lambda *_: [4]})
    answer = combine([3, 4], methods="naive,theta", weights=[1.6e308, 8e307])
    assert answer.metadata["weights"] == {"naive": 0.6667, "theta": 0.3333}
    assert answer.forecast.tolist() == pytest.approx([2])


@pytest.mark.parametrize("answer", (
    None, [1.0], [1.0, np.nan], [1, True], [1, 2, 3], [[1], [2]],
    np.ma.array([1, 2], mask=[True, False]), np.array([1, 2j]),
))
def test_a_method_with_an_invalid_forecast_is_named(components, answer):
    components({"naive": ahead, "bad": lambda *_: answer})
    with pytest.raises(ValueError, match="Ensemble method bad did not return one finite value per bar"):
        combine(range(20), 2, methods="naive,bad")


def test_a_method_that_fails_is_named_with_its_reason(components):
    def broken(*_):
        raise RuntimeError("boom")

    components({"naive": ahead, "bad": broken})
    with pytest.raises(ValueError, match="Ensemble method bad failed: boom"):
        combine(range(20), 2, methods="naive,bad")


# --- weights from recent errors --------------------------------------------------------


def test_weights_fall_with_the_square_of_recent_errors(components):
    components({"near": lambda s, h: ahead(s, h) + 1, "far": lambda s, h: ahead(s, h) - 3})
    answer = combine(range(60), 2, methods="near,far", mode="rmse_weighted")
    assert answer.metadata["cv_rmse"] == pytest.approx({"near": 1, "far": 3})
    assert answer.metadata["weights"] == pytest.approx({"near": 0.9, "far": 0.1})
    assert answer.forecast == pytest.approx([60 + 0.9 - 0.3, 61 + 0.9 - 0.3])
    assert (answer.params_used["cv_points"], answer.params_used["min_train_size"]) == (6, 30)


@pytest.mark.parametrize("scale", [1e-200, 1e200, 7e307])
def test_weights_do_not_depend_on_units(components, scale):
    components({"naive": lambda *_: [scale], "theta": lambda *_: [2 * scale]})
    answer = combine(np.zeros(40), methods="naive,theta", mode="rmse_weighted")
    assert answer.metadata["cv_rmse"]["theta"] / scale == pytest.approx(2)
    assert answer.metadata["weights"] == pytest.approx({"naive": 0.8, "theta": 0.2})


def test_methods_without_any_error_share_the_weight(components):
    components({"naive": ahead, "theta": ahead, "holt": lambda s, h: ahead(s, h) + 1})
    answer = combine(range(60), methods="naive,theta,holt", mode="rmse_weighted")
    assert answer.metadata["weights"] == {"naive": 0.5, "theta": 0.5, "holt": 0}


def test_the_tests_end_with_the_newest_complete_window(components):
    calls = components({"naive": ahead})
    combine(range(34), 2, methods="naive", mode="rmse_weighted", cv_points=3)
    assert [size for _, size, *_ in calls] == [32, 31, 30, 34]


def test_too_little_history_for_the_tests_is_an_error(components):
    calls = components({"naive": ahead})
    with pytest.raises(ValueError, match="needs 34 bars to test its methods; 33 are available"):
        combine(range(33), 2, methods="naive", mode="rmse_weighted", cv_points=3)
    assert calls == []


@pytest.mark.parametrize("key", ["cv_points", "min_train_size"])
@pytest.mark.parametrize("value", [0, False, -1, 3.5, "10.0000000000000001"])
def test_an_invalid_number_of_tests_starts_no_fits(components, key, value):
    calls = components({"naive": ahead})
    with pytest.raises(ValueError, match=key):
        combine(range(40), methods="naive", mode="rmse_weighted", **{key: value})
    assert calls == []


def test_a_method_that_fails_on_past_bars_is_named(components):
    components({"naive": ahead, "bad": lambda s, h: ahead(s, h) if len(s) == 40 else None})
    with pytest.raises(ValueError, match="Ensemble method bad did not return"):
        combine(range(40), methods="naive,bad", mode="rmse_weighted")


# --- through the engine ----------------------------------------------------------------


def _history(bars=160):
    times = 1_700_000_000 - 1_700_000_000 % 3_600 + 3_600 * np.arange(bars)
    return pd.DataFrame({"time": times.astype(float), "close": 100 + np.sin(np.arange(bars))})


def test_a_member_can_have_a_season_of_its_own():
    history = _history()  # repeats after 2 * pi bars, not after a day
    alone = fe.forecast_engine(
        symbol="BTCUSD", timeframe="H1", method="theta", horizon=2, prefetched_df=history, params={"seasonality": 6},
    )
    combined = _engine(params={"methods": "naive,theta", "method_params": {"theta": {"seasonality": 6}}})
    assert alone["params_used"]["seasonality"] == 6
    assert combined["ensemble"]["components"]["theta"] == pytest.approx(alone["forecast_price"])


def _engine(**settings):
    return fe.forecast_engine(
        symbol="BTCUSD", timeframe="H1", method="ensemble", horizon=2, prefetched_df=_history(), **settings,
    )


def test_the_engine_lists_weights_and_forecasts_per_method():
    answer = _engine(params={"methods": "naive,theta", "weights": "1,3"})
    parts = answer["ensemble"]["components"]
    assert answer["ensemble"]["weights"] == {"naive": 0.25, "theta": 0.75}
    assert answer["forecast_price"] == pytest.approx(0.25 * np.array(parts["naive"]) + 0.75 * np.array(parts["theta"]))


@pytest.mark.parametrize(("params", "message"), [
    ({"mode": "stacking"}, "Ensemble mode must be average or rmse_weighted"),
    ({"methods": "naive,thetaa"}, "unavailable or unknown: thetaa"),
])
def test_the_engine_reports_wrong_settings(params, message):
    assert message in _engine(params=params)["error"]


def test_methods_that_need_the_history_get_only_what_was_known(monkeypatch):
    seen = []

    class Curious(ForecastMethod):
        name = "naive"

        def prepare_forecast_call(self, params, call_kwargs, context):
            return params, {**call_kwargs, "context": context}

        def forecast(self, series, horizon, seasonality, params, exog_future=None, *, context, **kwargs):
            assert context.timeframe == "H1" and context.quantity == "price"
            assert context.history_df["close"].tolist() == series.tolist()
            seen.append(len(series))
            return ForecastResult(forecast=np.full(horizon, series.iloc[-1]))

    monkeypatch.setattr(registry.ForecastRegistry, "_methods", {**registry.ForecastRegistry._methods, "naive": Curious})
    answer = _engine(params={"methods": "naive", "mode": "rmse_weighted", "cv_points": 2})
    assert answer["success"] is True
    assert seen == [158, 157, 160]
