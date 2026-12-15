import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine as engine
from mtdata.forecast.common import empirical_interval_support
from mtdata.forecast.forecast_engine import _format_forecast_output
from mtdata.forecast.methods.analog import AnalogMethod
from mtdata.forecast.requests import (
    ForecastConformalIntervalsRequest,
    ForecastGenerateRequest,
)
from mtdata.forecast.use_cases.compact import (
    _annotate_forecast_generate_quality,
    _forecast_compact_ci,
)


@pytest.mark.parametrize("alpha", [False, True, 2.0, -0.1, np.inf, np.nan, np.array(0.1)])
def test_invalid_alpha_never_defaults_to_another_confidence_level(monkeypatch, alpha):
    monkeypatch.setattr(engine, "_fetch_history", lambda *a, **kw: pytest.fail("fetched history"))
    for request in (ForecastGenerateRequest, ForecastConformalIntervalsRequest):
        with pytest.raises(ValueError, match="ci_alpha"):
            request(symbol="TEST", ci_alpha=alpha)
    assert engine.forecast_engine("TEST", method="analog", ci_alpha=alpha)["error_code"] == "invalid_ci_alpha"
    with pytest.raises(ValueError, match="ci_alpha"):
        AnalogMethod().forecast(pd.Series([100.0] * 80), 2, 1, {"symbol": "TEST", "timeframe": "H1", "ci_alpha": alpha})


def test_conflicting_interval_requests_cannot_mislabel_native_bounds(monkeypatch):
    monkeypatch.setattr(engine, "_fetch_history", lambda *a, **kw: pytest.fail("fetched history"))
    result = engine.forecast_engine("TEST", method="analog", ci_alpha=0.05, params={"ci_alpha": 0.5})
    assert result["error_code"] == "invalid_ci_alpha"


def test_analog_point_only_and_interval_requests_share_the_same_median(monkeypatch):
    method = AnalogMethod()
    paths = [np.full(2, 100.0 + i) for i in range(20)]
    monkeypatch.setattr(method, "_run_single_timeframe", lambda *a, **kw: (paths, [{"score": 1}] * 20))
    args = (pd.Series([100.0] * 80), 2, 1, {"symbol": "TEST", "timeframe": "H1"})
    point = method.forecast(*args, ci_alpha=0)
    bands = method.forecast(*args, ci_alpha=0.1)
    np.testing.assert_array_equal(point.forecast, bands.forecast)
    assert point.ci_values is None and "ci_sample_support" not in point.metadata
    assert bands.ci_values is not None and bands.params_used["ci_alpha"] == 0.1


@pytest.mark.parametrize(("count", "available"), [(1, False), (2, False), (39, False), (40, True)])
def test_analog_interval_support_preserves_point_forecast(monkeypatch, count, available):
    method = AnalogMethod()
    paths = [np.array([100.0 + i / 10, 101.0 + i / 10, 102.0 + i / 10]) for i in range(count)]
    monkeypatch.setattr(
        method, "_run_single_timeframe",
        lambda *args, **kwargs: (paths, [{"score": 0.1, "index": i} for i in range(count)]),
    )
    result = method.forecast(
        pd.Series(np.linspace(95.0, 100.0, 100), name="close"),
        horizon=3, seasonality=1,
        params={"symbol": "EURUSD", "timeframe": "H1", "top_k": count, "ci_alpha": 0.05},
    )
    assert result.forecast.shape == (3,)
    assert np.all(np.isfinite(result.forecast))
    assert (result.ci_values is not None) == available
    support = result.metadata["ci_sample_support"]
    assert support["status"] == ("available" if available else "unavailable")
    assert support["minimum_effective_paths"] == 40
    assert support["effective_paths"] == pytest.approx(count)

    payload = _format_forecast_output(
        forecast_values=result.forecast, last_epoch=1788523200.0, tf_secs=3600,
        horizon=3, base_col="close",
        df=pd.DataFrame({"time": [1788523200.0], "close": [100.0]}),
        ci_alpha=0.05, ci_values=result.ci_values, method="analog", quantity="price",
        denoise_used=False, metadata=result.metadata, symbol="EURUSD", timeframe="H1",
    )
    uncertainty = _forecast_compact_ci(payload)
    assert uncertainty["sample_support"] == support
    assert uncertainty["status"] == support["status"]
    if not available:
        assert "lower_price" not in payload
        assert "effective paths" in uncertainty["reason"]
        assert any("effective paths" in warning for warning in payload["warnings"])
        payload["forecast_reliability"] = "adequate"
        quality = _annotate_forecast_generate_quality(payload)
        assert quality["trust_level"] == "degraded"
        assert "forecast_uncertainty_not_available" in quality["trust_blockers"]


def test_analog_unequal_weights_and_missing_values_reduce_interval_support(monkeypatch):
    method = AnalogMethod()
    paths = [np.array([100.0 + i, 101.0 + i]) for i in range(40)]
    paths[-1][-1] = np.nan
    monkeypatch.setattr(
        method, "_run_single_timeframe",
        lambda *args, **kwargs: (paths, [{"score": 0.1, "index": i} for i in range(40)]),
    )
    result = method.forecast(
        pd.Series(np.linspace(95.0, 100.0, 100), name="close"), 2, 1,
        {"symbol": "EURUSD", "timeframe": "H1", "top_k": 40},
    )
    assert result.ci_values is None
    assert result.params_used["n_paths"] == 39
    assert result.metadata["ci_sample_support"]["effective_paths"] == pytest.approx(39)
    assert empirical_interval_support(n_paths=40, effective_paths=1.5, alpha=0.05)["status"] == "unavailable"


@pytest.mark.parametrize("bad", [[1], [1, 2, 3], [1, True], [1, -1], [1, np.nan], [1, 0]])
def test_partial_analog_paths_cannot_pass_count_gates_or_influence_earlier_steps(monkeypatch, bad):
    method = AnalogMethod()
    monkeypatch.setattr(method, "_run_single_timeframe", lambda *args, **kwargs: (
        [bad, [110, 111], [100, 101]], [{"score": 0}, {"score": 1}, {"score": False}],
    ))
    series = pd.Series([100.0] * 100, name="close")
    params = {"symbol": "TEST", "timeframe": "H1"}
    result = method.forecast(series, 2, 1, params)
    assert result.forecast.tolist() == [110, 111]
    assert result.metadata["ensemble_metrics"]["n_paths"] == 1
    with pytest.raises(RuntimeError, match="expected at least 2 primary"):
        method.forecast(series, 2, 1, {**params, "min_primary_paths": 2})


@pytest.mark.parametrize("weights", [
    {"H1": True}, {"H1": -1}, {"H1": 0}, {"H1": np.inf}, {"H4": 1}, "H1:1,h1=2", "H1=1,H4", [1],
])
def test_analog_weights_cannot_silently_revert_to_equal_weights(monkeypatch, weights):
    method = AnalogMethod()
    monkeypatch.setattr(method, "_run_single_timeframe", lambda *a, **kw: pytest.fail("searched"))
    with pytest.raises(ValueError, match="component_weights"):
        method.forecast(pd.Series([100.0] * 100), 2, 1, {
            "symbol": "TEST", "timeframe": "H1", "component_weights": weights,
        })


def test_analog_weights_are_normalized_over_distinct_timeframes_before_summing(monkeypatch):
    method = AnalogMethod()
    calls = []

    def search(symbol, timeframe, horizon, params, **kwargs):
        calls.append(timeframe)
        return [np.full(horizon, 1e300 if timeframe == "H1" else 2e300)], [{"score": 0.1}]

    monkeypatch.setattr(method, "_run_single_timeframe", search)
    result = method.forecast(pd.Series([1e300] * 100), 4, 1, {
        "symbol": "TEST", "timeframe": "H1", "secondary_timeframes": "H4,h4,H4",
        "component_weights": "H1=1.5e308,H4=3e307",
    })
    assert calls == ["H1", "H4"]
    assert result.metadata["component_weights"] == pytest.approx({"H1": 5 / 6, "H4": 1 / 6})
    assert result.metadata["ensemble_metrics"]["n_paths"] == 2
    assert result.metadata["ensemble_metrics"]["spread"] == pytest.approx(np.sqrt(5) * 1e300 / 24)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan"), float("inf")])
def test_empirical_interval_support_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        empirical_interval_support(n_paths=100, effective_paths=100.0, alpha=alpha)


def test_empirical_support_tracks_requested_tail_and_sample_floor():
    assert empirical_interval_support(n_paths=20, effective_paths=20.0, alpha=0.1)["status"] == "available"
    assert empirical_interval_support(n_paths=4, effective_paths=4.0, alpha=0.9)["status"] == "unavailable"
