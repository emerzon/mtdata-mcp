import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine as engine
from mtdata.forecast.common import interval_from_paths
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
        AnalogMethod().forecast(pd.Series([100.0, 101.0] * 40), 2, 1, {}, ci_alpha=alpha)


def test_conflicting_interval_requests_cannot_mislabel_native_bounds(monkeypatch):
    monkeypatch.setattr(engine, "_fetch_history", lambda *a, **kw: pytest.fail("fetched history"))
    result = engine.forecast_engine("TEST", method="analog", ci_alpha=0.05, params={"ci_alpha": 0.5})
    assert result["error_code"] == "invalid_ci_alpha"


@pytest.mark.parametrize("alpha, fewest", [(0.05, 40), (0.1, 20), (0.8, 5)])
def test_a_range_from_paths_needs_paths_in_both_tails(alpha, fewest):
    paths = np.arange(3.0 * fewest).reshape(fewest, 3)
    bounds, metadata = interval_from_paths(paths, alpha)
    np.testing.assert_allclose(bounds, np.quantile(paths, [alpha / 2, 1 - alpha / 2], axis=0))
    assert metadata == {}
    bounds, metadata = interval_from_paths(paths[1:], alpha)
    assert bounds is None
    assert metadata["ci_unavailable_reason"].endswith(f"needs at least {fewest} paths; there are {fewest - 1}.")
    assert interval_from_paths(paths, None) == (None, {})


def test_a_missing_range_is_explained_in_the_answer():
    _, metadata = interval_from_paths(np.ones((10, 3)), 0.05)
    payload = _format_forecast_output(
        forecast_values=np.array([100.0, 101.0, 102.0]), last_epoch=1788523200.0, tf_secs=3600,
        horizon=3, base_col="close",
        df=pd.DataFrame({"time": [1788523200.0], "close": [100.0]}),
        ci_alpha=0.05, ci_values=None, method="analog", quantity="price",
        denoise_used=False, metadata=metadata, symbol="EURUSD", timeframe="H1",
    )
    assert "lower_price" not in payload
    uncertainty = _forecast_compact_ci(payload)
    assert uncertainty["status"] == "unavailable"
    assert uncertainty["reason"] == metadata["ci_unavailable_reason"]
    assert metadata["ci_unavailable_reason"] in payload["warnings"]
    payload["forecast_reliability"] = "adequate"
    quality = _annotate_forecast_generate_quality(payload)
    assert quality["trust_level"] == "degraded"
    assert "forecast_uncertainty_not_available" in quality["trust_blockers"]
