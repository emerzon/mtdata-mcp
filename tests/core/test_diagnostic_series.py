from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics


def _run(tool, close, **kwargs):
    frame = pd.DataFrame({"time": 1704067200 + np.arange(len(close)) * 3600, "close": close})
    with patch.object(diagnostics, "create_mt5_gateway"), patch.object(
        diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None),
    ):
        return tool.__wrapped__("TEST", **kwargs)


@pytest.mark.parametrize("tool,kwargs", [
    (diagnostics.stationarity_test, {"lookback": 30.1}),
    (diagnostics.stationarity_test, {"significance": np.array(0.05)}),
    (diagnostics.seasonality_detect, {"min_period": 3.1}),
    (diagnostics.seasonality_detect, {"min_period": 5, "max_period": 4}),
    (diagnostics.seasonality_detect, {"min_cycles": 2.5}),
    (diagnostics.seasonality_detect, {"top_n": True}),
    (diagnostics.outliers_detect, {"limit": "1.0000000000000001"}),
    (diagnostics.outliers_detect, {"threshold": True}),
    (diagnostics.volatility_term_structure, {"lookback": 120.1}),
])
def test_invalid_diagnostic_controls_fail_before_connection(tool, kwargs):
    with patch.object(diagnostics, "create_mt5_gateway") as gateway:
        result = tool.__wrapped__("TEST", **kwargs)
    assert result["error_code"] == "invalid_parameter"
    gateway.assert_not_called()


@pytest.mark.parametrize("tool", [diagnostics.stationarity_test, diagnostics.seasonality_detect])
@pytest.mark.parametrize("target, value", [
    ("close", np.nan), ("diff", np.inf), ("log_price", 0), ("log_return", -1), ("return", 0),
])
def test_lag_tests_do_not_stitch_together_disjoint_observations(tool, target, value):
    close = 100 + np.sin(np.arange(240) * np.pi / 6)
    close[100] = value
    result = _run(tool, close, target=target)
    assert result["error_code"] == "invalid_series"
    assert "bar spacing" in result["error"]


@pytest.mark.parametrize("bad", [True, np.bool_(False), 100+3j, np.array(100.0)])
def test_invalid_prices_never_become_numeric_evidence(bad):
    close = pd.Series(100 + np.sin(np.arange(121)), dtype=object)
    close.iloc[-1] = bad
    for tool in (diagnostics.stationarity_test, diagnostics.seasonality_detect):
        assert _run(tool, close)["error_code"] == "invalid_series"
    assert _run(diagnostics.volatility_term_structure, close)["error_code"] == "insufficient_data"


@pytest.mark.parametrize("exponent", [-900, 900])
def test_statistical_inference_is_independent_of_price_units(exponent):
    rng = np.random.default_rng(154)
    close = 100 + np.sin(np.arange(241) * np.pi / 6) + rng.normal(0, 0.02, 241)
    scaled = np.ldexp(close, exponent)
    args = dict(target="close", tests="adf,kpss")
    reference = _run(diagnostics.stationarity_test, close, **args)
    result = _run(diagnostics.stationarity_test, scaled, **args)
    assert result["items"] == reference["items"]
    assert all(item["status"] == "ok" for item in result["items"])


