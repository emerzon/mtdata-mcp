from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast.exceptions import ForecastResultError
from mtdata.forecast.forecast_engine import _prepare_target_series_context
from mtdata.forecast.requests import (
    ForecastConformalIntervalsRequest,
    ForecastGenerateRequest,
)
from mtdata.forecast.target_builder import build_target_series
from mtdata.forecast.use_cases.generate import run_forecast_conformal_intervals


@pytest.mark.parametrize("spec", [
    {"colum": "volume"}, {"tranform": "diff"}, {"transform": "bogus"},
    {"column": "volume", "base": "close"}, {"column": ""},
    *({"k": k} for k in (0, -2, True, 1.9, None, "1.5", float("inf"))),
])
def test_target_validation_matches_execution(spec):
    with pytest.raises(ValueError, match="target"):
        ForecastGenerateRequest(symbol="EURUSD", target_spec=spec)
    with pytest.raises(ValueError, match="target"):
        build_target_series(pd.DataFrame({"close": [1, 2, 3]}), "close", spec)


@pytest.mark.parametrize("k, expected", [(None, 0.5), (2, 2.0), ("2", 2.0)])
def test_valid_target_lag_and_volume_selector(k, expected):
    frame = pd.DataFrame({"close": [1, 1, 1], "volume": [10, 20, 30]})
    spec = {"column": "volume", "transform": "return"}
    if k is not None:
        spec["k"] = k
    values, info = build_target_series(frame, "close", spec)
    assert info["base"] == "volume"
    assert values[-1] == pytest.approx(expected)


@pytest.mark.parametrize("values, gap", [
    ([1, 2, 3, 4, 5], None), ([-1, 0, 3, 4, 5], None),
    ([1, 2, 0, 4, 5], "after warmup"), ([1, 2, 3, 0, 0], "latest completed bar"),
])
def test_custom_targets_keep_the_bar_clock(values, gap):
    def prepare():
        return _prepare_target_series_context(
            df=pd.DataFrame({"time": np.arange(5), "close": np.ones(5), "osc": values}),
            quantity_l="price", base_col="close",
            target_spec={"base": "osc", "transform": "log"},
        )[0]

    if gap:
        with pytest.raises(ValueError, match=gap):
            prepare()
    else:
        target = prepare()
        assert target.index[-1] == 4
        assert target.iloc[-1] == pytest.approx(np.log(5))


@pytest.mark.parametrize("method, lookback, expected", [
    ("fourier_ols", None, 1_000), ("analog", None, 5_128), ("naive", 118, 118),
])
def test_conformal_fits_share_the_same_training_length(method, lookback, expected):
    req = ForecastConformalIntervalsRequest(
        symbol="EURUSD", method=method, horizon=1, steps=2, lookback=lookback,
    )
    fit = Mock(return_value={"forecast_price": [12]})
    calibration = Mock(return_value={
        "results": {method: {"details": [{"actual": [10], "forecast": [11]}] * 2}},
    })
    result = run_forecast_conformal_intervals(req, backtest_impl=calibration, forecast_impl=fit)
    # Without a lookback, both use the default of the method, or the shorter history that there is.
    assert calibration.call_args.kwargs.get("lookback") == fit.call_args.kwargs.get("lookback") == lookback
    assert result["conformal"]["training_lookback_bars"] == expected
    with pytest.raises(ForecastResultError, match="insufficient history"):
        run_forecast_conformal_intervals(
            req, backtest_impl=lambda **kw: {"error": "insufficient history"}, forecast_impl=fit,
        )
    fit.assert_called_once()
