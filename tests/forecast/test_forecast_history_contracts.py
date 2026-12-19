from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mtdata.core import forecast as forecast_api
from mtdata.forecast import backtest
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
            quantity_l="price", base_col="close", features=None,
            target_spec={"base": "osc", "transform": "log"},
        )[0]

    if gap:
        with pytest.raises(ValueError, match=gap):
            prepare()
    else:
        target = prepare()
        assert target.index[-1] == 4
        assert target.iloc[-1] == pytest.approx(np.log(5))


def _history(n):
    close = np.linspace(10, 11, n)
    start = pd.Timestamp("2024-01-01", tz="UTC").timestamp()
    return pd.DataFrame({"time": start + np.arange(n) * 3600, "open": close, "close": close})


@pytest.mark.parametrize("steps, spacing, lookback, need", [(4, 200, 100, 702), (2, 79, 118, 199)])
@pytest.mark.parametrize("run", [backtest.execute_forecast_backtest, forecast_api._forecast_backtest_impl])
def test_rolling_backtest_rejects_incomplete_plan_before_any_fit(
    monkeypatch, steps, spacing, lookback, need, run,
):
    fit = Mock(return_value={"forecast_price": [10, 10]})
    monkeypatch.setattr(backtest, "forecast", fit)
    monkeypatch.setattr(backtest, "_fetch_history", lambda *a, **kw: _history(185))
    kwargs = dict(symbol="EURUSD", steps=steps, spacing=spacing, horizon=2, lookback=lookback, methods=["drift"])
    failed = run(**kwargs)
    assert failed["complete_success"] is False
    assert failed["required_history_bars"] == need
    assert failed["history_shortfall_bars"] == need - 185
    fit.assert_not_called()
    monkeypatch.setattr(backtest, "_fetch_history", lambda *a, **kw: _history(need))
    result = run(detail="full", **kwargs)
    assert result["complete_success"] is True
    assert [d["training_bars_used"] for d in result["results"]["drift"]["details"]] == [lookback] * steps


def test_fixed_explicit_anchors_survive_later_evaluation_end(monkeypatch):
    frame = _history(1100)

    def fetch(symbol, timeframe, need, **kwargs):
        end = pd.Timestamp(kwargs["end"]).timestamp()
        return frame[frame.time < end].tail(need).reset_index(drop=True)

    monkeypatch.setattr(backtest, "_fetch_history", fetch)
    monkeypatch.setattr(backtest, "forecast", Mock(return_value={"forecast_price": [10, 10]}))
    details = []
    for end in ("2024-01-04T14:00Z", "2024-02-10T14:00Z"):
        result = backtest.forecast_backtest(
            "EURUSD", timeframe="H1", horizon=2, end=end, lookback=60,
            anchors=["2024-01-03T12:00Z", "2024-01-04T07:00Z"], methods=["naive"], detail="full",
        )
        assert result["complete_success"] is True
        details.append([
            (row["anchor"], row["training_bars_used"], row["actual"], row["forecast"])
            for row in result["results"]["naive"]["details"]
        ])
    assert details[0] == details[1]


def test_explicit_anchor_after_distant_start_is_inside_first_page(monkeypatch):
    frame = _history(1100)
    monkeypatch.setattr(backtest, "_fetch_history", lambda s, tf, need, **kw: frame.head(need))
    monkeypatch.setattr(backtest, "forecast", Mock(return_value={"forecast_price": [10, 10]}))
    result = backtest.forecast_backtest(
        "EURUSD", timeframe="H1", horizon=2, start="2024-01-01", lookback=60,
        anchors=["2024-02-01T12:00Z"], methods=["naive"], detail="full",
    )
    assert result["complete_success"] is True
    assert result["results"]["naive"]["details"][0]["training_bars_used"] == 60


@pytest.mark.parametrize("method, lookback, expected", [
    ("fourier_ols", None, 300), ("naive", None, 100), ("naive", 118, 118),
])
def test_conformal_fits_share_the_same_training_length(method, lookback, expected):
    req = ForecastConformalIntervalsRequest(
        symbol="EURUSD", method=method, horizon=1, steps=2, lookback=lookback,
    )
    fit = Mock(return_value={"forecast_price": [12]})
    calibration = Mock(return_value={
        "results": {method: {"details": [{"actual": [10], "forecast": [11]}] * 2}},
    })
    run_forecast_conformal_intervals(req, backtest_impl=calibration, forecast_impl=fit)
    assert calibration.call_args.kwargs["lookback"] == fit.call_args.kwargs["lookback"] == expected
    with pytest.raises(ForecastResultError, match="insufficient history"):
        run_forecast_conformal_intervals(
            req, backtest_impl=lambda **kw: {"error": "insufficient history"}, forecast_impl=fit,
        )
    fit.assert_called_once()
