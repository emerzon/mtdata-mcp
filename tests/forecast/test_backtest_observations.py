from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.trade_performance import performance_metrics
from mtdata.forecast.backtest import forecast_backtest
from mtdata.utils.time import format_epoch_utc


def _replay(forecast, *, actual=109.0, metadata=None, **costs):
    times = 1699999980 + np.arange(80) * 3600
    close = np.linspace(100, 110, 80)
    close[-1] = actual
    frame = pd.DataFrame({"time": times, "close": close})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast", return_value={"forecast_price": forecast, **(metadata or {})},
    ):
        return forecast_backtest(
            symbol="EURUSD", timeframe="H1", horizon=2, methods=["naive"],
            steps=1, **costs,
        )


@pytest.mark.parametrize("forecast,actual", [
    ([[108], [109]], 109), ([108, "bad"], 109), ([108, 109], np.nan),
    ([True, 109], 109), ([108, 109, 110], 109), ([108, 109, np.inf], 109), ([[108], 109], 109),
])
def test_invalid_paths_cannot_enter_the_method_comparison(forecast, actual):
    result = _replay(forecast, actual=actual)
    assert result["success"] is False
    assert result.get("error_code") == "forecast_backtest_no_successful_methods", result
    assert result["results"]["naive"]["failed_tests"] == 1


@pytest.mark.parametrize("metadata", [{"horizon": 3}, {"truncated": True}, {"success": False}])
def test_two_prices_do_not_override_a_failed_or_mismatched_forecast(metadata):
    result = _replay([108, 109], metadata=metadata)
    assert result["success"] is False
    assert result["results"]["naive"]["failed_tests"] == 1


@pytest.mark.parametrize("bad", [
    {"volatility_horizon": value} for value in (None, -0.1, float("inf"), True)
] + [{"horizon": 2}, {"horizon": True}, {"success": False}, {"volatility_unit": "percent"}])
def test_bad_sigma_only_invalidates_its_own_anchor(bad):
    frame = pd.DataFrame({"time": 1699999980 + np.arange(80) * 3600, "close": 100.0})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast_volatility",
        side_effect=[{"volatility_horizon": 0.2, **bad}, {"volatility_horizon": 0.01}],
    ):
        result = forecast_backtest(
            symbol="EURUSD", timeframe="H1", horizon=1, methods=["ewma"],
            steps=2, spacing=1, quantity="volatility",
        )
    aggregate = result["results"]["ewma"]
    assert aggregate["status"] == "partial"
    assert aggregate["failed_tests"] == 1
    assert aggregate["avg_rmse"] == 0.01


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e308])
def test_extreme_sigma_errors_pool_without_overflow_or_underflow(scale):
    frame = pd.DataFrame({"time": 1699999980 + np.arange(80) * 3600, "close": 100.0})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast_volatility",
        side_effect=[{"volatility_horizon": scale}, {"volatility_horizon": scale / 2}],
    ):
        result = forecast_backtest(
            symbol="EURUSD", timeframe="H1", horizon=1, methods=["ewma"],
            steps=2, spacing=1, quantity="volatility",
        )
    aggregate = result["results"]["ewma"]
    assert aggregate["avg_mae"] / scale == pytest.approx(.75)
    assert aggregate["avg_rmse"] / scale == pytest.approx(np.sqrt(.625))


def test_large_price_error_is_not_squared_before_scaling():
    aggregate = _replay([1e200, 109])["results"]["naive"]
    assert aggregate["avg_rmse"] == pytest.approx(1e200 / np.sqrt(2))
    assert aggregate["details"][0]["rmse"] == aggregate["avg_rmse"]


def test_shuffled_explicit_anchors_preserve_equity_path_and_window():
    times = 1704067200 + np.arange(80) * 3600
    close = np.full(80, 100.0)
    close[[61, 64, 67]] = [90, 120, 90]
    frame = pd.DataFrame({"time": times, "open": 100.0, "close": close})
    anchors = [format_epoch_utc(times[i], timespec="seconds") for i in (60, 63, 66)]
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast", return_value={"forecast_price": [125.0]},
    ):
        result = forecast_backtest(
            symbol="BTCUSD", horizon=1, timeframe="H1", methods=["naive"],
            anchors=[anchors[2], anchors[0], anchors[1]], detail="full",
        )
    assert result["analysis_time_window"]["first_anchor"] == anchors[0]
    assert result["analysis_time_window"]["last_anchor"] == anchors[2]
    assert result["results"]["naive"]["metrics"]["max_drawdown"] == pytest.approx(0.1)


def test_breakeven_trades_reduce_win_rate_without_becoming_kelly_losses():
    metrics = performance_metrics([0.02, 0, -0.01, 0], "H1", 1, 0.0)
    assert metrics["breakeven_trades"] == 2
    assert metrics["win_rate"] == 0.25
    assert metrics["kelly_fraction"] == pytest.approx(0.25)
    assert metrics["half_kelly_fraction"] == pytest.approx(0.125)


def test_fixed_lookback_does_not_shrink_on_early_rolling_anchors():
    frame = pd.DataFrame({"time": 1699999980 + np.arange(55) * 3600, "close": 100.0})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast", return_value={"forecast_price": [102.0]},
    ) as fit:
        result = forecast_backtest(
            symbol="EURUSD", horizon=1, methods=["naive"], steps=2, spacing=5, lookback=50,
        )
    assert fit.call_count == 1
    assert len(fit.call_args.kwargs["prefetched_df"]) == 50
    method = result["results"]["naive"]
    assert method["status"] == "partial"
    assert method["details"][0]["error_code"] == "insufficient_lookback"


def test_short_path_is_diagnostic_only_and_cannot_rank_or_trade():
    result = _replay([120.0])
    method = result["results"]["naive"]
    assert result["partial_methods"] == ["naive"]
    assert not result["complete_success"]
    assert method["avg_rmse"] > 0
    assert not method["metrics_available"]
    assert method["metrics_reason"] == "incomplete_forecast_path"
    assert method["directional_opportunities"] == 0


@pytest.mark.parametrize("costs", [{"spread_bps": 2}, {"commission_bps_per_side": 1}])
def test_partial_cost_metadata_matches_charged_round_trip(costs):
    result = _replay([110, 111], **costs)
    trade = result["results"]["naive"]["details"][0]
    assert trade["trade_return_gross"] - trade["trade_return"] == pytest.approx(0.0002)
    assumptions = result["cost_assumptions"]
    assert assumptions["complete"] is False
    assert assumptions["spread_and_commission"] == "partially_modeled"
    assert assumptions["score_basis"] == "net_of_partial_costs"


def test_close_only_proxy_is_timestamped_before_a_session_gap():
    times = 1704067200 + np.arange(80) * 3600
    times[-2:] += 48 * 3600
    frame = pd.DataFrame({"time": times, "close": [100.0] * 78 + [105.0, 110.0]})
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast", return_value={"forecast_price": [104, 110]},
    ):
        result = forecast_backtest(
            symbol="EURUSD", timeframe="H1", horizon=2, methods=["naive"],
            steps=1, detail="full",
        )
    trade = result["results"]["naive"]["details"][0]
    assert trade["entry_price"] == 100
    assert trade["entry_time"] == format_epoch_utc(times[-3] + 3600, timespec="minutes")
    assert trade["entry_price_source"] == "anchor_close_proxy_missing_open"
    assert result["execution_timing"] == result["execution_policy"]["entry"] == trade["entry_price_source"]


@pytest.mark.parametrize("bad_open", [0, -1, np.nan, np.inf, "invalid"])
@pytest.mark.parametrize("quantity, path", [("price", [110]), ("return", [0.01])])
def test_missing_entry_does_not_silently_drop_a_trade_from_performance(bad_open, quantity, path):
    frame = pd.DataFrame({
        "time": 1704067200 + np.arange(80) * 3600,
        "open": [100.0] * 79 + [bad_open], "close": 100.0,
    })
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest.forecast", return_value={f"forecast_{quantity}": path},
    ):
        result = forecast_backtest(
            symbol="EURUSD", timeframe="H1", methods=["naive"], quantity=quantity,
            horizon=1, steps=2, spacing=1, detail="full",
        )
    method = result["results"]["naive"]
    assert method["status"] == "partial"
    assert method["avg_mae"] > 0
    assert method["directional_calls_made"] == 2
    assert "trade_return" in method["details"][0]
    assert "trade_return" not in method["details"][1]
    assert method["metrics_available"] is False
    assert method["metrics_reason"] == "missing_fill_price"
    assert method["metrics"]["trades_observed"] == 1
