from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.services.data_service import candles


def _history(n=400):
    close = 100 + np.random.default_rng(21).normal(size=n).cumsum()
    return pd.DataFrame({
        "time": 1704067200 + np.arange(n) * 3600, "open": close - 0.1,
        "close": close, "high": close + 0.5, "low": close - 0.5, "tick_volume": 100,
    }).to_records(index=False)


def _fetch(*snapshots, cutoff=1800000000, **kwargs):
    with (
        patch.object(candles, "resolve_broker_symbol_name", return_value="TEST"),
        patch.object(candles, "get_symbol_info_cached", return_value=None),
        patch.object(candles, "_symbol_ready_guard", return_value=nullcontext((None, None))),
        patch.object(candles, "_fetch_rates_with_warmup", side_effect=[(rates, None) for rates in snapshots]) as read,
        patch.object(candles, "_resolve_live_bar_reference_epoch", return_value=cutoff),
    ):
        result = candles.fetch_candles("TEST", time_as_epoch=True, **kwargs)
    return result, read


def test_incomplete_stl_preset_is_rejected_before_history_access():
    from mtdata.core.data.requests import DataFetchCandlesRequest

    spec = {"method": "stl", "causality": "zero_phase"}
    with pytest.raises(ValueError, match="period"):
        DataFetchCandlesRequest(symbol="TEST", denoise=spec)
    result, read = _fetch(denoise=spec)
    assert result["error_code"] == "invalid_denoise_parameter"
    assert result["details"]["parameter"] == "period"
    read.assert_not_called()


@pytest.mark.parametrize("method,params,mode,needed", [
    ("lms", {"order": 10}, "causal", 11),
    ("rls", {"order": 10}, "causal", 11),
    ("whittaker", {"order": 3}, "zero_phase", 4),
    ("stl", {"period": 12}, "zero_phase", 24),
    ("ssa", {"window": 12}, "zero_phase", 24),
    ("savgol", {"window": 10}, "zero_phase", 11),
])
def test_short_candle_displays_request_filter_specific_context(method, params, mode, needed):
    spec = {"method": method, "params": params, "causality": mode}
    result, read = _fetch(_history(needed), limit=1, denoise=spec)
    assert result["success"], result
    assert read.call_args.args[4] >= needed - 1
    assert len(result["data"]) == 1
    assert np.isfinite(result["data"][0]["close_dn"])
    short, _ = _fetch(_history(3), limit=1, denoise=spec)
    assert short["error_code"] == "denoise_insufficient_history"
    assert short["details"]["fetched_bars"] == 3


@pytest.mark.parametrize("spec", ["psar", "hilo", "td_seq", "qqe(14)", "supertrend(7,3)"])
def test_inactive_indicator_legs_do_not_discard_candles_or_trigger_refetch(spec):
    rates = _history()
    result, read = _fetch(rates, indicators=spec, limit=50)
    assert result["success"], result
    assert [row["time"] for row in result["data"]] == list(rates["time"][-50:])
    read.assert_called_once()


def test_psar_missing_both_legs_is_still_incomplete_per_parameter_set():
    frame = pd.DataFrame({
        "psarl_a_dn": [1., np.nan, np.nan], "psars_a_dn": [np.nan, 2., np.nan],
        "psarl_b_dn": [np.nan, np.nan, 1.], "psars_b_dn": [1., 2., np.nan],
    })
    columns = list(frame.columns)
    assert candles._latest_indicator_values_missing(frame, columns)
    complete, dropped, missing = candles._drop_incomplete_indicator_rows(frame, columns)
    assert dropped == 1 and missing == ["psarl_a_dn", "psars_a_dn"]
    pd.testing.assert_frame_equal(complete, frame.iloc[:2])


def test_retry_uses_only_completed_final_revisions_before_filtering():
    rates = _history(40)
    retry = np.insert(rates, 36, rates[36])
    retry["close"][36] = retry["high"][36] = 1e5  # superseded revision
    retry["close"][34] = 1e6  # invalid OHLC
    retry["close"][-1] = retry["high"][-1] = 1e7  # forming candle
    observed = []

    def indicator(frame, spec):
        observed.append(frame["close"].to_numpy(copy=True))
        frame["signal"] = np.nan if len(observed) == 1 else frame["close"]
        return ["signal"]

    with patch.object(candles, "_apply_ta_indicators", side_effect=indicator):
        result, read = _fetch(
            rates[-10:], retry, cutoff=rates["time"][-1] + 20, limit=5, indicators="sma(3)",
            denoise={"method": "sma", "window": 3, "causality": "zero_phase"},
        )
    assert result["success"], result
    assert read.call_count == 2
    expected = pd.Series(np.delete(rates["close"][:-1], 34)).rolling(3, min_periods=1, center=True).mean()
    np.testing.assert_allclose(observed[1], expected)
    assert [row["time"] for row in result["data"]] == list(rates["time"][[33, 35, 36, 37, 38]])
    query = result["meta"]["diagnostics"]["query"]
    assert query["quality_rows_removed"] == 2
    assert query["raw_bars_fetched"] == len(retry)


def test_post_filter_retry_failure_keeps_original_target_and_its_metadata():
    rates = _history(40)

    def indicator(frame, spec):
        frame["signal"] = frame["close"]
        frame.loc[frame.index[-3], "signal"] = np.nan
        return ["signal"]

    original = candles.apply_denoise_util

    def post_filter(frame, spec):
        if len(frame) > 10:
            raise ValueError("retry post-filter failed")
        return original(frame, spec)

    with (
        patch.object(candles, "_apply_ta_indicators", side_effect=indicator),
        patch.object(candles, "apply_denoise_util", side_effect=post_filter),
    ):
        result, _ = _fetch(
            rates[-10:], rates, limit=5, indicators="sma(3)",
            denoise={"method": "ema", "when": "post_ti", "alpha": 0.5},
        )
    assert result["success"], result
    assert [row["time"] for row in result["data"]] == list(rates["time"][[-5, -4, -2, -1]])
    assert all("close_dn" in row for row in result["data"])
    assert result["denoise"]["history_context"]["history_bars_fetched"] == 10
    assert result["meta"]["diagnostics"]["query"]["warmup_retry"]["window_used"] is False
    assert any("retry post-filter failed" in warning for warning in result["warnings"])


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_retry_pagination_and_freshness_describe_the_published_snapshot(retry_succeeds):
    rates = _history(40)
    snapshots = iter((rates[-11:-1], rates))

    def read(*args, diagnostics, **kwargs):
        batch = next(snapshots)
        diagnostics.update({
            "range_fetch": {"provider_bounded": len(batch) == 40},
            "freshness": {"last_bar_open_epoch": batch["time"][-1]},
        })
        return batch, None

    def indicator(frame, spec):
        if len(frame) > 10 and not retry_succeeds:
            raise ValueError("retry transform failed")
        frame["signal"] = frame["close"]
        if len(frame) == 10:
            frame.loc[frame.index[-1], "signal"] = np.nan
        return ["signal"]

    with (
        patch.object(candles, "resolve_broker_symbol_name", return_value="TEST"),
        patch.object(candles, "get_symbol_info_cached", return_value=None),
        patch.object(candles, "_symbol_ready_guard", return_value=nullcontext((None, None))),
        patch.object(candles, "_fetch_rates_with_warmup", side_effect=read),
        patch.object(candles, "_apply_ta_indicators", side_effect=indicator),
    ):
        result = candles.fetch_candles("TEST", limit=5, end="2024-01-03", indicators="sma(3)")
    diagnostics = result["meta"]["diagnostics"]
    assert diagnostics["query"]["provider_bounded"] is retry_succeeds
    assert diagnostics["query"]["warmup_retry"]["window_used"] is retry_succeeds
    assert diagnostics["freshness"]["last_bar_open_epoch"] == rates["time"][-1 if retry_succeeds else -2]


@pytest.mark.parametrize("stage", ["pre_ti", "post_ti"])
@pytest.mark.parametrize("bounds", [
    {"start": "2024-01-01T06:00:00Z"},
    {"end": "2024-01-01T11:30:00Z"},
    {"start": "2024-01-01T06:00:00Z", "end": "2024-01-01T11:00:00Z"},
])
def test_historical_filter_keeps_warmup_but_cannot_read_past_the_last_requested_bar(stage, bounds):
    rates = _history(20)
    rates["close"][11:] = rates["high"][11:] = 1e7
    result, _ = _fetch(
        rates, limit=5, **bounds,
        denoise={"method": "sma", "when": stage, "window": 3, "causality": "zero_phase"},
    )
    assert result["success"], result
    assert [row["time"] for row in result["data"]] == list(rates["time"][6:11])
    assert result["data"][0]["close_dn"] == pytest.approx(rates["close"][5:8].mean())
    assert result["data"][-1]["close_dn"] == pytest.approx(rates["close"][9:11].mean())


@pytest.mark.parametrize("spec", [
    "vfi", "vfi(130)", "hma(250)", "donchian(lower_length=20,upper_length=240)",
    "stoch(k=14,smooth_k=250)", "sma(10,offset=250)", "macd(fast=12,220,9)",
])
def test_short_output_has_enough_history_for_bound_indicator_periods(spec):
    needed = candles._estimate_warmup_bars(spec)
    rates = _history(needed + 2)
    rates["tick_volume"] = np.random.default_rng(2).integers(10, 500, len(rates))
    result, read = _fetch(rates, limit=2, indicators=spec)
    assert result.get("success"), result
    assert [row["time"] for row in result["data"]] == list(rates["time"][-2:])
    read.assert_called_once()


@pytest.mark.parametrize("spec", ["donchian(upper_length=2.5)", "stoch(smooth_k=0)", "ichimoku(kijun=-1)"])
def test_invalid_named_lookback_fails_before_candle_fetch(spec):
    result, read = _fetch(_history(), indicators=spec)
    assert result["error_code"] == "invalid_indicator_parameter"
    read.assert_not_called()


def test_single_minute_vwap_includes_the_start_of_a_long_broker_day(monkeypatch):
    from zoneinfo import ZoneInfo

    from mtdata.utils import time as time_utils

    zone = ZoneInfo("Europe/London")
    monkeypatch.setattr(time_utils, "_broker_calendar_timezone", lambda at: zone)
    rates = _history(1500)
    rates["time"] = int(pd.Timestamp("2024-10-27", tz=zone).timestamp()) + np.arange(1500) * 60
    rates["tick_volume"][0] = 10**6
    result, read = _fetch(rates, timeframe="M1", limit=1, indicators="vwap")
    assert result.get("success"), result
    assert read.call_args.args[4] >= 1499
    assert result["data"][0]["vwap_d"] == pytest.approx(np.average(rates["close"], weights=rates["tick_volume"]))


@pytest.mark.parametrize("method", ["sma", "median"])
def test_one_candle_request_still_smooths_a_full_rolling_window(method):
    rates = _history(40)
    result, read = _fetch(rates, limit=1, denoise={"method": method, "params": {"window": 40}})
    assert result["success"], result
    assert read.call_args.args[4] >= 39
    expected = np.mean if method == "sma" else np.median
    assert result["data"][0]["close_dn"] == pytest.approx(expected(rates["close"]))


@pytest.mark.parametrize("stage", ["pre_ti", "post_ti"])
def test_stacked_windows_include_history_for_both_rolling_operations(stage):
    rates = _history(150)
    spec = {"method": "sma", "params": {"window": 100}, "when": stage}
    if stage == "post_ti":
        spec["columns"] = ["sma_30"]
    result, read = _fetch(rates, limit=1, indicators="sma(30)", denoise=spec)
    assert result["success"], result
    assert read.call_args.args[4] >= 99 + 29
    expected = pd.Series(rates["close"]).rolling(30).mean().rolling(100).mean().iloc[-1]
    assert result["data"][0]["sma_30_dn"] == pytest.approx(expected)


@pytest.mark.parametrize("spec", ["rsi(14)", "rsi(talib=false)", "sma(20,false)", "vwap"])
def test_native_candle_backend_is_independent_of_installed_optional_packages(spec):
    result, _ = _fetch(_history(), indicators=spec, limit=5)
    assert result["indicator_engine"]["effective_backend"] == "pandas-ta-classic"


def test_requested_talib_backend_is_required_and_reported(monkeypatch):
    from mtdata.utils.indicators import pta

    if candles.indicator_engine_provenance()["talib"]["available"]:
        result, _ = _fetch(_history(), indicators="rsi(14),sma(10,true)", limit=5)
        assert result.get("success"), result
        assert result["indicator_engine"]["effective_backend"] == "pandas-ta-classic+talib"
    monkeypatch.setitem(pta.Imports, "talib", False)
    result, read = _fetch(_history(), indicators="rsi(talib=true)", limit=5)
    assert result["error_code"] == "invalid_indicator_parameter"
    assert "TA-Lib is unavailable" in result["error"]
    read.assert_not_called()


@pytest.mark.parametrize("denoise", [
    None, {"method": "none"}, {"method": "ema", "when": "post_ti"},
    {"method": "sma", "columns": "open"}, {"method": "sma", "keep_original": False},
])
def test_preexisting_suffixed_close_cannot_supply_an_indicator(denoise):
    frame = pd.DataFrame.from_records(_history(12))
    frame["close_dn"] = 5000.
    applications = []
    candles._apply_stage_denoise(frame, [], denoise, applications, when="pre_ti")
    expected = frame.close.rolling(3).mean()
    columns = candles._apply_indicator_stage(frame, [], "sma(3)", denoise)
    np.testing.assert_allclose(frame[columns[0]], expected, equal_nan=True)
    assert frame.close_dn.eq(5000).all()


def test_only_indicators_consuming_a_filtered_price_receive_its_suffix():
    rates = _history(100)
    result, _ = _fetch(
        rates, indicators="sma(5),hl2", limit=3,
        denoise={"method": "sma", "window": 3, "columns": "high", "suffix": "_smooth"},
    )
    assert result["indicator_columns"] == ["sma_5", "hl2_smooth"]
    assert result["meta"]["diagnostics"]["indicators"]["volume_source"] is None
    row = result["data"][-1]
    assert row["sma_5"] == pytest.approx(rates["close"][-5:].mean())
    assert row["hl2_smooth"] == pytest.approx((rates["high"][-3:].mean() + rates["low"][-1]) / 2)


def test_filtering_an_unused_column_does_not_relabel_raw_indicators():
    result, _ = _fetch(_history(), indicators="sma(5)", denoise={"method": "ema", "columns": "open"})
    assert result["indicator_input"] == "raw_ohlcv"
    assert result["indicator_columns"] == ["sma_5"]
    assert "indicator_column_suffix" not in result


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("target,has_trades,source", [
    ("real_volume", True, "real_volume"), ("tick_volume", False, "tick_volume"),
    ("volume", False, "volume"), ("ohlcv", True, "real_volume"), ("ohlcv", False, "tick_volume"),
])
def test_vwap_uses_the_filtered_volume_series_even_with_a_synthetic_alias(target, has_trades, source, keep, monkeypatch):
    from datetime import timezone

    from mtdata.utils import time as time_utils

    monkeypatch.setattr(time_utils, "_broker_calendar_timezone", lambda at: timezone.utc)
    bars = pd.DataFrame.from_records(_history(12))
    bars["tick_volume"] = [1] * 11 + [200]
    bars["real_volume"] = [2, 10, 1, 9] * 3 if has_trades else 0
    result, _ = _fetch(
        bars.to_records(index=False), limit=1, indicators="vwap,sma(3)",
        denoise={"method": "sma", "window": 3, "columns": target, "keep_original": keep},
    )
    assert result.get("success"), result
    weights = bars.real_volume if has_trades else bars.tick_volume
    prices = bars.close.rolling(3, min_periods=1).mean() if target == "ohlcv" else bars.close
    expected = np.average(prices, weights=weights.rolling(3, min_periods=1).mean())
    row = result["data"][-1]
    assert row["vwap_d_dn" if keep else "vwap_d"] == pytest.approx(expected)
    assert ("sma_3_dn" in row) == (keep and target == "ohlcv")
    assert result["meta"]["diagnostics"]["indicators"]["volume_source"] == source
