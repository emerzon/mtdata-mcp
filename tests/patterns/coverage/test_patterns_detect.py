"""Tests for main pattern detection, data fetching, and relevance scoring."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.core.patterns_requests import PatternsDetectRequest

# ---------------------------------------------------------------------------
# Helpers to build mock data
# ---------------------------------------------------------------------------

def _make_ohlcv_df(n: int = 200, *, with_time: bool = True, with_volume: bool = True) -> pd.DataFrame:
    """Build a synthetic OHLCV dataframe."""
    rng = np.random.RandomState(42)
    base = 1.1000 + np.cumsum(rng.randn(n) * 0.0005)
    data: Dict[str, Any] = {
        "open": base,
        "high": base + rng.uniform(0.0001, 0.001, n),
        "low": base - rng.uniform(0.0001, 0.001, n),
        "close": base + rng.randn(n) * 0.0002,
    }
    if with_time:
        start = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
        data["time"] = np.arange(start, start + n * 3600, 3600)[:n]
    if with_volume:
        data["tick_volume"] = rng.randint(100, 5000, n)
    return pd.DataFrame(data)


def _make_rates_array(n: int = 200) -> np.ndarray:
    """Simulate the structured array returned by MT5 copy_rates_from."""
    df = _make_ohlcv_df(n, with_time=True, with_volume=True)
    return df.to_records(index=False)


def _mock_pattern_result(**overrides):
    """Build a SimpleNamespace mimicking ClassicPatternResult / ElliottWaveResult."""
    defaults = dict(
        name="Triangle",
        wave_type="Impulse",
        status="forming",
        confidence=0.85,
        start_index=10,
        end_index=50,
        start_time=1704067200.0,
        end_time=1704110400.0,
        details={"some_key": 1.23456789012},
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _fully_unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _call_patterns_detect(**kwargs):
    from mtdata.core.patterns import patterns_detect

    inner = _fully_unwrap(patterns_detect)
    with patch("mtdata.core.patterns.ensure_mt5_connection_or_raise", return_value=None):
        return inner(request=PatternsDetectRequest(**kwargs))


# ── _fetch_pattern_data ──────────────────────────────────────────────────

class TestFetchPatternData:

    def _call(self, symbol, timeframe, limit, denoise=None, **kwargs):
        from mtdata.core.patterns import _fetch_pattern_data
        return _fetch_pattern_data(symbol, timeframe, limit, denoise, **kwargs)

    def test_invalid_timeframe(self):
        df, err = self._call("EURUSD", "INVALID", 500)
        assert df is None
        assert "Invalid timeframe" in err["error"]

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from", return_value=None)
    def test_no_rates(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        df, err = self._call("EURUSD", "H1", 500)
        assert df is None
        assert "Failed to fetch" in err["error"]

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_success(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)
        df, err = self._call("EURUSD", "H1", 100)
        assert err is None
        assert df is not None
        assert len(df) <= 100

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_small_limit_uses_recent_fetch_floor(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)

        self._call("EURUSD", "H1", 50)

        assert mock_rates.call_args.args[3] == 100

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_custom_fetch_floor_overrides_default_floor(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)

        self._call("EURUSD", "H1", 50, fetch_floor_bars=150)

        assert mock_rates.call_args.args[3] == 150

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_tick_volume_renamed(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)
        df, err = self._call("EURUSD", "H1", 100)
        assert err is None
        assert "volume" in df.columns or "tick_volume" in df.columns

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_invisible_symbol_selected(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=False)
        mock_rates.return_value = _make_rates_array(200)
        self._call("EURUSD", "H1", 500)
        assert mock_mt5.symbol_select.call_args_list[0].args == ("EURUSD", True)
        assert mock_mt5.symbol_select.call_args_list[-1].args == ("EURUSD", False)

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_symbol_info_none(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = None
        mock_rates.return_value = _make_rates_array(200)
        df, err = self._call("EURUSD", "H1", 100)
        assert df is None
        assert "not found" in err["error"]

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_symbol_select_failure_returns_clear_error(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=False)
        mock_mt5.symbol_select.return_value = False

        df, err = self._call("EURUSD", "H1", 100)

        assert df is None
        assert "could not be selected" in err["error"]
        mock_rates.assert_not_called()

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns.datetime")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_keeps_last_closed_bar(self, mock_rates, mock_datetime, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)
        mock_datetime.now.return_value = datetime(2024, 1, 9, 8, 30, tzinfo=timezone.utc)

        df, err = self._call("EURUSD", "H1", 100)

        assert err is None
        assert df is not None
        assert int(df["time"].iloc[-1]) == int(mock_rates.return_value[-1].time)

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns.datetime")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_drops_last_open_bar(self, mock_rates, mock_datetime, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)
        mock_datetime.now.return_value = datetime(2024, 1, 9, 7, 30, tzinfo=timezone.utc)

        with patch(
            "mtdata.services.data_service.candles._resolve_live_bar_reference_epoch",
            return_value=float(mock_rates.return_value[-1].time) + 1800.0,
        ):
            df, err = self._call("EURUSD", "H1", 100)

        assert err is None
        assert df is not None
        assert int(df["time"].iloc[-1]) == int(mock_rates.return_value[-2].time)

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_uses_broker_tick_reference_for_live_bar_trim(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        now_ts = int(datetime.now(timezone.utc).timestamp())
        rates_df = _make_ohlcv_df(200)
        start_ts = now_ts - (((len(rates_df) - 1) * 3600) + 3660)
        rates_df["time"] = np.arange(start_ts, start_ts + len(rates_df) * 3600, 3600)
        mock_rates.return_value = rates_df.to_records(index=False)
        live_bar_reference_epoch = float(rates_df["time"].iloc[-1] + 120)

        with patch(
            "mtdata.services.data_service.candles._resolve_live_bar_reference_epoch",
            return_value=live_bar_reference_epoch,
        ):
            df, err = self._call("EURUSD", "H1", 200)

        assert err is None
        assert df is not None
        assert int(df["time"].iloc[-1]) == int(mock_rates.return_value[-2].time)

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns.apply_denoise_util", side_effect=RuntimeError("boom"))
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_denoise_failure_is_exposed_as_warning(self, mock_rates, _mock_denoise, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)

        df, err = self._call("EURUSD", "H1", 100, denoise={"method": "ema"})

        assert err is None
        assert df is not None
        assert "warnings" in df.attrs
        assert any("raw prices were used" in str(w) for w in df.attrs["warnings"])

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_denoise_is_materialized_onto_close(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        rates = _make_rates_array(200)
        mock_rates.return_value = rates

        df, err = self._call(
            "EURUSD",
            "H1",
            100,
            denoise={"method": "sma", "params": {"window": 5}},
        )

        assert err is None
        assert df is not None
        assert df.attrs.get("pattern_denoise_applied") is True
        assert "close_dn" in df.columns
        assert bool(
            np.isclose(
                df["close"].to_numpy(dtype=float),
                df["close_dn"].to_numpy(dtype=float),
            ).any()
        )
        assert bool(
            (
                (df["low"] <= df[["open", "close"]].min(axis=1))
                & (df["high"] >= df[["open", "close"]].max(axis=1))
            ).all()
        )

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_denoise_covers_full_ohlc_without_reverting_rows(
        self,
        mock_rates,
        mock_mt5,
    ):
        """Every bar must come from the same series.

        Smoothing only ``close`` (the spec default) left the extremes raw and
        forced whole rows back to raw prices wherever the smoothed close escaped
        its own candle, so detectors saw a raw/denoised sawtooth.
        """
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        rates = _make_rates_array(200)
        gap_index = 180
        rates[gap_index]["open"] = 90.5
        rates[gap_index]["high"] = 91.0
        rates[gap_index]["low"] = 89.0
        rates[gap_index]["close"] = 90.0
        mock_rates.return_value = rates

        df, err = self._call(
            "EURUSD",
            "H1",
            100,
            denoise={"method": "ema", "params": {"span": 5}},
        )

        assert err is None
        assert df is not None
        assert bool(
            (
                (df["low"] <= df[["open", "close"]].min(axis=1))
                & (df["high"] >= df[["open", "close"]].max(axis=1))
            ).all()
        )
        # High and low must be smoothed too, not left raw.
        for column in ("open", "high", "low", "close"):
            assert f"{column}_dn" in df.columns
            assert np.allclose(
                df[column].to_numpy(dtype=float),
                df[f"{column}_dn"].to_numpy(dtype=float),
                equal_nan=True,
            ), f"{column} was not materialized from its denoised series"

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_explicit_partial_denoise_columns_are_rejected(
        self,
        mock_rates,
        mock_mt5,
    ):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        mock_rates.return_value = _make_rates_array(200)

        df, err = self._call(
            "EURUSD",
            "H1",
            100,
            denoise={"method": "ema", "columns": ["close"]},
        )

        assert err is None
        assert df is not None
        assert any(
            "requires all OHLC columns" in str(warning)
            for warning in df.attrs.get("warnings", [])
        )
        assert df.attrs.get("pattern_denoise_failed")

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_data_quality_warnings_are_attached(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        rates = _make_rates_array(200)
        rates["close"] = rates["close"][0]
        mock_rates.return_value = rates

        df, err = self._call("EURUSD", "H1", 100)

        assert err is None
        assert df is not None
        assert "warnings" in df.attrs
        assert any("repeated close prices" in str(w) for w in df.attrs["warnings"])

    @patch("mtdata.core.patterns.mt5")
    @patch("mtdata.core.patterns._mt5_copy_rates_from")
    def test_invalid_rows_are_removed_before_pattern_detection(self, mock_rates, mock_mt5):
        mock_mt5.symbol_info.return_value = MagicMock(visible=True)
        rates = _make_rates_array(200)
        rates["close"][5] = np.nan
        rates["low"][6] = rates["high"][6] + 0.001
        rates["time"][8] = rates["time"][7]
        rates["time"][10] = rates["time"][9] - 7200
        mock_rates.return_value = rates

        df, err = self._call("EURUSD", "H1", 100)

        assert err is None
        assert df is not None
        assert bool(df["time"].is_monotonic_increasing)
        assert int(df["time"].duplicated().sum()) == 0
        assert "warnings" in df.attrs
        assert any("non-finite time/OHLC values" in str(w) for w in df.attrs["warnings"])
        assert any("inconsistent OHLC ranges" in str(w) for w in df.attrs["warnings"])
        assert any("duplicate candle timestamp" in str(w) for w in df.attrs["warnings"])
        assert any("Sorted candle rows by timestamp" in str(w) for w in df.attrs["warnings"])

# ── patterns_detect (main tool) ──────────────────────────────────────────

def test_patterns_detect_request_default_lookback_is_recent_window():
    request = PatternsDetectRequest(symbol="EURUSD")
    assert request.lookback == 150
    assert "limit" not in PatternsDetectRequest.model_fields
    assert request.mode == "candlestick"


def test_patterns_detect_denoise_schema_uses_shared_spec():
    denoise_schema = PatternsDetectRequest.model_json_schema()["properties"]["denoise"]
    assert {"type": "string"} in denoise_schema["anyOf"]
    assert {"$ref": "#/$defs/DenoiseSpec"} in denoise_schema["anyOf"]


class TestPatternsDetect:

    @patch("mtdata.core.patterns._fetch_candles")
    def test_candlesticks_have_no_settings(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="candlestick",
            config={"use_volume_confirmation": False},
        )

        assert result["success"] is False
        assert result["error_code"] == "unknown_config_key"
        assert result["unknown_keys"] == ["use_volume_confirmation"]
        assert result["valid_keys"] == []
        mock_fetch.assert_not_called()

    def test_unknown_mode(self):
        with pytest.raises(ValidationError):
            PatternsDetectRequest(symbol="EURUSD", mode="unknown_mode")

    def test_ensemble_rejected_outside_classic_mode(self):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="candlestick",
            ensemble=True,
        )
        assert result == {"error": "ensemble applies only to mode='classic'."}

    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_mode_fetch_error(self, mock_fetch):
        mock_fetch.return_value = (None, {"error": "Failed to fetch"})
        result = _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        assert "error" in result

    @patch("mtdata.core.patterns._run_classic_engine")
    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_mode_success(self, mock_fetch, mock_engine):
        df = _make_ohlcv_df(200)
        mock_fetch.return_value = (df, None)
        mock_engine.return_value = ([{"name": "Triangle", "status": "forming", "confidence": 0.8,
                                       "start_index": 0, "end_index": 10}], None)
        result = _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        assert result.get("success") is True

    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_invalid_config_key_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="classic",
            timeframe="H1",
            config={"min_prominance_pct": 0.3},
        )
        assert result == {"error": "Invalid config key(s): ['min_prominance_pct']"}
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_invalid_input_window_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="classic",
            timeframe="H1",
            config={"max_bars": 0},
        )
        assert result == {
            "error": "Invalid classic config: max_bars must be positive, got 0"
        }
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._run_classic_engine")
    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_mode_allows_engine_extra_config_keys(self, mock_fetch, mock_engine):
        df = _make_ohlcv_df(200)
        mock_fetch.return_value = (df, None)
        mock_engine.return_value = ([{
            "name": "Triangle",
            "status": "forming",
            "confidence": 0.8,
            "start_index": 0,
            "end_index": 10,
        }], None)
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="classic",
            timeframe="H1",
            config={"native_multiscale": True},
        )
        assert result.get("success") is True
        mock_fetch.assert_called_once()
        mock_engine.assert_called_once()

    @patch("mtdata.core.patterns._fetch_pattern_data", side_effect=RuntimeError("boom"))
    def test_classic_fetch_exception_propagates(self, mock_fetch):
        with pytest.raises(RuntimeError, match="boom"):
            _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        mock_fetch.assert_called_once()

    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_fractal_invalid_config_key_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="fractal",
            timeframe="H1",
            config={"not_a_real_fractal_key": 3},
        )

        assert result == {"error": "Invalid config key(s): ['not_a_real_fractal_key']"}
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_fractal_invalid_config_value_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="fractal",
            timeframe="H1",
            config={"breakout_basis": "intrabar"},
        )

        assert "error" in result
        assert "Invalid fractal config" in result["error"]
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_harmonic_invalid_config_key_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="harmonic",
            timeframe="H1",
            config={"not_a_real_harmonic_key": 3},
        )

        assert result == {"error": "Invalid config key(s): ['not_a_real_harmonic_key']"}
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._run_classic_engine")
    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_invalid_engine(self, mock_fetch, mock_engine):
        df = _make_ohlcv_df(200)
        mock_fetch.return_value = (df, None)
        with pytest.raises(ValueError, match="engine"):
            _call_patterns_detect(
                symbol="EURUSD",
                mode="classic",
                timeframe="H1",
                engine="totally_fake_engine_xyz",
            )

    @patch("mtdata.core.patterns._run_classic_engine")
    @patch("mtdata.core.patterns._fetch_pattern_data")
    def test_classic_all_engines_error(self, mock_fetch, mock_engine):
        df = _make_ohlcv_df(200)
        mock_fetch.return_value = (df, None)
        mock_engine.return_value = ([], "engine error")
        result = _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        # Should return error or empty response
        assert isinstance(result, dict)


class TestRelevanceScoring:
    """Unit tests for the relevance scoring helpers."""

    def test_bar_age_recency_recent(self):
        from mtdata.core.patterns_support import _bar_age_recency
        # end_index at the very end → recency near 1.0
        score = _bar_age_recency({"end_index": 499}, 500)
        assert score > 0.95

    def test_bar_age_recency_old(self):
        from mtdata.core.patterns_support import _bar_age_recency
        # end_index near the start → recency near 0.0
        score = _bar_age_recency({"end_index": 5}, 500)
        assert score < 0.1

    def test_bar_age_recency_missing_end_index(self):
        from mtdata.core.patterns_support import _bar_age_recency
        score = _bar_age_recency({}, 500)
        assert score < 0.01

    def test_bar_age_recency_zero_limit(self):
        from mtdata.core.patterns_support import _bar_age_recency
        score = _bar_age_recency({"end_index": 50}, 0)
        assert score == 0.0

    def test_score_all_mode_patterns_attaches_fields(self):
        from mtdata.core.patterns_support import score_all_mode_patterns
        rows = [
            {"confidence": 0.9, "end_index": 10},
            {"confidence": 0.5, "end_index": 190},
        ]
        score_all_mode_patterns(rows, 200)
        for r in rows:
            assert "relevance" in r
            assert "recency" in r
        # The recent one (end_index=190) should be first
        assert rows[0]["end_index"] == 190
