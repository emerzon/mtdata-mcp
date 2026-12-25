"""Errors and settings of the pattern tool."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from mtdata.core.patterns_requests import PatternsDetectRequest
from tests.patterns._bars import random_bars


def _fully_unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _call_patterns_detect(**kwargs):
    from mtdata.core.patterns import patterns_detect

    inner = _fully_unwrap(patterns_detect)
    with patch("mtdata.core.patterns.ensure_mt5_connection_or_raise", return_value=None):
        return inner(request=PatternsDetectRequest(**kwargs))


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

    @patch("mtdata.core.patterns._load_bars")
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

    @patch("mtdata.core.patterns._load_bars")
    def test_classic_mode_fetch_error(self, mock_fetch):
        mock_fetch.return_value = (None, {"error": "Failed to fetch"})
        result = _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        assert "error" in result

    @patch("mtdata.core.patterns._load_bars")
    def test_classic_invalid_config_key_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="classic",
            timeframe="H1",
            config={"min_prominance_pct": 0.3},
        )
        assert result == {"error": "Invalid config key(s): ['min_prominance_pct']"}
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._load_bars")
    def test_classic_invalid_input_window_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="classic",
            timeframe="H1",
            config={"max_bars": 0},
        )
        assert result["error_code"] == "invalid_parameter"
        assert result["error"] == "Invalid classic config: max_bars must be at least 100, got 0"
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._load_bars", side_effect=RuntimeError("boom"))
    def test_classic_fetch_exception_propagates(self, mock_fetch):
        with pytest.raises(RuntimeError, match="boom"):
            _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        mock_fetch.assert_called_once()

    @patch("mtdata.core.patterns._load_bars")
    def test_fractal_invalid_config_key_returns_error_before_fetch(self, mock_fetch):
        result = _call_patterns_detect(
            symbol="EURUSD",
            mode="fractal",
            timeframe="H1",
            config={"not_a_real_fractal_key": 3},
        )

        assert result == {"error": "Invalid config key(s): ['not_a_real_fractal_key']"}
        mock_fetch.assert_not_called()

    @patch("mtdata.core.patterns._load_bars")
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

    @patch("mtdata.core.patterns._load_bars")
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
    @patch("mtdata.core.patterns._load_bars")
    def test_classic_invalid_engine(self, mock_fetch, mock_engine):
        df = random_bars(200, 42)
        df.attrs["warmup_bars"] = 0
        mock_fetch.return_value = (df, None)
        with pytest.raises(ValueError, match="engine"):
            _call_patterns_detect(
                symbol="EURUSD",
                mode="classic",
                timeframe="H1",
                engine="totally_fake_engine_xyz",
            )

    @patch("mtdata.core.patterns._run_classic_engine")
    @patch("mtdata.core.patterns._load_bars")
    def test_classic_all_engines_error(self, mock_fetch, mock_engine):
        df = random_bars(200, 42)
        df.attrs["warmup_bars"] = 0
        mock_fetch.return_value = (df, None)
        mock_engine.return_value = ([], "engine error")
        result = _call_patterns_detect(symbol="EURUSD", mode="classic", timeframe="H1")
        assert (result["success"], result["error"]) == (False, "engine error")
        assert result["error_code"] == "pattern_engines_failed"
