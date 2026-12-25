"""Tests for the filters of fetch_candles: before and after the indicators, and their warnings."""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from mtdata.services import data_service
from mtdata.services.data_service import fetch_candles

from ._helpers import (
    _APPLY_TI,
    _CACHED_INFO,
    _DS,
    _ESTIMATE_WARMUP,
    _GUARD,
    _MT5_CONFIG,
    _RATES_FROM,
    _RESOLVE_CTZ,
    _make_rates,
    _mock_symbol_guard,
)


class TestFetchCandlesAdvanced(unittest.TestCase):
    """Denoise tests for fetch_candles."""

    @patch(_MT5_CONFIG)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=0)
    @patch(_GUARD, _mock_symbol_guard)
    def test_default_denoise_preserves_broker_close(
        self, mock_warmup, mock_ctz, mock_info, mock_from, mock_cfg
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        rates = _make_rates(10, step=3600)
        mock_from.return_value = rates

        result = fetch_candles("EURUSD", limit=5, denoise={"method": "sma"})

        self.assertTrue(result.get("success"))
        latest = result["data"][-1]
        # The fixture's final bar is still forming and is omitted by default.
        self.assertAlmostEqual(latest["close"], rates[-2]["close"])
        self.assertIn("close_dn", latest)
        self.assertNotAlmostEqual(latest["close_dn"], latest["close"])
        application = result["denoise"]["applications"][0]
        self.assertTrue(application["keep_original"])
        self.assertEqual(application["overwrote_columns"], [])

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=0)
    @patch(_GUARD, _mock_symbol_guard)
    def test_denoise_kalman_rsi_emits_suffixed_indicator_column(
        self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_rsi(df, spec):
            df["rsi_14"] = df["close"]
            return ["rsi_14"]

        mock_ti.side_effect = add_rsi
        result = fetch_candles(
            "EURUSD",
            limit=5,
            indicators="rsi(14)",
            denoise={"method": "sma"},
        )

        self.assertTrue(result.get("success"))
        latest = result["data"][-1]
        self.assertIn("rsi_14_dn", latest)
        self.assertNotIn("rsi_14", latest)
        self.assertEqual(result["indicator_column_suffix"], "_dn")
        self.assertEqual(result["indicator_input"], "pre_ti_denoised_ohlcv")

    def test_pre_ti_indicators_use_denoised_values_and_restore_raw_close(self):
        df = pd.DataFrame(
            {"close": [1.0, 2.0, 3.0], "close_dn": [10.0, 20.0, 30.0]}
        )
        df.attrs["denoise_last_application"] = {"added_columns": ["close_dn"]}
        observed = {}

        def apply_indicator(frame, _spec):
            observed["close"] = frame["close"].tolist()
            frame["TEST"] = frame["close"] * 2
            return ["TEST"]

        with patch(f"{_DS}._apply_ta_indicators", side_effect=apply_indicator):
            columns = data_service.candles._apply_indicator_stage(
                df,
                [],
                "test",
                {"method": "sma", "when": "pre_ti"},
            )

        self.assertEqual(observed["close"], [10.0, 20.0, 30.0])
        self.assertEqual(df["close"].tolist(), [1.0, 2.0, 3.0])
        self.assertNotIn("test", df.columns)
        self.assertEqual(df["test_dn"].tolist(), [20.0, 40.0, 60.0])
        self.assertEqual(columns, ["test_dn"])

    def test_close_only_pre_ti_denoise_suffixes_rsi_column(self):
        df = pd.DataFrame(
            {
                "open": [1.0, 2.0, 3.0],
                "high": [1.2, 2.2, 3.2],
                "low": [0.8, 1.8, 2.8],
                "close": [1.0, 2.0, 3.0],
                "close_dn": [10.0, 20.0, 30.0],
            }
        )
        df.attrs["denoise_last_application"] = {"added_columns": ["close_dn"]}

        def apply_indicator(frame, _spec):
            frame["rsi_14"] = frame["close"] * 2
            return ["rsi_14"]

        with patch(f"{_DS}._apply_ta_indicators", side_effect=apply_indicator):
            columns = data_service.candles._apply_indicator_stage(
                df,
                [],
                "rsi(14)",
                {"method": "kalman", "when": "pre_ti"},
            )

        self.assertNotIn("rsi_14", df.columns)
        self.assertEqual(df["rsi_14_dn"].tolist(), [20.0, 40.0, 60.0])
        self.assertEqual(columns, ["rsi_14_dn"])
        self.assertEqual(df["close"].tolist(), [1.0, 2.0, 3.0])

if __name__ == '__main__':
    unittest.main()
