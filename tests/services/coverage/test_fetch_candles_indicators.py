"""Tests for fetch_candles indicator processing and NaN warmup-retry logic.

Covers:
  - Indicator specs: list-of-dicts, string, named-string, JSON
  - Normalisation of indicator display names
  - Unknown / malformed indicator errors
  - NaN warmup retry: success, empty-refetch, transient-empty, rebuild error,
    freshness-policy preservation
"""

import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from mtdata.services.data_service import fetch_candles

from ._helpers import (
    _APPLY_TI,
    _CACHED_INFO,
    _DS,
    _ESTIMATE_WARMUP,
    _GUARD,
    _MT5_CONFIG,
    _PARSE_START,
    _RATES_FROM,
    _RATES_RANGE,
    _RESOLVE_CTZ,
    _UTC,
    _make_rates,
    _mock_symbol_guard,
)


class TestFetchCandlesIndicators(unittest.TestCase):
    """Indicator spec parsing, application, and NaN-warmup retry for fetch_candles."""

    # ------------------------------------------------------------------ #
    # Valid indicator specs                                               #
    # ------------------------------------------------------------------ #

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['rsi_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=14)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicators_list_of_dicts(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        rates = _make_rates(30, step=3600)
        mock_from.return_value = rates

        def add_col(df, spec):
            df['rsi_14'] = 50.0
            return ['rsi_14']

        mock_ti.side_effect = add_col
        result = fetch_candles(
            'EURUSD', limit=10,
            indicators=[{'name': 'rsi', 'params': [14]}],
        )
        self.assertTrue(result.get('success'))

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['ema_20'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=20)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicators_string_spec(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_col(df, spec):
            df['ema_20'] = 1.1
            return ['ema_20']

        mock_ti.side_effect = add_col
        result = fetch_candles('EURUSD', limit=10, indicators='ema(20)')
        self.assertTrue(result.get('success'))

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['atr_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=14)
    @patch(_GUARD, _mock_symbol_guard)
    def test_ohlcv_projection_runs_after_indicator_calculation(
        self,
        mock_warmup,
        mock_ctz,
        mock_info,
        mock_from,
        mock_ti,
        mock_cfg,
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_atr(df, spec):
            self.assertTrue({'open', 'high', 'low', 'close'}.issubset(df.columns))
            df['atr_14'] = 0.001
            return ['atr_14']

        mock_ti.side_effect = add_atr
        result = fetch_candles(
            'EURUSD',
            limit=10,
            ohlcv='close',
            indicators='atr(14)',
        )

        self.assertTrue(result.get('success'))
        self.assertIn('close', result['data'][0])
        self.assertIn('atr_14', result['data'][0])
        self.assertNotIn('high', result['data'][0])
        self.assertNotIn('low', result['data'][0])
        self.assertEqual(result['ohlcv_filter'], 'close')
        self.assertEqual(
            result['processing_pipeline'],
            ['fetch_ohlcv', 'indicators', 'project_returned_ohlcv'],
        )
        self.assertEqual(result['indicator_input'], 'raw_ohlcv')

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['rsi_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=14)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicators_named_string_spec(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_col(df, spec):
            self.assertEqual(spec, 'rsi(length=14)')
            df['rsi_14'] = 50.0
            return ['rsi_14']

        mock_ti.side_effect = add_col
        result = fetch_candles('EURUSD', limit=10, indicators='rsi(length=14)')
        self.assertTrue(result.get('success'))

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['RSI_14', 'EMA_20', 'ATRr_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=20)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicator_display_names_and_spec_are_normalized(
        self,
        mock_warmup,
        mock_ctz,
        mock_info,
        mock_from,
        mock_ti,
        mock_cfg,
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_info.return_value.digits = 5
        mock_from.return_value = _make_rates(30, step=3600)

        def add_cols(df, spec):
            df['RSI_14'] = 50.0
            df['EMA_20'] = 1.143839
            df['ATRr_14'] = 2.2
            return ['RSI_14', 'EMA_20', 'ATRr_14']

        mock_ti.side_effect = add_cols

        result = fetch_candles('EURUSD', limit=10, indicators='RSI(14.0),EMA(20.0),ATR(14.0)')

        self.assertTrue(result.get('success'))
        self.assertEqual(
            result['meta']['diagnostics']['indicators']['spec'],
            'RSI(14),EMA(20),ATR(14)',
        )
        self.assertEqual(
            result['meta']['diagnostics']['indicators']['added_columns'],
            ['rsi_14', 'ema_20', 'atr_14'],
        )
        self.assertIn('rsi_14', result['data'][0])
        self.assertIn('ema_20', result['data'][0])
        self.assertIn('atr_14', result['data'][0])
        self.assertEqual(result['indicator_columns'], ['rsi_14', 'ema_20', 'atr_14'])
        self.assertEqual(result['indicators_spec'], 'RSI(14),EMA(20),ATR(14)')
        self.assertEqual(result['data'][0]['ema_20'], 1.14384)
        self.assertEqual(
            result['indicator_rounding'],
            {
                'price_columns': ['ema_20'],
                'price_precision': 5,
                'policy': 'symbol_price_precision',
            },
        )
        self.assertEqual(
            result['meta']['diagnostics']['indicators']['rounding'],
            result['indicator_rounding'],
        )
        self.assertNotIn('RSI_14', result['data'][0])
        self.assertNotIn('EMA_20', result['data'][0])
        self.assertNotIn('ATRr_14', result['data'][0])

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['ATRr_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=20)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicator_display_name_conflict_preserves_actual_column_name(
        self,
        mock_warmup,
        mock_ctz,
        mock_info,
        mock_from,
        mock_ti,
        mock_cfg,
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_cols(df, spec):
            df['atr_14'] = 99.0
            df['ATRr_14'] = 2.2
            return ['ATRr_14']

        mock_ti.side_effect = add_cols

        result = fetch_candles('EURUSD', limit=10, indicators='ATR(14.0)')

        self.assertTrue(result.get('success'))
        self.assertEqual(
            result['meta']['diagnostics']['indicators']['added_columns'],
            ['ATRr_14', 'atr_14'],
        )
        self.assertIn('ATRr_14', result['data'][0])
        self.assertEqual(result['data'][0]['ATRr_14'], 2.2)
        self.assertEqual(result['data'][0]['atr_14'], 99.0)

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['BBL_20_2.0'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=20)
    @patch(_GUARD, _mock_symbol_guard)
    def test_bbands_canonical_indicator_string_spec(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_col(df, spec):
            self.assertEqual(spec, 'bbands(20)')
            df['BBL_20_2.0'] = 1.1
            return ['BBL_20_2.0']

        mock_ti.side_effect = add_col
        result = fetch_candles('EURUSD', limit=10, indicators='bbands(20)')
        self.assertTrue(result.get('success'))

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['rsi_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=14)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicators_json_string(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_col(df, spec):
            df['rsi_14'] = 50.0
            return ['rsi_14']

        mock_ti.side_effect = add_col
        result = fetch_candles(
            'EURUSD', limit=10,
            indicators='[{"name":"rsi","params":[14]}]',
        )
        self.assertTrue(result.get('success'))

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI, return_value=['rsi_14'])
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=14)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicators_json_named_params(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_ti, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_col(df, spec):
            self.assertEqual(spec, 'rsi(length=14)')
            df['rsi_14'] = 50.0
            return ['rsi_14']

        mock_ti.side_effect = add_col
        result = fetch_candles(
            'EURUSD',
            limit=10,
            indicators='[{"name":"rsi","params":{"length":14}}]',
        )
        self.assertTrue(result.get('success'))

    # ------------------------------------------------------------------ #
    # Invalid indicator specs                                             #
    # ------------------------------------------------------------------ #

    @patch(_MT5_CONFIG)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=0)
    @patch(_GUARD, _mock_symbol_guard)
    def test_unknown_indicator_returns_error(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)
        result = fetch_candles('EURUSD', limit=10, indicators='nonexistent_indicator')
        self.assertIn('error', result)
        self.assertIn('Unknown indicator', result['error'])
        self.assertEqual(result['error_code'], 'indicator_not_found')
        self.assertEqual(result['related_tools'], ['indicators_list'])
        self.assertEqual(
            result['details']['unknown_indicators'],
            ['nonexistent_indicator'],
        )
        self.assertEqual(result['example'], 'rsi(14)')
        mock_from.assert_not_called()

    @patch(_MT5_CONFIG)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=0)
    @patch(_GUARD, _mock_symbol_guard)
    def test_indicator_param_syntax_error_is_friendly(self, mock_warmup, mock_ctz, mock_info, mock_from, mock_cfg):
        mock_cfg.get_time_offset_seconds.return_value = 0
        result = fetch_candles('EURUSD', limit=10, indicators='sma,20')
        self.assertEqual(result['error'], 'Indicator params must use parentheses, e.g. sma(20), not sma,20.')
        self.assertEqual(result['error_code'], 'invalid_indicator_parameter')
        self.assertEqual(result['details']['parameter'], 'indicators')
        self.assertNotIn('Error getting rates', result['error'])
        mock_from.assert_not_called()

    @patch(_MT5_CONFIG)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=0)
    @patch(_GUARD, _mock_symbol_guard)
    def test_invalid_indicator_json_returns_parse_error(
        self,
        mock_warmup,
        mock_ctz,
        mock_info,
        mock_from,
        mock_cfg,
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        result = fetch_candles('EURUSD', limit=10, indicators='[{"name":"rsi","params":[14]}')
        self.assertTrue(result['error'].startswith('Invalid indicator JSON:'))
        self.assertEqual(result['error_code'], 'invalid_indicator_parameter')
        self.assertNotIn('Error getting rates', result['error'])
        mock_from.assert_not_called()

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=0)
    @patch(_GUARD, _mock_symbol_guard)
    def test_invalid_indicator_parameter_is_not_wrapped_as_rates_error(
        self,
        mock_warmup,
        mock_ctz,
        mock_info,
        mock_from,
        mock_ti,
        mock_cfg,
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(10, step=3600)
        mock_ti.side_effect = ValueError(
            "Indicator 'rsi' parameter 'length' must be greater than 0; received 0."
        )

        result = fetch_candles('EURUSD', limit=10, indicators='rsi(0)')

        self.assertEqual(result['error_code'], 'invalid_indicator_parameter')
        self.assertIn("parameter 'length'", result['error'])
        self.assertEqual(result['details']['parameter'], 'indicators')
        self.assertEqual(result['details']['received'], 'rsi(0)')
        self.assertNotIn('Error getting rates', result['error'])
        self.assertEqual(result['related_tools'], ['indicators_list'])

    # ------------------------------------------------------------------ #
    # Values that are missing on purpose                                   #
    # ------------------------------------------------------------------ #

    @patch(_MT5_CONFIG)
    @patch(_APPLY_TI)
    @patch(_RATES_FROM)
    @patch(_CACHED_INFO, return_value=MagicMock())
    @patch(_RESOLVE_CTZ, return_value=None)
    @patch(_ESTIMATE_WARMUP, return_value=7)
    @patch(_GUARD, _mock_symbol_guard)
    def test_inactive_supertrend_bands_are_null_without_a_warning(
        self,
        mock_warmup,
        mock_ctz,
        mock_info,
        mock_from,
        mock_ti,
        mock_cfg,
    ):
        mock_cfg.get_time_offset_seconds.return_value = 0
        mock_from.return_value = _make_rates(30, step=3600)

        def add_supertrend_columns(df, spec):
            self.assertEqual(spec, 'supertrend(7,3)')
            row_count = len(df)
            long_regime = [index % 2 == 0 for index in range(row_count)]
            df['SUPERT_7_3.0'] = 1.1
            df['SUPERTd_7_3.0'] = [1.0 if active else -1.0 for active in long_regime]
            df['SUPERTl_7_3.0'] = [1.0 if active else float('nan') for active in long_regime]
            df['SUPERTs_7_3.0'] = [float('nan') if active else 1.2 for active in long_regime]
            return [
                'SUPERT_7_3.0',
                'SUPERTd_7_3.0',
                'SUPERTl_7_3.0',
                'SUPERTs_7_3.0',
            ]

        mock_ti.side_effect = add_supertrend_columns

        result = fetch_candles('EURUSD', limit=5, indicators='supertrend(7,3)')

        self.assertTrue(result.get('success'))
        self.assertEqual(result['returned_count'], 5)
        self.assertEqual(mock_ti.call_count, 1)
        self.assertNotIn('warnings', result)
        for row in result['data']:
            long_missing = row['supertl_7_3'] is None
            short_missing = row['superts_7_3'] is None
            self.assertNotEqual(long_missing, short_missing)


if __name__ == '__main__':
    unittest.main()
