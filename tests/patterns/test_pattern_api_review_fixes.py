"""Regression tests for the pattern API review fixes.

Each test pins a defect where the code silently substituted different data than
requested, or asserted a property of its own output that the computation could
not support.
"""

from __future__ import annotations

import pytest

from mtdata.core.patterns import _require_full_ohlc_denoise_columns
from mtdata.core.patterns_use_cases import _all_mode_invalid_config_keys

# ── Denoise must cover the whole candle ──────────────────────────────────


class TestDenoiseColumnPolicy:
    def test_omitted_columns_default_to_full_ohlc(self):
        spec = _require_full_ohlc_denoise_columns(
            {"method": "ema", "columns": ["close"]},
            requested={"method": "ema"},
        )

        assert spec["columns"] == "ohlc"

    def test_explicitly_partial_columns_are_rejected(self):
        with pytest.raises(ValueError, match="requires all OHLC columns"):
            _require_full_ohlc_denoise_columns(
                {"method": "ema", "columns": ["close"]},
                requested={"method": "ema", "columns": ["close"]},
            )

    @pytest.mark.parametrize("columns", ["ohlc", "ohlcv", ["open", "high", "low", "close"]])
    def test_complete_column_sets_pass_through(self, columns):
        spec = _require_full_ohlc_denoise_columns(
            {"method": "ema", "columns": columns},
            requested={"method": "ema", "columns": columns},
        )

        assert spec["columns"] == columns


# ── mode="all" namespaced config ─────────────────────────────────────────


class TestAllModeNamespacedConfig:
    class _Cfg:
        def __init__(self):
            self.swing_atr = 3.0

    def _call(self, config):
        cfgs = {name: self._Cfg() for name in ("classic", "elliott", "fractal", "harmonic")}
        return _all_mode_invalid_config_keys(
            config,
            classic_cfg=cfgs["classic"],
            elliott_cfg=cfgs["elliott"],
            fractal_cfg=cfgs["fractal"],
            harmonic_cfg=cfgs["harmonic"],
            classic_invalid=[],
            elliott_invalid=[],
            fractal_invalid=[],
            harmonic_invalid=[],
        )

    def test_section_name_is_not_an_invalid_key(self):
        """The documented per-detector namespacing must not self-report as invalid."""
        assert self._call({"harmonic": {"swing_atr": 4}}) == []

    def test_unknown_key_inside_a_section_is_attributed_to_that_section(self):
        assert self._call({"harmonic": {"not_a_field": 1}}) == ["harmonic.not_a_field"]

    def test_unknown_top_level_key_is_still_reported(self):
        assert self._call({"swing_atrr": 1.0}) == ["swing_atrr"]
