"""Regression tests for the pattern API review fixes.

Each test pins a defect where the code silently substituted different data than
requested, or asserted a property of its own output that the computation could
not support.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mtdata.core.patterns import (
    _attach_pattern_geometry_disclosure,
    _require_full_ohlc_denoise_columns,
)
from mtdata.core.patterns_support import _visible_pattern_rows
from mtdata.core.patterns_use_cases import _all_mode_invalid_config_keys
from mtdata.patterns.common import prepare_ohlc_pattern_inputs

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


# ── Pivot-geometry degradation must reach the response ───────────────────


class TestPivotGeometryDisclosure:
    def _frame(self, n: int = 120, *, with_extremes: bool = True) -> pd.DataFrame:
        close = np.linspace(100.0, 110.0, n)
        data = {"time": np.arange(n, dtype=float), "close": close}
        if with_extremes:
            data["high"] = close + 0.5
            data["low"] = close - 0.5
        return pd.DataFrame(data)

    def test_close_only_fallback_is_disclosed(self):
        df = self._frame(with_extremes=False)
        prepare_ohlc_pattern_inputs(df, max_bars=1000, min_input_bars=10)

        resp: dict = {}
        _attach_pattern_geometry_disclosure(resp, df, limit=120)

        assert resp["pivot_geometry"]["used_close_for_high"] is True
        assert any("used close prices" in w for w in resp["warnings"])

    def test_attrs_reach_the_callers_frame_after_truncation(self):
        """The prep step slices before recording, so it wrote to a copy."""
        df = self._frame(300)
        prepare_ohlc_pattern_inputs(df, max_bars=100, min_input_bars=10)

        assert "pattern_ohlc_fallback" in df.attrs
        assert df.attrs["pattern_ohlc_fallback"]["analyzed_bars"] == 100

    def test_detector_side_truncation_is_disclosed(self):
        df = self._frame(300)
        prepare_ohlc_pattern_inputs(df, max_bars=100, min_input_bars=10)

        resp: dict = {}
        _attach_pattern_geometry_disclosure(resp, df, limit=300)

        assert resp["analyzed_bars"] == 100
        assert any("Only the most recent 100 of 300" in w for w in resp["warnings"])

    def test_clean_ohlc_emits_no_degradation_warning(self):
        df = self._frame()
        prepare_ohlc_pattern_inputs(df, max_bars=1000, min_input_bars=10)

        resp: dict = {}
        _attach_pattern_geometry_disclosure(resp, df, limit=120)

        assert "warnings" not in resp


# ── mode="all" namespaced config ─────────────────────────────────────────


class TestAllModeNamespacedConfig:
    class _Cfg:
        def __init__(self):
            self.min_confidence = 0.5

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
        assert self._call({"harmonic": {"min_confidence": 0.7}}) == []

    def test_unknown_key_inside_a_section_is_attributed_to_that_section(self):
        assert self._call({"harmonic": {"not_a_field": 1}}) == ["harmonic.not_a_field"]

    def test_unknown_top_level_key_is_still_reported(self):
        assert self._call({"min_prominance_pct": 1.0}) == ["min_prominance_pct"]
