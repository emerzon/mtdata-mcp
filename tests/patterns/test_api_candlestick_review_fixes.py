"""Regression tests for the pattern API and candlestick review fixes.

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
from mtdata.core.patterns_use_cases import (
    _all_mode_invalid_config_keys,
    _request_field_default,
)
from mtdata.patterns.candlestick import (
    _NON_DIRECTIONAL_CANDLESTICK_PATTERNS,
    _ROBUST_CANDLESTICK_WHITELIST,
    _SHORT_BODY_CANDLESTICK_PATTERNS,
    _candlestick_hit_span_bars,
    _candlestick_volume_warmup_bars,
    _dedupe_redundant_candlestick_hits,
    _extract_candlestick_rows,
)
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


# ── Candlestick-only parameter guards ────────────────────────────────────


class TestCandlestickOnlyDefaults:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [("min_strength", 0.70), ("min_gap", 3), ("robust_only", False)],
    )
    def test_defaults_are_read_from_the_request_model(self, name, expected):
        assert _request_field_default(name) == expected


# ── Fractal stale levels ─────────────────────────────────────────────────


class TestStaleLevelVisibility:
    ROWS = [
        {"status": "active"},
        {"status": "stale"},
        {"status": "broken"},
    ]

    def test_stale_hidden_by_default(self):
        visible = _visible_pattern_rows(self.ROWS, include_completed=False)

        assert [row["status"] for row in visible] == ["active"]

    def test_stale_opt_in_is_honoured(self):
        visible = _visible_pattern_rows(
            self.ROWS, include_completed=False, include_stale=True
        )

        assert [row["status"] for row in visible] == ["active", "stale"]


# ── Candlestick geometry and direction ───────────────────────────────────


class TestCandlestickDirectionality:
    def test_inside_is_not_signed_by_candle_colour(self):
        assert "inside" in _NON_DIRECTIONAL_CANDLESTICK_PATTERNS

    def test_generic_inside_is_suppressed_by_harami_regardless_of_sign(self):
        """The generic form reports no direction, so a sign match cannot be required."""
        names = np.array(["inside", "harami"], dtype=object)
        spans = np.array([2, 2], dtype=int)
        # Opposite signs: inside is bearish-coloured, harami is bullish.
        values = np.array([-100.0, 100.0], dtype=float)

        kept = _dedupe_redundant_candlestick_hits(
            np.array([0, 1], dtype=int),
            values_row=values,
            normalized_names=names,
            span_values=spans,
            end_index=5,
        )

        assert names[kept].tolist() == ["harami"]


class TestCandlestickBodyExpectation:
    @pytest.mark.parametrize("name", ["hammer", "shootingstar", "hangingman", "harami"])
    def test_short_body_patterns_are_classified(self, name):
        """These are short-body by definition but are not deprioritized."""
        assert name in _SHORT_BODY_CANDLESTICK_PATTERNS

    def _score_rows(self, body_fraction: float) -> float:
        n = 40
        high = np.full(n, 101.0)
        low = np.full(n, 99.0)
        span = high[0] - low[0]
        open_ = np.full(n, 100.0 - body_fraction * span / 2.0)
        close = np.full(n, 100.0 + body_fraction * span / 2.0)
        df_tail = pd.DataFrame(
            {
                "time": np.arange(n, dtype=float),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            }
        )
        temp_tail = pd.DataFrame({"CDL_HAMMER": np.zeros(n)})
        temp_tail.loc[n - 1, "CDL_HAMMER"] = 100.0
        rows = _extract_candlestick_rows(
            df_tail,
            temp_tail,
            ["CDL_HAMMER"],
            threshold=0.0,
            robust_only=False,
            robust_set=set(),
            whitelist_set=None,
            min_gap=0,
            top_k=3,
            deprioritize=set(),
            include_metrics=True,
        )
        assert rows, "expected the seeded hammer hit"
        return float(rows[0][3])

    def test_small_body_hammer_outscores_large_body_hammer(self):
        assert self._score_rows(0.1) > self._score_rows(0.9)


class TestCandlestickConfirmationSpan:
    def test_hikkake_confirmation_bar_widens_the_span(self):
        setup = _candlestick_hit_span_bars("hikkake", base_span=3, value=100.0)
        confirmation = _candlestick_hit_span_bars("hikkake", base_span=3, value=200.0)

        assert setup == 3
        assert confirmation == 6

    def test_other_patterns_are_unaffected_by_magnitude(self):
        assert _candlestick_hit_span_bars("engulfing", base_span=2, value=200.0) == 2


class TestCandlestickVolumeWarmup:
    def test_warmup_covers_trailing_signal_and_full_baseline(self):
        warmup = _candlestick_volume_warmup_bars(
            {"volume_confirm_lookback_bars": 20, "volume_confirm_breakout_bars": 2}
        )

        assert warmup == 21

    def test_disabled_confirmation_needs_no_warmup(self):
        assert _candlestick_volume_warmup_bars({"use_volume_confirmation": False}) == 0


class TestRobustWhitelistPhantoms:
    def test_robust_names_are_documented_as_possibly_absent(self):
        """`outside` is absent from pandas-ta-classic; the coverage payload
        discloses backend gaps rather than intersecting them away silently."""
        assert "outside" in _ROBUST_CANDLESTICK_WHITELIST

