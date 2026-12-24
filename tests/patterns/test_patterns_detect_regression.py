"""Regression tests for patterns_detect bug fixes.

Covers:
- Forming confidence cap (Bug 1)
- Limits for the length and age of chart patterns (Bug 2)
- Freshness warning in _fetch_pattern_data (Bug 4)
- _bar_age_recency per-TF data length
"""

from __future__ import annotations

import math
from dataclasses import replace
from unittest import TestCase

import numpy as np
import pandas as pd

from mtdata.patterns.classic import _postprocess_classic_results
from mtdata.patterns.classic_impl.config import (
    ClassicDetectorConfig,
    ClassicPatternResult,
)


class TestFormingConfidenceCap(TestCase):
    """Forming patterns must never reach 1.0 (100%) confidence."""

    def _make_result(self, status: str = "forming", confidence: float = 1.0,
                     start_index: int = 0, end_index: int = 90, name: str = "ascending_triangle") -> ClassicPatternResult:
        return ClassicPatternResult(
            name=name,
            start_index=start_index,
            end_index=end_index,
            start_time=0.0,
            end_time=float(end_index * 3600),
            status=status,
            confidence=confidence,
            details={},
        )

    def test_forming_confidence_capped_at_0_95(self):
        """A forming pattern with confidence=1.0 must be capped at 0.95."""
        results = [self._make_result(status="forming", confidence=1.0, end_index=95)]
        cfg = ClassicDetectorConfig(
            max_pattern_age_bars=500,
            max_pattern_span_bars=500,
            min_confidence=0.0,
        )
        processed = _postprocess_classic_results(results, cfg, n=100)
        assert len(processed) == 1
        assert processed[0].confidence <= 0.95
        assert processed[0].confidence > 0.0

    def test_forming_at_0_96_is_capped(self):
        results = [self._make_result(status="forming", confidence=0.96, end_index=95)]
        cfg = ClassicDetectorConfig(max_pattern_age_bars=500, max_pattern_span_bars=500)
        processed = _postprocess_classic_results(results, cfg, n=100)
        assert processed[0].confidence <= 0.95

    def test_forming_at_0_90_is_not_changed(self):
        results = [self._make_result(status="forming", confidence=0.90, end_index=95)]
        cfg = ClassicDetectorConfig(max_pattern_age_bars=500, max_pattern_span_bars=500)
        processed = _postprocess_classic_results(results, cfg, n=100)
        assert processed[0].confidence == 0.90

    def test_completed_at_1_0_is_not_capped(self):
        """Completed patterns CAN have 1.0 confidence."""
        results = [self._make_result(status="completed", confidence=1.0, end_index=95)]
        cfg = ClassicDetectorConfig(max_pattern_age_bars=500, max_pattern_span_bars=500)
        processed = _postprocess_classic_results(results, cfg, n=100)
        assert processed[0].confidence == 1.0

    def test_forming_cap_applied_after_calibration(self):
        """Cap must apply after calibration, so calibrated=1.0 is still capped."""
        results = [self._make_result(status="forming", confidence=1.0, end_index=95)]
        cfg = ClassicDetectorConfig(
            max_pattern_age_bars=500,
            max_pattern_span_bars=500,
            calibrate_confidence=True,
        )
        processed = _postprocess_classic_results(results, cfg, n=100)
        assert processed[0].confidence <= 0.95

    def test_span_limit_counts_inclusive_geometry_bars(self):
        result = self._make_result(
            status="completed",
            confidence=0.8,
            start_index=0,
            end_index=100,
        )
        cfg = ClassicDetectorConfig(
            max_pattern_age_bars=500,
            max_pattern_span_bars=100,
        )

        assert _postprocess_classic_results([result], cfg, n=101) == []

    def test_span_limit_excludes_separate_confirmation_from_geometry(self):
        result = self._make_result(
            status="completed",
            confidence=0.8,
            start_index=0,
            end_index=100,
        )
        result.details = {
            "geometry_start_index": 0,
            "geometry_end_index": 99,
            "geometry_span_bars": 100,
            "confirmation_index": 100,
        }
        cfg = ClassicDetectorConfig(
            max_pattern_age_bars=500,
            max_pattern_span_bars=100,
        )

        assert _postprocess_classic_results([result], cfg, n=101) == [result]


class TestLimitsForChartPatterns:
    """The length of a chart pattern counts bars on every timeframe, its age follows the calendar."""

    @staticmethod
    def _limits(timeframe: str, **options):
        from types import SimpleNamespace

        from mtdata.core.patterns_use_cases import _apply_classic_limits

        cfg = SimpleNamespace(max_pattern_span_bars=None, max_pattern_age_bars=None)
        _apply_classic_limits(cfg, options, timeframe)
        return cfg.max_pattern_span_bars, cfg.max_pattern_age_bars

    def test_a_pattern_may_be_as_long_on_weekly_bars_as_on_hourly_ones(self):
        """90 days once allowed 15 weekly bars, but a cup or a rounding needs 100 and more."""
        assert [self._limits(timeframe)[0] for timeframe in ("M5", "H1", "D1", "W1", "MN1")] == [250] * 5

    def test_the_end_of_a_pattern_may_be_half_a_year_old(self):
        assert [self._limits(timeframe)[1] for timeframe in ("M5", "H1", "D1", "W1", "MN1")] == [400, 400, 180, 30, 30]

    def test_limits_of_the_caller_stay(self):
        assert self._limits("H1", max_pattern_span_bars=40, max_pattern_age_bars=7) == (None, None)


class TestBarAgeRecencyWithDataLength(TestCase):
    """_bar_age_recency should use per-row _data_length when available."""

    def test_data_length_preferred_over_limit(self):
        from mtdata.core.patterns_support import _bar_age_recency
        # Pattern at end_index=195 in a 200-bar dataset
        row = {"end_index": 195, "_data_length": 200}
        score = _bar_age_recency(row, limit=1000)
        # bars_ago = 200 - 1 - 195 = 4, half_life = 40
        expected = math.exp(-0.693 * 4 / 40)
        assert abs(score - expected) < 0.01
        # Without _data_length, bars_ago would be 804, giving near-zero score
        row_no_dl = {"end_index": 195}
        score_no_dl = _bar_age_recency(row_no_dl, limit=1000)
        assert score > score_no_dl * 10, "With _data_length, score should be much higher"

    def test_zero_limit_with_no_data_length_returns_zero(self):
        from mtdata.core.patterns_support import _bar_age_recency
        assert _bar_age_recency({"end_index": 5}, 0) == 0.0

    def test_zero_data_length_returns_zero(self):
        from mtdata.core.patterns_support import _bar_age_recency
        assert _bar_age_recency({"end_index": 5, "_data_length": 0}, 0) == 0.0


class TestApplyConfidenceDeltaFormingCap(TestCase):
    """_apply_confidence_delta must respect forming cap."""

    def test_forming_row_capped_at_0_95(self):
        from mtdata.core.patterns_support import _apply_confidence_delta
        row = {"confidence": 0.90, "status": "forming"}
        _apply_confidence_delta(row, 0.20)  # 0.90 + 0.20 = 1.10 → capped at 0.95
        assert row["confidence"] <= 0.95

    def test_completed_row_can_reach_1_0(self):
        from mtdata.core.patterns_support import _apply_confidence_delta
        row = {"confidence": 0.90, "status": "completed"}
        _apply_confidence_delta(row, 0.20)
        assert row["confidence"] == 1.0

    def test_saturated_confidence_reports_zero_applied_delta(self):
        from mtdata.patterns.enrichment import _apply_confidence_delta

        row = {"confidence": 1.0, "status": "closed"}
        applied = _apply_confidence_delta(row, 0.08)
        assert applied == 0.0
        assert row["confidence"] == 1.0

        forming = {"confidence": 0.95, "status": "forming"}
        applied_forming = _apply_confidence_delta(forming, 0.10)
        assert applied_forming == 0.0
        assert forming["confidence"] == 0.95

    def test_partial_headroom_reports_only_applied_delta(self):
        from mtdata.patterns.enrichment import _apply_confidence_delta

        row = {"confidence": 0.97, "status": "closed"}
        applied = _apply_confidence_delta(row, 0.08)
        assert abs(applied - 0.03) < 1e-12
        assert row["confidence"] == 1.0
