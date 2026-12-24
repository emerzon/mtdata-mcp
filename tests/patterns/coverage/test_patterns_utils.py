"""Tests for pattern utilities and helper functions."""

import numpy as np
import pandas as pd
import pytest

from mtdata.core.patterns_support import (
    _config_bool,
    _config_float,
    _config_int,
    _round_value,
)
from mtdata.patterns.common import interval_containment_ratio, interval_overlap_ratio

# ── _round_value ──────────────────────────────────────────────────────────


def test_rounding_keeps_types_and_leaves_texts_alone() -> None:
    """A wave label "1" or the year "2026" once became a number."""
    rounded = _round_value({"flag": True, "count": np.int64(3), "ratio": 0.123456789, "label": "1", "years": ["2026"]})

    assert rounded == {"flag": True, "count": 3, "ratio": 0.12345679, "label": "1", "years": ["2026"]}
    assert rounded["flag"] is True and type(rounded["count"]) is int and type(rounded["label"]) is str
    assert _round_value(None) is None


# ── numbers and switches of a config ─────────────────────────────────────


def test_config_bool_reuses_canonical_spellings_and_defaults() -> None:
    assert _config_bool({"enabled": "on"}, "enabled", False) is True
    assert _config_bool({"enabled": "off"}, "enabled", True) is False
    assert _config_bool({"enabled": "invalid"}, "enabled", True) is True
    assert _config_bool({"enabled": None}, "enabled", False) is False


def test_numbers_of_a_config_replace_the_defaults() -> None:
    config = {"volume_profile_max_ticks": "4000", "volume_profile_tolerance_points": 1.35}

    assert _config_int(config, "volume_profile_max_ticks", 50_000) == 4000
    assert _config_float(config, "volume_profile_tolerance_points", 25.0) == 1.35
    assert _config_int({}, "volume_profile_max_ticks", 50_000) == 50_000


# ── _to_jsonable ──────────────────────────────────────────────────────────

class TestToJsonable:

    def _call(self, value):
        from mtdata.core.patterns import _to_jsonable
        return _to_jsonable(value)

    def test_numpy_float(self):
        result = self._call(np.float64(1.5))
        assert result == 1.5 and isinstance(result, float)

    def test_numpy_int(self):
        result = self._call(np.int64(42))
        assert result == 42 and isinstance(result, int)

    def test_pd_timestamp(self):
        ts = pd.Timestamp("2024-01-01 12:30")
        assert self._call(ts) == "2024-01-01T12:30Z"

    def test_dict(self):
        result = self._call({"a": np.float64(1.5)})
        assert result == {"a": 1.5}

    def test_list(self):
        result = self._call([np.int64(1), np.int64(2)])
        assert result == [1, 2]

    def test_tuple(self):
        result = self._call((np.int64(1),))
        assert result == [1]

    def test_set(self):
        result = self._call({np.int64(1)})
        assert isinstance(result, list)

    def test_plain_value(self):
        assert self._call("hello") == "hello"
        assert self._call(42) == 42


# ── _timestamp_to_label ──────────────────────────────────────────────────

class TestTimestampToLabel:

    def _call(self, ts):
        from mtdata.core.patterns import _timestamp_to_label
        return _timestamp_to_label(ts)

    def test_pd_timestamp(self):
        ts = pd.Timestamp("2024-06-15 09:30")
        assert self._call(ts) == "2024-06-15T09:30Z"

    def test_non_timestamp_returns_none(self):
        assert self._call(12345) is None

    def test_none_returns_none(self):
        assert self._call(None) is None

    def test_string_returns_none(self):
        assert self._call("2024-01-01") is None


# ── _parse_native_scale_factors ──────────────────────────────────────────

class TestParseNativeScaleFactors:

    def _call(self, config):
        from mtdata.core.patterns import _parse_native_scale_factors
        return _parse_native_scale_factors(config)

    def test_none_returns_defaults(self):
        result = self._call(None)
        assert 1.0 in result

    def test_empty_dict(self):
        result = self._call({})
        assert 1.0 in result

    def test_string_factors(self):
        result = self._call({"native_scale_factors": "0.5, 1.0, 2.0"})
        assert len(result) == 3
        assert 1.0 in result

    def test_list_factors(self):
        result = self._call({"native_scale_factors": [0.5, 1.0, 1.5]})
        assert len(result) == 3

    def test_dedup(self):
        result = self._call({"native_scale_factors": [1.0, 1.0, 1.0]})
        assert result.count(1.0) == 1

    def test_clamps_extremes(self):
        result = self._call({"native_scale_factors": [0.1, 10.0]})
        for v in result:
            assert 0.3 <= v <= 3.0

    def test_inserts_1_if_missing(self):
        result = self._call({"native_scale_factors": [0.5, 2.0]})
        assert any(round(v, 4) == 1.0 for v in result)

    def test_filters_non_positive(self):
        result = self._call({"native_scale_factors": [-1, 0, 1.0]})
        assert all(v > 0 for v in result)

    def test_native_scales_alias(self):
        result = self._call({"native_scales": "0.8, 1.0, 1.2"})
        assert len(result) == 3

    def test_semicolon_separator(self):
        result = self._call({"native_scale_factors": "0.8;1.0;1.5"})
        assert len(result) == 3


# ── overlap of two spans of bars ─────────────────────────────────────────


def test_the_overlap_is_a_share_of_both_spans_together():
    assert interval_overlap_ratio(0, 10, 0, 10) == interval_overlap_ratio(5, 5, 5, 5) == 1.0
    assert interval_overlap_ratio(0, 5, 10, 15) == 0.0
    assert interval_overlap_ratio(0, 9, 5, 14) == pytest.approx(5 / 15)
    assert interval_overlap_ratio(100, 140, 60, 200) < 0.3


def test_the_containment_is_a_share_of_the_shorter_span():
    assert interval_containment_ratio(100, 140, 60, 200) == interval_containment_ratio(10, 20, 10, 20) == 1.0
    assert interval_containment_ratio(0, 10, 50, 60) == 0.0
    # Bars 10 to 20, 11 bars, are in both; the shorter span has the 21 bars from 0 to 20
    assert interval_containment_ratio(0, 20, 10, 40) == pytest.approx(11 / 21)
