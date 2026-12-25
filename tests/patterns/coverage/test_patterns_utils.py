"""Tests for pattern utilities and helper functions."""

import numpy as np
import pandas as pd
import pytest

from mtdata.core.patterns_engines import _round_value
from mtdata.patterns.common import interval_containment_ratio, interval_overlap_ratio

# ── _round_value ──────────────────────────────────────────────────────────


def test_rounding_keeps_types_and_leaves_texts_alone() -> None:
    """A wave label "1" or the year "2026" once became a number."""
    rounded = _round_value({"flag": True, "count": np.int64(3), "ratio": 0.123456789, "label": "1", "years": ["2026"]})

    assert rounded == {"flag": True, "count": 3, "ratio": 0.12345679, "label": "1", "years": ["2026"]}
    assert rounded["flag"] is True and type(rounded["count"]) is int and type(rounded["label"]) is str
    assert _round_value(None) is None


# ── _to_jsonable ──────────────────────────────────────────────────────────

class TestToJsonable:

    def _call(self, value):
        from mtdata.core.patterns_engines import _to_jsonable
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
        from mtdata.core.patterns_engines import _timestamp_to_label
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
