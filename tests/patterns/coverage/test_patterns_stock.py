"""Tests for stock pattern utilities."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from mtdata.core import patterns_engines as patterns
from tests.patterns._bars import random_bars


class TestInferStockPatternStatus:

    def _call(self, row):
        from mtdata.core.patterns_engines import _infer_stock_pattern_status

        return _infer_stock_pattern_status(row)

    def test_missing_lifecycle_is_detected(self):
        assert self._call({"pattern": "DTOP"}) == "detected"

    def test_explicit_lifecycle_is_preserved(self):
        assert self._call({"status": "forming"}) == "forming"
        assert self._call({"status": "confirmed"}) == "completed"

    def test_unknown_lifecycle_is_detected(self):
        assert self._call({"status": "historical"}) == "detected"


# ── _map_stock_pattern_name ──────────────────────────────────────────────

class TestMapStockPatternName:

    def _call(self, row):
        from mtdata.core.patterns_engines import _map_stock_pattern_name
        return _map_stock_pattern_name(row)

    def test_trng_with_alt(self):
        assert self._call({"pattern": "TRNG", "alt_name": "Ascending"}) == "Ascending Triangle"
        # The same name as our own search has, or the two rows would never merge
        assert self._call({"pattern": "TRNG", "alt_name": "Symmetric"}) == "Symmetrical Triangle"

    def test_dtop(self):
        assert self._call({"pattern": "DTOP", "alt_name": ""}) == "Double Top"

    def test_dbot(self):
        assert self._call({"pattern": "DBOT", "alt_name": ""}) == "Double Bottom"

    def test_hnsd(self):
        assert self._call({"pattern": "HNSD", "alt_name": ""}) == "Head and Shoulders"

    def test_with_alt_name(self):
        assert self._call({"pattern": "FLAGU", "alt_name": "Custom"}) == "Custom"

    def test_unknown_code(self):
        assert self._call({"pattern": "XXXX", "alt_name": ""}) == "XXXX"

    def test_empty(self):
        result = self._call({})
        assert isinstance(result, str)


# ── _load_stock_pattern_utils ────────────────────────────────────────────

class TestLoadStockPatternUtils:

    def _call(self, config=None):
        from mtdata.core.patterns_engines import (
            _STOCK_PATTERN_UTILS_CACHE,
            _load_stock_pattern_utils,
        )
        _STOCK_PATTERN_UTILS_CACHE.clear()
        return _load_stock_pattern_utils(config)

    @patch("importlib.import_module", side_effect=ImportError("no module"))
    def test_import_error(self, mock_import):
        mod, err = self._call()
        assert mod is None
        assert err is not None and "unavailable" in err

    @patch("importlib.import_module")
    def test_missing_functions(self, mock_import):
        mock_mod = MagicMock(spec=[])
        mock_import.return_value = mock_mod
        mod, err = self._call()
        assert mod is None
        assert "missing" in (err or "")

    @patch("importlib.import_module")
    def test_success(self, mock_import):
        mock_mod = MagicMock()
        mock_mod.get_max_min = MagicMock()
        mock_mod.find_double_top = MagicMock()
        mock_mod.find_double_bottom = MagicMock()
        mock_import.return_value = mock_mod
        mod, err = self._call()
        assert mod is not None
        assert err is None

    @patch("importlib.import_module")
    def test_concurrent_calls_import_once(self, mock_import):
        from mtdata.core.patterns_engines import (
            _STOCK_PATTERN_UTILS_CACHE,
            _load_stock_pattern_utils,
        )

        _STOCK_PATTERN_UTILS_CACHE.clear()
        try:
            mock_mod = MagicMock()
            mock_mod.get_max_min = MagicMock()
            mock_mod.find_double_top = MagicMock()
            mock_mod.find_double_bottom = MagicMock()

            call_count = 0
            call_count_lock = threading.Lock()
            start_barrier = threading.Barrier(2)

            def slow_import(name):
                nonlocal call_count
                with call_count_lock:
                    call_count += 1
                time.sleep(0.05)
                return mock_mod

            mock_import.side_effect = slow_import

            def worker():
                start_barrier.wait()
                return _load_stock_pattern_utils(None)

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda _: worker(), range(2)))

            assert call_count == 1
            assert results == [(mock_mod, None), (mock_mod, None)]
        finally:
            _STOCK_PATTERN_UTILS_CACHE.clear()


# ── _index_pos_for_timestamp ─────────────────────────────────────────────

class TestIndexPosForTimestamp:

    def _call(self, index, ts):
        from mtdata.core.patterns_engines import _index_pos_for_timestamp
        return _index_pos_for_timestamp(index, ts)

    def test_found(self):
        idx = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
        result = self._call(idx, "2024-01-02")
        assert result == 1

    def test_not_found(self):
        idx = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02"]))
        result = self._call(idx, "2025-06-01")
        assert result is None


# ── _build_stock_pattern_frame ───────────────────────────────────────────

class TestBuildStockPatternFrame:

    def _call(self, df):
        from mtdata.core.patterns_engines import _build_stock_pattern_frame
        return _build_stock_pattern_frame(df)

    def test_basic(self):
        result = self._call(random_bars(50, 1))
        assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(result) == 50 and isinstance(result.index, pd.DatetimeIndex)

    def test_no_time_column(self):
        result = self._call(random_bars(50, 1).drop(columns="time"))
        assert isinstance(result.index, pd.RangeIndex)

    def test_uppercase_columns(self):
        df = pd.DataFrame({
            "Open": [1.0], "High": [1.1], "Low": [0.9], "Close": [1.05], "Volume": [100]
        })
        assert len(self._call(df)) == 1

    def test_traded_volume_comes_before_the_number_of_ticks(self):
        frame = random_bars(50, 1)
        assert (self._call(frame.assign(real_volume=7.0))["Volume"] == 7.0).all()
        assert (self._call(frame.assign(real_volume=0.0))["Volume"] == 100.0).all()


def test_rows_of_the_library_have_a_textbook_direction_and_no_score(monkeypatch):
    frame = random_bars(120, 1)
    first, last = pd.to_datetime(frame["time"].iloc[[20, -1]], unit="s")
    span = {"start": first, "end": last}
    library = SimpleNamespace(
        get_max_min=lambda *_, **__: frame,
        find_triangles=lambda *_: {"pattern": "TRNG", "alt_name": "Descending", **span, "confidence": 0.9, "slope": 0.1},
        find_double_bottom=lambda *_: {"pattern": "DBOT", **span},
    )
    monkeypatch.setattr(patterns, "_load_stock_pattern_utils", lambda _: (library, None))
    rows, error = patterns._run_classic_engine("stock_pattern", "EURUSD", frame, None, {})

    assert error is None
    assert [(row["name"], row["direction"], row["status"]) for row in rows] == [
        ("Double Bottom", "bullish", "forming"), ("Descending Triangle", "bearish", "forming"),
    ]
    assert rows[1]["details"] == {"slope": 0.1} and "confidence" not in rows[1]
    assert (rows[1]["age_bars"], rows[1]["end_index"], rows[1]["hidden"]) == (0, 119, False)
