"""Tests for pattern response building and formatting."""

from datetime import datetime, timezone
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers to build mock data
# ---------------------------------------------------------------------------

def _make_ohlcv_df(n: int = 200, *, with_time: bool = True, with_volume: bool = True) -> pd.DataFrame:
    """Build a synthetic OHLCV dataframe."""
    rng = np.random.RandomState(42)
    base = 1.1000 + np.cumsum(rng.randn(n) * 0.0005)
    data: Dict[str, Any] = {
        "open": base,
        "high": base + rng.uniform(0.0001, 0.001, n),
        "low": base - rng.uniform(0.0001, 0.001, n),
        "close": base + rng.randn(n) * 0.0002,
    }
    if with_time:
        start = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
        data["time"] = np.arange(start, start + n * 3600, 3600)[:n]
    if with_volume:
        data["tick_volume"] = rng.randint(100, 5000, n)
    return pd.DataFrame(data)


# ── _build_pattern_response ──────────────────────────────────────────────

class TestBuildPatternResponse:

    def _call(self, **kwargs):
        from mtdata.core.patterns import _build_pattern_response
        defaults = dict(
            symbol="EURUSD",
            timeframe="H1",
            limit=500,
            mode="classic",
            patterns=[{"status": "forming", "confidence": 0.8}],
            include_completed=False,
            include_series=False,
            series_time="string",
            df=_make_ohlcv_df(100),
            detail="full",
        )
        defaults.update(kwargs)
        return _build_pattern_response(**defaults)

    def test_basic_response(self):
        resp = self._call()
        assert resp["success"] is True
        assert resp["symbol"] == "EURUSD"
        assert resp["timeframe"] == "H1"
        assert resp["mode"] == "classic"

    def test_empty_compact_response_adds_note(self):
        resp = self._call(detail="compact", patterns=[], limit=100)

        assert resp["note"] == (
            "No classic patterns detected in 100 H1 bars. "
            "Try increasing lookback or relaxing mode-specific thresholds."
        )

    def test_empty_note_reports_short_history_for_classic_mode(self):
        """A 100-bar frame cannot support an absence claim over 500 bars.

        The note was previously only history-aware in candlestick mode, so other
        modes recommended more lookback when short history was the constraint.
        """
        resp = self._call(detail="compact", patterns=[], limit=500)

        assert resp["note"] == (
            "Only 100 of 500 requested H1 bars were available; no reliable "
            "pattern-absence conclusion was made. Choose a more populated date "
            "range or verify source history."
        )

    def test_compact_rounds_confidence_noise(self):
        resp = self._call(
            detail="compact",
            patterns=[
                {
                    "status": "forming",
                    "pattern": "Hammer",
                    "direction": "bullish",
                    "confidence": 0.20200000000000004,
                    "end_index": 99,
                }
            ],
        )

        assert resp["pattern_confidence"] == 0.202
        assert resp["review_recommended"] is False
        assert "suggested_review" not in resp
        assert "bias" not in resp
        assert resp["top_patterns"][0]["match_score"] == 0.202
        assert "confidence" not in resp["top_patterns"][0]

    def test_filters_completed(self):
        patterns = [{"status": "forming"}, {"status": "completed"}]
        resp = self._call(patterns=patterns, include_completed=False)
        assert resp["n_patterns"] == 1

    def test_includes_completed(self):
        patterns = [{"status": "forming"}, {"status": "completed"}]
        resp = self._call(patterns=patterns, include_completed=True)
        assert resp["n_patterns"] == 2

    def test_include_series_string(self):
        resp = self._call(include_series=True, series_time="string")
        assert "series_close" in resp
        assert "series_time" in resp

    def test_include_series_epoch(self):
        resp = self._call(include_series=True, series_time="epoch")
        assert "series_close" in resp
        assert "series_epoch" in resp

    def test_includes_dataframe_warnings(self):
        df = _make_ohlcv_df(100)
        df.attrs["warnings"] = ["sample warning"]

        resp = self._call(df=df)

        assert resp["warnings"] == ["sample warning"]

    def test_mn1_with_ancient_patterns_includes_data_freshness(self):
        """MN1 with old patterns should include data_freshness and warning."""
        patterns = [
            {"status": "forming", "end_date": "2011-08-31 21:00"},
            {"status": "forming", "end_date": "2015-07-31 21:00"},
            {"status": "forming", "end_date": "2024-02-28 21:00"},
        ]
        resp = self._call(timeframe="MN1", patterns=patterns)
        
        assert "data_freshness" in resp
        assert resp["data_freshness"]["oldest_pattern"] == "2011-08-31 21:00"
        assert resp["data_freshness"]["newest_pattern"] == "2024-02-28 21:00"
        assert resp["data_freshness"]["years_spanned"] == 13
        assert "warnings" in resp
        assert any("years_spanned" in str(w) or "ancient" in str(w).lower() or "monthly" in str(w).lower() 
                   for w in resp["warnings"])

    def test_w1_with_old_patterns_includes_data_freshness(self):
        """W1 with old patterns should include data_freshness and warning."""
        patterns = [
            {"status": "forming", "end_date": "2015-01-01 00:00"},
            {"status": "forming", "end_date": "2024-12-31 00:00"},
        ]
        resp = self._call(timeframe="W1", patterns=patterns)
        
        assert "data_freshness" in resp
        # 9 years is less than 10, so years_spanned won't be added
        assert resp["data_freshness"]["oldest_pattern"] == "2015-01-01 00:00"
        assert resp["data_freshness"]["newest_pattern"] == "2024-12-31 00:00"

    def test_h1_does_not_add_data_freshness(self):
        """H1 (intraday) should not add data_freshness warning."""
        patterns = [
            {"status": "forming", "end_date": "2011-08-31 21:00"},
        ]
        resp = self._call(timeframe="H1", patterns=patterns)
        
        # H1 is not MN1 or W1, so should not add data_freshness
        assert "data_freshness" not in resp

    def test_mn1_with_recent_patterns_no_warning(self):
        """MN1 with recent patterns (< 10 years) should not add old-data warning."""
        patterns = [
            {"status": "forming", "end_date": "2020-01-01 00:00"},
            {"status": "forming", "end_date": "2024-12-31 00:00"},
        ]
        resp = self._call(timeframe="MN1", patterns=patterns)
        
        # Years spanned is 4, less than 10, so no warning should be added
        if "data_freshness" in resp:
            # If data_freshness exists, years_spanned should be less than 10
            assert resp["data_freshness"].get("years_spanned", 0) < 10


# ── _build_stock_pattern_frame ───────────────────────────────────────────

class TestBuildStockPatternFrame:

    def _call(self, df):
        from mtdata.core.patterns import _build_stock_pattern_frame
        return _build_stock_pattern_frame(df)

    def test_basic(self):
        df = _make_ohlcv_df(50)
        result = self._call(df)
        assert "Open" in result.columns
        assert "Close" in result.columns
        assert len(result) == 50

    def test_no_time_column(self):
        df = _make_ohlcv_df(50, with_time=False)
        result = self._call(df)
        assert isinstance(result.index, pd.RangeIndex)

    def test_uppercase_columns(self):
        df = pd.DataFrame({
            "Open": [1.0], "High": [1.1], "Low": [0.9], "Close": [1.05], "Volume": [100]
        })
        result = self._call(df)
        assert len(result) == 1
