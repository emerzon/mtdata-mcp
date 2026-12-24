"""Fixtures of the pattern tests."""

from __future__ import annotations

import pandas as pd
import pytest

from mtdata.core import patterns as core_patterns
from mtdata.core.patterns_requests import PatternsDetectRequest


@pytest.fixture
def ask(monkeypatch):
    """Ask the tool about ``{timeframe: bars}``; a text in place of bars is the error of the broker.

    ``freshness`` is what the answer says about the age of the bars. The real one depends on the day of the test.
    """

    def _ask(frames, freshness=None, **request):
        def fetch(symbol, timeframe, limit, denoise, **_):
            frame = frames[timeframe]
            return (None, {"error": frame}) if isinstance(frame, str) else (frame, None)

        def load(symbol, timeframe, count, end=None):
            frame = frames[timeframe]
            if isinstance(frame, str):
                raise RuntimeError(frame)
            if end is not None:
                frame = frame[frame["time"] < pd.Timestamp(end, tz="UTC").timestamp()]
            return frame.iloc[-count:].reset_index(drop=True)

        monkeypatch.setattr(core_patterns, "ensure_mt5_connection_or_raise", lambda: None)
        monkeypatch.setattr(core_patterns, "_fetch_pattern_data", fetch)
        monkeypatch.setattr("mtdata.services.data_service.candles.fetch_history_frame", load)
        monkeypatch.setattr(core_patterns, "completed_bar_freshness_fields", lambda *_, **__: dict(freshness or {}))
        request = PatternsDetectRequest(symbol="EURUSD", **request)
        return core_patterns.patterns_detect(request=request, __cli_raw=True)

    return _ask
