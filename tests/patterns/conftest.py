"""Fixtures of the pattern tests."""

from __future__ import annotations

import pandas as pd
import pytest

from mtdata.core import patterns as core_patterns
from mtdata.core import patterns_use_cases
from mtdata.core.patterns_requests import PatternsDetectRequest
from tests.patterns._market import Market


@pytest.fixture
def ask(monkeypatch):
    """Ask the tool about ``{timeframe: bars}``; a text in place of bars is the error of the broker.

    It searches all of them unless a ``lookback`` is given. ``freshness`` is what the answer says about the age of the
    bars. The real one depends on the day of the test.
    """

    def _ask(frames, freshness=None, **request):
        def load(symbol, timeframe, count, start=None, end=None):
            frame = frames[timeframe]
            if isinstance(frame, str):
                raise RuntimeError(frame)
            if end is not None:
                frame = frame[frame["time"] < pd.to_datetime(end, utc=True).timestamp()]
            if start is not None:
                return frame[frame["time"] >= pd.to_datetime(start, utc=True).timestamp()].reset_index(drop=True)
            return frame.iloc[-count:].reset_index(drop=True)

        monkeypatch.setattr(core_patterns, "ensure_mt5_connection_or_raise", lambda: None)
        monkeypatch.setattr(patterns_use_cases, "fetch_history_frame", load)
        monkeypatch.setattr(patterns_use_cases, "completed_bar_freshness_fields", lambda *_: dict(freshness or {}))
        longest = max((len(frame) for frame in frames.values() if not isinstance(frame, str)), default=None)
        request = PatternsDetectRequest(symbol="EURUSD", **{"lookback": longest, **request})
        return core_patterns.patterns_detect(request=request, __cli_raw=True)

    return _ask


@pytest.fixture
def market(monkeypatch):
    """Open a made-up market at a moment, with the bars of some timeframes for so many days, such as ("H1", 60)."""

    def open_market(*args, **kwargs) -> Market:
        return Market(*args, **kwargs).install(monkeypatch, server_tz="America/New_York+7")

    return open_market
