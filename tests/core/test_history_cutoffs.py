from datetime import datetime, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics
from mtdata.utils.bar_completion import _drop_incomplete_tail_frame

_READ = "mtdata.services.data_service.candles._mt5_copy_rates_from"


def _bar(opened, price):
    return {"time": opened, **dict.fromkeys(("open", "high", "low", "close"), price)}


def test_all_unfinished_tail_bars_are_removed():
    rows = pd.DataFrame({"time": [0.0, 60.0, 120.0, 180.0], "close": 1.0})
    result, trimmed = _drop_incomplete_tail_frame(rows, "M1", current_time_epoch=150.0)
    assert trimmed and result["time"].tolist() == [0.0, 60.0]


@pytest.mark.parametrize("include", [False, True])
def test_diagnostic_live_cutoff_counts_and_labels_forming_bar(include, monkeypatch):
    now = datetime(2026, 9, 5, 22, 2, 30, tzinfo=timezone.utc)
    rows = [_bar(now.replace(minute=m, second=0).timestamp(), float(m)) for m in range(3)]
    monkeypatch.setattr("mtdata.utils.mt5.broker_now_epoch", now.timestamp)
    monkeypatch.setattr("mtdata.services.data_service.candles.broker_now", lambda: now)
    monkeypatch.setattr("mtdata.services.data_service.candles.broker_now_epoch", now.timestamp)
    monkeypatch.setattr("mtdata.utils.bar_completion.broker_now_epoch", now.timestamp)
    with (
        patch.object(diagnostics, "broker_now", return_value=now),
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch(_READ, return_value=rows),
    ):
        result, error = diagnostics._fetch_diagnostic_bars("TEST", "M1", 2, include_incomplete=include)
    assert error is None
    assert result["close"].tolist() == ([1.0, 2.0] if include else [0.0, 1.0])
    assert result.attrs["forming_candle_status"] == ("included" if include else "excluded")


@pytest.mark.parametrize("timeframe,opened,closed", [
    ("H1", "2024-01-02T23:00Z", "2024-01-03T00:00Z"),
    ("D1", "2024-01-01T22:00Z", "2024-01-02T22:00Z"),
])
def test_calendar_labels_cover_the_final_close_but_not_the_next_open(monkeypatch, timeframe, opened, closed):
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.get_server_tz", lambda: ZoneInfo("Europe/Nicosia"))
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.time_offset_minutes", 0)
    rows = [_bar(pd.Timestamp(opened).timestamp(), 1.1), _bar(pd.Timestamp(closed).timestamp(), 9.9)]
    with (
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch(_READ, return_value=rows),
    ):
        frame, error = diagnostics._fetch_diagnostic_bars("TEST", timeframe, 2, as_of="2024-01-02")
        exact = (pd.Timestamp(closed) - pd.Timedelta(microseconds=1)).isoformat()
        _, early = diagnostics._fetch_diagnostic_bars("TEST", timeframe, 2, as_of=exact)
    assert error is None
    assert frame["close"].tolist() == [1.1]
    assert early["error_code"] == "insufficient_data"


def test_historical_partial_values_are_not_reconstructed():
    rows = [_bar(pd.Timestamp("2024-01-01T12:00Z").timestamp(), 1.1)]
    with (
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch(_READ, return_value=rows),
    ):
        _, error = diagnostics._fetch_diagnostic_bars("TEST", "H1", 2, as_of="2024-01-01T12:30Z", include_incomplete=True)
    assert error["error_code"] == "historical_partial_candle_unavailable"
