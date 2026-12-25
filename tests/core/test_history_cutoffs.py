from datetime import datetime, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics
from mtdata.core.causal import common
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


@pytest.mark.parametrize(
    ("timeframe", "opened", "closed"),
    [("H1", "2026-09-04T11:00Z", "2026-09-04T12:00Z"),
     ("D1", "2026-03-28T22:00Z", "2026-03-29T21:00Z"),
     ("MN1", "2026-02-28T22:00Z", "2026-03-31T21:00Z")],
)
@pytest.mark.parametrize("inside", [False, True])
def test_pair_history_uses_close_availability(timeframe, opened, closed, inside, monkeypatch):
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.get_server_tz", lambda: ZoneInfo("Europe/Nicosia"))
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.time_offset_minutes", 0)
    close_epoch = pd.Timestamp(closed).timestamp()
    anchor = datetime.fromtimestamp(close_epoch + (1800 if inside else 0), timezone.utc).isoformat()
    rows = [{"time": pd.Timestamp(opened).timestamp(), "close": 1.1}, {"time": close_epoch, "close": 9.9}]
    with (
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch.object(common, "_mt5_copy_rates_from", return_value=rows),
    ):
        result, error = common._fetch_series("TEST", common.TIMEFRAME_MAP[timeframe], 2, end=anchor, timeframe_key=timeframe)
    assert error is None
    assert result.tolist() == [1.1]
    assert result.attrs["latest_bar_complete"] is True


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
        patch.object(common, "_mt5_copy_rates_range", return_value=rows) as fetch,
    ):
        frame, error = diagnostics._fetch_diagnostic_bars("TEST", timeframe, 2, as_of="2024-01-02")
        series, pair_error = common._fetch_series(
            "TEST", common.TIMEFRAME_MAP[timeframe], 2, start="2024-01-02", end="2024-01-02", timeframe_key=timeframe,
        )
        exact = (pd.Timestamp(closed) - pd.Timedelta(microseconds=1)).isoformat()
        _, early = diagnostics._fetch_diagnostic_bars("TEST", timeframe, 2, as_of=exact)
    assert error is pair_error is None
    assert frame["close"].tolist() == series.tolist() == [1.1]
    assert all(dt.tzinfo is timezone.utc for dt in fetch.call_args.args[2:])
    assert early["error_code"] == "insufficient_data"


def test_historical_partial_values_are_not_reconstructed():
    rows = [_bar(pd.Timestamp("2024-01-01T12:00Z").timestamp(), 1.1)]
    with (
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch(_READ, return_value=rows),
    ):
        _, error = diagnostics._fetch_diagnostic_bars("TEST", "H1", 2, as_of="2024-01-01T12:30Z", include_incomplete=True)
    assert error["error_code"] == "historical_partial_candle_unavailable"
    with (
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch.object(common, "_mt5_copy_rates_from", return_value=rows),
    ):
        _, error = common._fetch_series("TEST", common.TIMEFRAME_MAP["H1"], 2, end="2024-01-01T12:30Z", timeframe_key="H1", include_incomplete=True)
    assert "include_incomplete=false" in error
