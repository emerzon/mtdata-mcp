"""Which bars the level tools load for a time window, and which price they compare the levels with."""

import numpy as np
import pandas as pd
import pytest

from mtdata.core.pivot import confluence_levels, support_resistance_levels
from mtdata.utils.time import format_epoch_utc

from ._terminal import HOUR, Terminal


@pytest.fixture
def falling(mt5_module, monkeypatch):
    """A price that fell from 2000 to 1000 in 100 days, with a wave of two days."""
    days = np.arange(9_600) / 96
    return Terminal(2_000 - 10 * days + 12 * np.sin(np.pi * days), step=900).plug_in(mt5_module, monkeypatch)


def _days_ago(terminal, days):
    return str(format_epoch_utc(terminal.path["time"].iloc[-1] - days * 24 * HOUR))


@pytest.mark.parametrize("timeframe", ["H1", "auto"])
def test_window_with_only_a_start_ends_now(falling, timeframe):
    levels = support_resistance_levels.__wrapped__(
        "BTCUSD", timeframe=timeframe, lookback=100, start=_days_ago(falling, 60), max_distance_pct=None,
    )
    assert levels["current_price"] == pytest.approx(falling.bid, abs=0.02)
    assert all(row["value"] < falling.bid for row in levels["supports"])
    combined = confluence_levels.__wrapped__(
        "BTCUSD", sr_timeframe=timeframe, lookback=100, start=_days_ago(falling, 60),
    )
    assert combined["reference_price"] == pytest.approx(falling.bid, abs=0.02)


def test_window_with_an_end_uses_the_last_close_before_it(falling):
    result = support_resistance_levels.__wrapped__("BTCUSD", start=_days_ago(falling, 60), end=_days_ago(falling, 30))
    bars = falling.timeframe("H1")
    before = bars[bars["time"] + HOUR <= falling.path["time"].iloc[-1] - 30 * 24 * HOUR]
    assert result["current_price"] == pytest.approx(before["close"].iloc[-1], abs=0.01)
    assert result["current_price_source"] == "last_completed_bar_close"


@pytest.mark.parametrize("tool", [support_resistance_levels, confluence_levels])
@pytest.mark.parametrize("end_days_ago", [None, 1])
def test_long_window_loads_no_more_bars_than_the_lookback(falling, tool, end_days_ago):
    timeframe = {"timeframe": "auto"} if tool is support_resistance_levels else {}
    end = None if end_days_ago is None else _days_ago(falling, end_days_ago)
    result = tool.__wrapped__("BTCUSD", lookback=50, start=_days_ago(falling, 99), end=end, **timeframe)
    assert result["success"] is True
    assert max(count for kind, _timeframe, count in falling.requests if kind == "bars") <= 52


def test_start_leaves_out_older_bars(falling):
    start = _days_ago(falling, 5)
    result = support_resistance_levels.__wrapped__("BTCUSD", lookback=500, start=start)
    first = pd.Timestamp(result["scan_window"]["start"]) - pd.Timestamp(start)
    assert pd.Timedelta(0) <= first < pd.Timedelta(hours=1)
