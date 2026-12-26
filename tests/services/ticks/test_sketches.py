"""Fewer ticks: the shape of every column, or longer periods."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ticks(broker):
    seconds = np.arange(-600.0, 1.0)
    bids = 1.1 + np.random.default_rng(3).normal(0, 1e-5, len(seconds)).cumsum()
    volume = np.where(seconds == -200, 50.0, 0.0)
    flags = broker.TICK_FLAG_BID | broker.TICK_FLAG_ASK | np.where(seconds == -200, broker.TICK_FLAG_BUY, 0)
    broker.tape("EURUSD", seconds, bids, last=np.where(volume > 0, 1.1, 0.0), volume_real=volume, flags=flags)
    return broker


@pytest.mark.parametrize("method", ["lttb", "rdp", "pla", "apca"])
@pytest.mark.parametrize("points", [20, 50, 100])
def test_as_many_ticks_as_asked_for(ticks, method, points):
    answer = ticks.ticks(limit=600, simplify={"method": method, "points": points}, detail="standard")
    rows = answer["data"]
    assert len(rows) == points and [row["time"] for row in rows] == sorted({row["time"] for row in rows})
    assert rows[0]["time"] == ticks.ticks(limit=600)["data"][0]["time"] and rows[-1]["time"].startswith("2026-03-18T12:00:00")
    if method in ("lttb", "rdp"):
        assert max(row["volume_real"] or 0 for row in rows) == 50  # The one trade is not lost.
    found = answer["simplify"]
    assert (found["method"], found["points"], found["returned_rows"], found["original_rows"]) == (method, points, points, 600)
    assert found["columns"][:2] == ["bid", "ask"] and not {"target_points", "per_column_target"} & set(found)


@pytest.mark.parametrize("simplify", [{"mode": "select"}, {"mode": "approximate"}])
@pytest.mark.parametrize("detail", ["compact", "standard"])
def test_ticks_that_need_no_shortening_say_so(ticks, simplify, detail):
    answer = ticks.ticks(limit=100, simplify=simplify, detail=detail)
    assert len(answer["data"]) == 100 and answer["simplified"] is False
    assert answer["simplify_note"].startswith("All 100 rows are shown, because simplify keeps up to 200.")
    assert "simplify_note" not in ticks.ticks(limit=100, detail=detail)


def test_ratio_and_distance_work_for_ticks_as_well(ticks):
    """A distance was followed by a cut to 200 rows, which nobody had asked for."""
    assert len(ticks.ticks(limit=600, simplify={"ratio": 0.1})["data"]) == 60
    close, far = (
        len(ticks.ticks(limit=600, simplify={"method": "rdp", "epsilon": epsilon})["data"]) for epsilon in (1e-7, 5e-5)
    )
    assert close > 500 and 2 < far < 100


def test_merged_ticks_begin_with_the_minute(ticks):
    answer = ticks.ticks(limit=600, simplify={"mode": "resample", "bucket_seconds": 60}, detail="standard")
    rows = answer["data"]
    assert [row["time"] for row in rows[:2]] == ["2026-03-18T11:50:00.000Z", "2026-03-18T11:51:00.000Z"] and len(rows) == 11
    assert sum(row["volume_real"] for row in rows) == 50  # It was the volume of the last tick of a minute, so 0.
    assert answer["simplify"]["bucket_seconds"] == 60


@pytest.mark.parametrize("simplify", [{"mode": "resample", "bucket_seconds": 60}, {"mode": "approximate", "points": 9}])
def test_merged_ticks_have_one_time_and_real_flags(ticks, simplify):
    """time_epoch was the mean of all merged ticks or that of the last one, and flags such as 2 and 6 became 4.3."""
    answer = ticks.ticks(limit=600, simplify=simplify, detail="full")
    for row in answer["data"]:
        assert row["time_epoch"] == pd.Timestamp(row["time"]).timestamp()
        assert row["flags"] in (6, 6 | ticks.TICK_FLAG_BUY)
    assert not {"time_epoch", "flags"} & set(answer["simplify"].get("segment_mean_columns", ()))


def test_approximate_ticks_and_modes_for_candles_only(ticks):
    answer = ticks.ticks(limit=600, simplify={"mode": "approximate", "points": 30})
    assert len(answer["data"]) == 30 and answer["simplify"]["mode"] == "approximate"
    refused = ticks.ticks(limit=600, simplify="encode")
    assert refused["error"] == "simplify: mode=encode works with candles only. Ticks take select, approximate or resample."
