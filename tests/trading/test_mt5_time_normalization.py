from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import mtdata.utils.mt5 as mt5_mod


@pytest.mark.parametrize(("zone", "minutes", "expected"), [
    ("Europe/Nicosia", 0, {"broker_server_tz": "Europe/Nicosia", "timezone_note": "Europe/Nicosia"}),
    (None, 0, {"timezone_note": "Trading days and sessions follow UTC"}),
    (None, 120, {"session_utc_offset_seconds": 7200, "timezone_note": "UTC+2 h"}),
])
def test_description_of_a_terminal_in_utc_names_the_zone_of_its_sessions(monkeypatch, zone, minutes, expected) -> None:
    monkeypatch.setattr(mt5_mod.mt5_config, "server_tz_name", zone)
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", minutes)

    meta = mt5_mod.describe_mt5_time_normalization()

    assert (meta["raw_time_basis"], meta["time_basis"]) == ("mt5_utc_epoch", "utc")
    assert meta["time_normalization"] == "mt5_utc_native"
    note = expected.pop("timezone_note")
    assert note in meta["timezone_note"]
    assert expected.items() <= meta.items()


def test_normalize_times_in_struct_preserves_native_utc_epochs(monkeypatch) -> None:
    arr = np.array(
        [(1_768_478_400.0, 1_768_478_400_000.0), (0.0, 0.0)],
        dtype=[("time", float), ("time_msc", float)],
    )
    monkeypatch.setattr(mt5_mod.mt5_config, "server_tz_name", "Europe/Nicosia", raising=False)
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", 120, raising=False)

    result = mt5_mod._normalize_times_in_struct(arr)

    assert result is arr
    assert result.tolist() == arr.tolist()


def test_server_clock_struct_normalization_fails_closed(monkeypatch) -> None:
    rows = np.array([(1_768_478_400.0,)], dtype=[("time", float)])
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", 0, raising=False)
    monkeypatch.setattr(mt5_mod.mt5_config, "get_server_tz", lambda: None)
    monkeypatch.setattr(
        mt5_mod,
        "_server_epoch_to_utc",
        lambda value: (_ for _ in ()).throw(ValueError("bad server epoch")),
    )

    with pytest.raises(RuntimeError, match="cannot be returned safely"):
        mt5_mod._normalize_times_in_struct(
            rows,
            mode=mt5_mod._MT5_TIMESTAMP_MODE_SERVER,
        )


def test_server_clock_object_normalization_fails_closed(monkeypatch) -> None:
    tick = SimpleNamespace(time=1_768_478_400.0, bid=1.1)
    monkeypatch.setattr(
        mt5_mod,
        "_server_epoch_to_utc",
        lambda value: (_ for _ in ()).throw(ValueError("bad server epoch")),
    )

    with pytest.raises(RuntimeError, match="cannot be returned safely"):
        mt5_mod._normalize_object_times(
            tick,
            mode=mt5_mod._MT5_TIMESTAMP_MODE_SERVER,
        )


@pytest.mark.parametrize(
    ("zone_name", "local_time", "message"),
    [
        ("Europe/Athens", datetime(2026, 10, 25, 3, 30), "ambiguous"),
        ("Europe/Athens", datetime(2026, 3, 29, 3, 30), "nonexistent"),
        ("America/New_York", datetime(2026, 11, 1, 1, 30), "ambiguous"),
        ("America/New_York", datetime(2026, 3, 8, 2, 30), "nonexistent"),
    ],
)
def test_server_clock_scalar_rejects_dst_wall_time(
    monkeypatch,
    zone_name,
    local_time,
    message,
) -> None:
    raw_epoch = (local_time - datetime(1970, 1, 1)).total_seconds()
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(
        mt5_mod.mt5_config,
        "get_server_tz",
        lambda: ZoneInfo(zone_name),
    )

    with pytest.raises(ValueError, match=message):
        mt5_mod._server_epoch_to_utc(raw_epoch)


@pytest.mark.parametrize(
    "local_time",
    [datetime(2026, 10, 25, 3, 30), datetime(2026, 3, 29, 3, 30)],
)
def test_server_clock_struct_rejects_dst_wall_time(monkeypatch, local_time) -> None:
    raw_epoch = (local_time - datetime(1970, 1, 1)).total_seconds()
    rows = np.array([(raw_epoch,)], dtype=[("time", float)])
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(
        mt5_mod.mt5_config,
        "get_server_tz",
        lambda: ZoneInfo("Europe/Athens"),
    )

    with pytest.raises(RuntimeError, match="cannot be returned safely"):
        mt5_mod._normalize_times_in_struct(
            rows,
            mode=mt5_mod._MT5_TIMESTAMP_MODE_SERVER,
        )


@pytest.mark.parametrize("month, offset", [(1, 7200), (7, 10800)])
def test_server_clock_conversion_preserves_every_millisecond(monkeypatch, month, offset):
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(mt5_mod.mt5_config, "get_server_tz", lambda: ZoneInfo("Europe/Nicosia"))
    raw = int(datetime(2024, month, 1, tzinfo=timezone.utc).timestamp())
    ticks = np.zeros(1000, dtype=[("time", "i8"), ("time_msc", "i8")])
    ticks["time"] = raw
    ticks["time_msc"] = raw * 1000 + np.arange(1000)
    result = mt5_mod._normalize_times_in_struct(ticks, mode=mt5_mod._MT5_TIMESTAMP_MODE_SERVER)
    np.testing.assert_array_equal(result["time"], raw - offset)
    np.testing.assert_array_equal(result["time_msc"], (raw - offset) * 1000 + np.arange(1000))


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("step", [3600, 900])
def test_nicosia_fall_back_bars_are_ordered(monkeypatch, repeat, step):
    monkeypatch.setattr(mt5_mod.mt5_config, "time_offset_minutes", 0)
    monkeypatch.setattr(mt5_mod.mt5_config, "get_server_tz", lambda: ZoneInfo("Europe/Nicosia"))
    fold = int(datetime(2026, 10, 25, 3, tzinfo=timezone.utc).timestamp())
    hour = list(range(fold, fold + 3600, step))
    times = [fold - step] + hour * (2 if repeat else 1) + [fold + 3600]
    rows = np.array([(t, 100.) for t in times], dtype=[("time", int), ("close", float)])
    result = mt5_mod._normalize_times_in_struct(rows, mode=mt5_mod._MT5_TIMESTAMP_MODE_SERVER)
    assert (np.diff(result["time"]) > 0).all()
    assert result["time"][1] == fold - (10800 if repeat else 7200)
