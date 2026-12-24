"""America/New_York+7, the clock of most forex brokers, works like any other timezone."""

import copy
import pickle
import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mtdata.bootstrap.settings import (
    InvalidTimezoneConfiguration,
    MT5Config,
    load_timezone,
)

NEW_YORK = ZoneInfo("America/New_York")
SEVEN_HOURS = timedelta(hours=7)


def test_it_is_seven_hours_ahead_of_new_york_at_any_time():
    zone, moments = load_timezone("America/New_York+7"), random.Random(0)
    for _ in range(20_000):
        moment = datetime.fromtimestamp(moments.randrange(1_170_000_000, 2_110_000_000), timezone.utc)
        assert moment.astimezone(zone).utcoffset() == moment.astimezone(NEW_YORK).utcoffset() + SEVEN_HOURS


def test_pandas_puts_every_midnight_at_17_00_in_new_york():
    midnights = pd.date_range("2007-04-01", "2036-12-31", freq="D").tz_localize(load_timezone("America/New_York+7"))
    evenings = midnights.tz_convert(NEW_YORK)
    assert set(evenings.hour) == {17}
    assert set(evenings.minute) == {0}


def test_times_in_it_can_be_copied_and_sent_to_another_process():
    index = pd.date_range("2026-12-24", periods=2, tz=load_timezone("America/New_York+7"))
    for repeat in (copy.deepcopy, lambda value: pickle.loads(pickle.dumps(value))):
        assert list(repeat(index)) == list(index)
        assert repeat(index).tz is index.tz
        assert repeat({"at": index[0].to_pydatetime()})["at"].utcoffset() == timedelta(hours=2)


@pytest.mark.parametrize("name", ["America/New_York+7", " america/new_york+7 "])
def test_the_setting_follows_the_american_clock_changes(monkeypatch, name):
    offsets = {}
    for zone in (name, "Europe/Athens"):
        monkeypatch.setenv("MT5_SERVER_TZ", zone)
        config = MT5Config()
        offsets[config.server_tz_name] = [
            config.get_time_offset_seconds(datetime.fromisoformat(day)) / 3600
            for day in ("2026-02-10", "2026-03-10", "2026-06-10", "2026-10-28", "2026-12-10")
        ]
    assert offsets == {"America/New_York+7": [2, 3, 3, 3, 2], "Europe/Athens": [2, 2, 3, 2, 2]}


def test_an_unknown_broker_zone_is_refused_with_the_usual_one(monkeypatch):
    monkeypatch.setenv("MT5_SERVER_TZ", "America/New_York+8")
    with pytest.raises(InvalidTimezoneConfiguration, match=r"America/New_York\+7"):
        MT5Config()
