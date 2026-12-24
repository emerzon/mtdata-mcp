"""How many bars have closed by a moment. Broker days have 23 or 25 hours when the clocks change."""

import numpy as np
import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.utils import bar_completion
from mtdata.utils.bar_completion import closed_bar_count
from mtdata.utils.time import (
    bar_close_epoch,
    next_timeframe_bar_close_epoch,
    timeframe_bar_open_epoch,
)
from tests._terminal import DAY, utc


@pytest.mark.parametrize("timeframe", ["M15", "H1", "H4", "D1", "W1", "MN1"])
@pytest.mark.parametrize("around", ["2026-03-08 07:00", "2026-11-01 06:00", "2026-12-22 13:20"])
def test_the_count_agrees_with_the_end_of_every_bar(monkeypatch, timeframe, around):
    monkeypatch.setattr(mt5_config, "server_tz_name", "America/New_York+7")
    opens = [timeframe_bar_open_epoch(utc(around) - 3 * DAY, timeframe)]
    while len(opens) < 150 and opens[-1] < utc(around) + 90 * DAY:
        opens.append(next_timeframe_bar_close_epoch(opens[-1], timeframe))
    ends = np.array([bar_close_epoch(opened, timeframe) for opened in opens])

    for cutoff in (*ends[:20], *(ends[:20] - 1), *(ends[:20] + 1), 0.0, 1e11):
        assert closed_bar_count(opens, timeframe, cutoff) == (ends <= cutoff).sum()


def test_only_a_few_bars_are_looked_at(monkeypatch):
    looked_at = []
    monkeypatch.setattr(
        bar_completion, "bar_close_epoch", lambda opened, timeframe: looked_at.append(opened) or opened + 60,
    )
    assert closed_bar_count(np.arange(100_000) * 60.0, "M1", 99_990 * 60.0) == 99_990
    assert len(looked_at) < 20
