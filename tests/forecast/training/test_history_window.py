"""Which bars a forecast and a training learn from, with the real loader and a made-up broker."""

from functools import partial

import pandas as pd
import pytest

from mtdata.forecast import forecast_engine
from mtdata.services.data_service import candles, fetch_history_frame
from tests.analytics.strategies._broker import (
    HOUR,
    MONDAY,
    Broker,
    bars_from,
    random_walk,
)

pytestmark = pytest.mark.usefixtures("quick_training")

BARS = bars_from(random_walk(1400))


def at(hours):
    return pd.Timestamp(MONDAY + HOUR * hours, unit="s").isoformat() + "Z"


@pytest.fixture
def broker(tools, monkeypatch):
    class CountingBroker(Broker):
        """Remembers how many bars it had to send at most."""

        most = 0

        def _rows(self, bars):
            self.most = max(self.most, len(bars))
            return bars.to_records(index=False)

    broker = CountingBroker(BARS)
    monkeypatch.setattr(forecast_engine, "_fetch_history", partial(fetch_history_frame, gateway=broker))
    return broker


@pytest.mark.parametrize("window, first, last", [
    ({}, 400, 1399),
    ({"lookback": 50}, 1350, 1399),
    ({"end": at(240), "lookback": 50}, 190, 239),
    # A start alone means everything since then, so the forecast starts now and not in the past.
    ({"start": at(100)}, 100, 1399),
    ({"start": at(100), "lookback": 50}, 1350, 1399),
    ({"start": at(1380), "lookback": 50}, 1380, 1399),
    ({"start": at(100), "end": at(240)}, 100, 239),
    ({"start": at(100), "end": at(240), "lookback": 50}, 190, 239),
])
def test_window_selects_the_newest_bars_that_it_allows(tools, broker, window, first, last):
    answer = tools.generate(method="made_up", detail="full", model_cache="reuse", **window)
    seen = answer["diagnostics"]
    assert (seen["history_start_epoch"], seen["history_end_epoch"]) == (MONDAY + first * HOUR, MONDAY + last * HOUR)
    assert pd.Timestamp(answer["forecast"][0]["time"]) == pd.Timestamp(at(last + 1))
    trained = tools.wait(task_id=tools.train(method="made_up", **window)["task_id"])
    # The same bars, therefore the same model.
    assert trained["model_id"] == answer["model_info"]["model_id"]


def test_forecast_from_a_start_until_now_is_a_live_one(tools, broker):
    live, since, past = (
        tools.generate(method="made_up", detail="full", **window)
        for window in ({}, {"start": at(100)}, {"start": at(100), "end": at(1400)})
    )
    # It says how old the latest price is, which would mean nothing in a forecast of the past.
    assert set(since) == set(live)
    assert set(live) - set(past)
    assert [answer["bar_state_reference"] for answer in (live, since, past)] == [
        "retrieval_time", "retrieval_time", "historical_cutoff",
    ]


def test_more_bars_than_the_limit_are_refused_without_asking_the_terminal_for_them(tools, broker, monkeypatch):
    monkeypatch.setattr(candles, "MAX_HISTORY_BARS", 200)
    for tool in (tools.generate, tools.train):
        assert "The period has more than 200 bars" in tool(method="made_up", start=at(100), end=at(380))["error"]
    assert broker.most <= 202
    # Four weeks of bars are loaded for a range, and if less than one week shows the hours of the market.
    assert tools.generate(method="made_up", start=at(100), lookback=180, ci_alpha=0)["success"]
    assert broker.most <= 202
