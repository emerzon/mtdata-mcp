"""On a weekend or holiday, the next bar is the first one after it, also if the market had closed early."""

import numpy as np
import pytest

from mtdata.analytics.trade_plan import Outlook
from mtdata.core.forecast import (
    forecast_barrier_prob,
    forecast_generate,
    forecast_volatility_estimate,
)
from mtdata.services.data_service import fetch_history_frame
from tests._terminal import utc
from tests.services.candles._market import CODES, Market

INDEX = {"symbol": "US500", "timeframe": "H1"}


def _open_market(monkeypatch, now, last="2026-12-24 21:00"):
    """An index that moves ten times as far over a weekend as in an hour, and rests from its last bar before Christmas on."""
    market = Market(now).install(monkeypatch, server_tz="America/New_York+7")
    for timeframe, usual in (("H1", 0.001), ("M5", 0.0003)):
        rows = market.load("US500", timeframe, 90)
        weekend = np.diff(rows["time"], prepend=0) > 1.5 * 86_400
        rows["close"] = 7300 * np.exp(np.cumsum(np.where(weekend, 0.01, usual) * np.resize([1, -1], len(rows))))
        rows["open"] = np.append(rows["close"][:1], rows["close"][:-1])
        rows["high"], rows["low"] = np.maximum(rows["open"], rows["close"]), np.minimum(rows["open"], rows["close"])
        rests = (rows["time"] >= market.raw(utc(last)) + 3_600) & (rows["time"] < market.raw(utc("2026-12-27 12:00")))
        market.bars["US500", CODES[timeframe]] = rows[~rests]
    if now < "2026-12-27 23:00":
        market.symbols["US500"].last_quote = utc(last) + 840


def _range(**when):
    row, = forecast_generate(**INDEX, horizon=1, method="naive", json=True, **when)["forecast"]
    return np.log(row["upper_price"] / row["lower_price"])


def _volatility(method="adaptive", **when):
    answer = forecast_volatility_estimate(**INDEX, horizon=1, method=method, json=True, **when)
    assert answer["forecast_window"]["start"] == "2026-12-27T23:00Z"
    return answer["volatility_horizon_pct"]


def _from_short_bars(**when):
    return _volatility("har_rv", **when)


def _odds(**when):
    """How often the price moves by half a percent within a bar."""
    barrier = {"unit": "pct", "take_profit": 0.5, "stop_loss": 0.5}
    return 1 - forecast_barrier_prob(**INDEX, horizon=1, barrier=barrier, json=True, **when)["prob_no_hit"]


def _plan(as_of=None):
    """How far a trade idea expects the price to move."""
    return Outlook.from_bars(fetch_history_frame(**INDEX, count=2_000, as_of=as_of), "US500", "H1", 1).typical_move


@pytest.mark.parametrize("size", [_range, _volatility, _from_short_bars, _odds, _plan])
def test_all_tools_expect_the_gap_after_a_holiday(monkeypatch, size):
    """On Christmas Eve, indices close at 13:15 in New York. The next bar seemed to be that of 14:00, which never came."""
    _open_market(monkeypatch, "2026-12-25 14:00")
    usual = size()
    _open_market(monkeypatch, "2026-12-25 14:00", last="2026-12-24 18:00")
    assert size() == pytest.approx(usual, rel=0.1)
    _open_market(monkeypatch, "2026-12-29 14:00", last="2026-12-24 18:00")
    assert size(as_of="2026-12-25T14:00Z") == pytest.approx(usual, rel=0.1)


@pytest.mark.parametrize("size", [_range, _volatility, _from_short_bars, _odds, _plan])
def test_hours_that_have_passed_do_not_come_any_more(monkeypatch, size):
    """Forex opens an hour before the index on Sunday. In that hour, the next bar was again that of 14:00 on Christmas Eve."""
    _open_market(monkeypatch, "2026-12-27 22:30")
    usual = size()
    _open_market(monkeypatch, "2026-12-27 22:30", last="2026-12-24 18:00")
    assert size() == pytest.approx(usual, rel=0.1)


def test_the_gap_belongs_to_the_first_long_bar_until_that_is_over(monkeypatch):
    """The short bars reach into it then, and the first of them seemed to follow the last one of these."""
    _open_market(monkeypatch, "2026-12-25 14:00")
    before = _from_short_bars()
    _open_market(monkeypatch, "2026-12-27 23:40")
    assert _from_short_bars() == pytest.approx(before, rel=0.1)
