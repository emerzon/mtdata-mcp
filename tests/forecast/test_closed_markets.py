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


def _range(**when):
    row, = forecast_generate(**INDEX, horizon=1, method="naive", json=True, **when)["forecast"]
    return np.log(row["upper_price"] / row["lower_price"])


def _volatility(**when):
    answer = forecast_volatility_estimate(**INDEX, horizon=1, json=True, **when)
    assert answer["forecast_window"]["start"] == "2026-12-27T23:00Z"
    return answer["volatility_horizon_pct"]


def _odds(**when):
    """How often the price moves by half a percent within a bar."""
    barrier = {"unit": "pct", "take_profit": 0.5, "stop_loss": 0.5}
    return 1 - forecast_barrier_prob(**INDEX, horizon=1, barrier=barrier, json=True, **when)["prob_no_hit"]


def _plan(as_of=None):
    """How far a trade idea expects the price to move."""
    return Outlook.from_bars(fetch_history_frame(**INDEX, count=2_000, as_of=as_of), "US500", "H1", 1).typical_move


@pytest.mark.parametrize("size", [_range, _volatility, _odds, _plan])
def test_all_tools_expect_the_gap_after_a_holiday(monkeypatch, size):
    """On Christmas Eve, indices and gold close at 13:15 in New York. The next bar seemed to be that of 14:00, which never came."""
    found = {}
    for closed, asked in (("18:00", {}), ("18:00", {"as_of": "2026-12-25T14:00Z"}), ("21:00", {})):
        market = Market("2026-12-25 14:00" if not asked else "2026-12-29 14:00").install(monkeypatch, server_tz="America/New_York+7")
        rows = market.load("US500", "H1", 90)
        # Over a weekend, the price moves ten times as far as in an hour.
        moves = np.where(np.diff(rows["time"], prepend=0) > 1.5 * 86_400, 0.01, 0.001) * np.resize([1, -1], len(rows))
        rows["close"] = 7300 * np.exp(np.cumsum(moves))
        rows["open"] = np.append(rows["close"][:1], rows["close"][:-1])
        rows["high"], rows["low"] = np.maximum(rows["open"], rows["close"]), np.minimum(rows["open"], rows["close"])
        eve = (rows["time"] > market.raw(utc(f"2026-12-24 {closed}"))) & (rows["time"] < market.raw(utc("2026-12-27 12:00")))
        market.bars["US500", CODES["H1"]] = rows[~eve]
        if not asked:
            market.symbols["US500"].last_quote = utc(f"2026-12-24 {closed}") + 840
        found[closed, bool(asked)] = size(**asked)
    early, usual = found["18:00", False], found["21:00", False]
    assert early == pytest.approx(usual, rel=0.1) == pytest.approx(found["18:00", True], rel=0.1)
