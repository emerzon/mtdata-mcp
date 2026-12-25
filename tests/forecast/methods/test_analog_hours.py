"""analog compares moves with what is usual at their hour, so a night is no wild move."""

import numpy as np
import pandas as pd
import pytest

from tests.forecast.methods._bars import DAY, HOUR, MONDAY

BARS_A_DAY = 78  # of five minutes, from 14:30 to 21:00


def _stock(bars_today: int, last_gap: float = 0.04) -> pd.DataFrame:
    """Sixty days of a stock that moves by 0.1% per bar and by 2% over night, and the first bars of the next day."""
    rng = np.random.default_rng(8)
    days = [day for day in range(-90, 1) if (day % 7) < 5][-61:]
    times = np.concatenate([MONDAY + day * DAY + 14.5 * HOUR + 300 * np.arange(BARS_A_DAY) for day in days])
    moves = rng.normal(0, 0.001, len(times))
    opens = np.arange(0, len(times), BARS_A_DAY)
    moves[opens] = rng.normal(0, 0.02, len(opens))
    moves[opens[-1]] = last_gap
    count = opens[-1] + bars_today
    closes = 300 * np.exp(np.cumsum(moves[:count]))
    return pd.DataFrame({"time": times[:count], "open": closes, "high": closes, "low": closes, "close": closes})


def _widths(answer) -> np.ndarray:
    return np.array([np.log(row["upper_price"] / row["lower_price"]) for row in answer["forecast"]])


@pytest.mark.parametrize("quantity", ["price", "return"])
def test_a_gap_over_night_does_not_widen_the_range_of_the_day(ask, quantity):
    settings = {"timeframe": "M5", "horizon": 12, "quantity": quantity}
    after_the_gap, later = (ask(_stock(bars), method="analog", **settings) for bars in (10, 60))
    assert after_the_gap["interval_method"] == "method"
    usual = 2 * 1.645 * 0.001 * np.sqrt(np.arange(1, 13))
    # Among the latest 32 moves, the gap decided their size. The range was seven times as wide until it had left them.
    for answer in (after_the_gap, later):
        np.testing.assert_allclose(_widths(answer), usual, rtol=0.35)


def test_a_range_that_reaches_over_the_night_widens_there(ask):
    widths = _widths(ask(_stock(72), method="analog", timeframe="M5", horizon=12))
    # Six bars are left of this day.
    assert widths[5] < 0.015 and widths[6] > 0.04


@pytest.mark.parametrize("column, target", [("close", {}), ("tick_volume", {"target_spec": {"column": "tick_volume"}})])
def test_matches_show_what_the_values_really_did(ask, column, target):
    bars = _stock(40)
    # Every day begins busy, so volume is compared without its usual hours.
    volume = np.random.default_rng(4).integers(80, 120, len(bars)) * np.where(np.arange(len(bars)) % BARS_A_DAY < 12, 9, 1)
    answer = ask(bars.assign(tick_volume=volume), method="analog", timeframe="M5", horizon=12, **target)
    assert ("time_of_day" in answer["params_used"]) == bool(target)
    values = pd.Series(volume if target else bars["close"].to_numpy(), index=pd.to_datetime(bars["time"], unit="s", utc=True))
    for match in answer["best_matches"]:
        end = values.index.get_loc(pd.Timestamp(match["last_bar"]))
        change = values.iloc[end + 12] / values.iloc[end] - 1
        assert match["change_after_pct"] == pytest.approx(100 * change, abs=1e-3)
