import math

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.return_scenarios import (
    cover_same_period,
    default_lookback,
    filter_history,
    holding_period,
    shared_returns,
    window_returns,
)
from mtdata.shared.constants import MAX_HISTORY_BARS

HOUR = 3_600
DAY = 24 * HOUR
MONDAY = 1_704_067_200  # 2024-01-01 00:00 UTC


def _bars(times, closes) -> pd.DataFrame:
    return pd.DataFrame({"time": np.asarray(times, dtype=np.int64), "close": np.asarray(closes, dtype=float)})


def _stock_hours(days: int) -> np.ndarray:
    """Seven hourly bars from 14:00 on weekdays."""
    return np.array([
        MONDAY + day * DAY + hour * HOUR for day in range(days) if day % 7 < 5 for hour in range(14, 21)
    ])


def _returns(sizes, times) -> pd.DataFrame:
    prices = 100 * np.exp(np.r_[0.0, np.cumsum(sizes)])
    return shared_returns({"A": _bars(times, prices)})


def test_overnight_moves_of_both_symbols_cover_the_same_time():
    stock_times = _stock_hours(3)
    crypto_times = np.arange(MONDAY, MONDAY + 3 * DAY, HOUR)
    stock = _bars(stock_times, np.where(stock_times < MONDAY + DAY, 100.0, 90.0))
    crypto = _bars(crypto_times, 1_000.0 - np.arange(crypto_times.size))

    returns = shared_returns({"STOCK": stock, "CRYPTO": crypto})

    assert len(returns) == stock_times.size - 1
    overnight = returns.loc[(MONDAY + 20 * HOUR, MONDAY + 38 * HOUR)]
    assert overnight["STOCK"] == pytest.approx(math.log(0.9))
    # Eighteen hours of bitcoin, not only the last one.
    assert overnight["CRYPTO"] == pytest.approx(math.log((1_000 - 38) / (1_000 - 20)))


@pytest.mark.parametrize("bad_close", [np.nan, 0.0, -1.0, np.inf])
def test_spans_around_a_rejected_price_are_left_out(bad_close):
    times = MONDAY + np.arange(6) * HOUR
    known = _bars(times, [1, 2, bad_close, 4, 5, 6])
    dropped = _bars(np.delete(times, 2), [1, 2, 4, 5, 6])
    dropped.attrs["invalid_candle_epochs"] = (int(times[2]),)

    for bars in (known, dropped):
        returns = shared_returns({"A": bars})
        assert returns.index.tolist() == [
            (times[0], times[1]), (times[3], times[4]), (times[4], times[5]),
        ]


def test_windows_do_not_bridge_a_rejected_price_or_lose_small_returns():
    times = MONDAY + np.arange(9) * HOUR
    returns = _returns([20.0, *[0.01] * 7], times)
    assert window_returns(returns, 3)["A"].iloc[-1] == pytest.approx(0.03)

    broken = returns.drop(returns.index[4])
    assert window_returns(broken, 3).index.tolist() == [times[3], times[4], times[8]]
    assert window_returns(broken, 9).empty


def test_busier_symbols_are_loaded_as_far_back_as_the_quietest():
    stock = _bars(_stock_hours(30)[-100:], np.ones(100))
    all_crypto = _bars(np.arange(MONDAY, MONDAY + 30 * DAY, HOUR), np.ones(30 * 24))
    histories = {"STOCK": stock, "CRYPTO": all_crypto.tail(100)}
    asked = []

    def fetch(symbol, count):
        asked.append(symbol)
        return all_crypto.tail(count)

    assert len(shared_returns(histories)) < 30
    covered = cover_same_period(histories, 100, HOUR, fetch)
    assert asked == ["CRYPTO"]
    assert len(shared_returns(covered)) == 99


def test_a_symbol_that_hardly_trades_does_not_make_the_terminal_load_years_of_minutes():
    asked = []
    cover_same_period(
        {"QUIET": _bars([MONDAY - 300 * DAY, MONDAY], [1, 1]), "BUSY": _bars(MONDAY - 60 * np.arange(2_000)[::-1], np.ones(2_000))},
        2_000, 60, lambda symbol, count: asked.append((symbol, count)),
    )
    assert asked == [("BUSY", MAX_HISTORY_BARS)]


@pytest.mark.parametrize(("minutes", "bars"), [(1, 20_000), (5, 16_128), (15, 5_376), (60, 2_000), (24 * 60, 2_000)])
def test_eight_weeks_are_learned_from_if_they_are_neither_few_nor_too_many_bars(minutes, bars):
    assert default_lookback(60 * minutes) == bars


def test_failed_reload_keeps_the_shorter_history():
    histories = {
        "STOCK": _bars(_stock_hours(30)[-100:], np.ones(100)),
        "CRYPTO": _bars(MONDAY + 30 * DAY - np.arange(100, 0, -1) * HOUR, np.ones(100)),
    }

    def fetch(symbol, count):
        raise RuntimeError("terminal limit")

    covered = cover_same_period(histories, 100, HOUR, fetch)
    assert covered["CRYPTO"] is histories["CRYPTO"]


def test_symbols_with_the_same_hours_are_neither_reloaded_nor_flagged():
    times = MONDAY + np.arange(200) * HOUR
    histories = {"A": _bars(times, np.ones(200)), "B": _bars(np.delete(times, 50), np.ones(199))}

    covered = cover_same_period(histories, 200, HOUR, lambda *_: pytest.fail("nothing to load"))
    assert holding_period(covered, shared_returns(covered), 1, "H1") == ("1 H1 bar, 1h 0m until 2024-01-09T09:00Z", [])


@pytest.mark.parametrize(("timeframe", "opens", "until"), [
    ("W1", MONDAY - DAY + 7 * DAY * np.arange(60), "2025-03-30T00:00Z"),
    ("MN1", np.arange("2019-01", "2024-04", dtype="datetime64[M]").astype("datetime64[s]").astype(float), "2024-09-01T00:00Z"),
])
def test_weeks_and_months_follow_the_calendar(timeframe, opens, until):
    """Five months after March once ended in July, because February was as long as each of them."""
    histories = {"A": _bars(opens, np.ones(len(opens)))}
    said, notes = holding_period(histories, shared_returns(histories), 5, timeframe)
    assert said.startswith(f"5 {timeframe} bars, ") and said.endswith(f" until {until}") and notes == []


def test_a_shock_is_measured_against_volatility_known_before_it():
    calm = np.tile([-0.01, 0.01], 150)
    shock = 0.20
    returns = _returns([*calm, shock], MONDAY + np.arange(302) * DAY)
    history = filter_history(returns, seconds=DAY, half_life=30, horizon=1)

    scenarios = history.scenarios(1, simulations=0, seed=0)[:, 0]
    assert len(scenarios) == len(returns)
    assert history.shocks[-1, 0] == pytest.approx(16, rel=0.05)
    # The shock itself raises today's volatility, at which every past move is replayed.
    today = history.horizon_volatility(1)[0]
    assert today == pytest.approx(0.0125 * (2 ** (-1 / 30)) + shock * 1.2533 * (1 - 2 ** (-1 / 30)), rel=0.02)
    assert np.std(scenarios[:-1]) == pytest.approx(0.8 * today, rel=0.05)


# Mixing in ten average bars holds the busy hour a little below its true factor of four.
@pytest.mark.parametrize(("last_hour", "expected"), [(13, 3.5), (3, 1.0)])
def test_volatility_anticipates_the_hour_that_comes_next(last_hour, expected):
    times = MONDAY + np.arange(24 * 60 + last_hour + 1) * HOUR
    hours = times[1:] % DAY // HOUR
    size = np.where(hours == 14, 0.004, 0.001)
    returns = _returns(size * np.where(np.arange(size.size) % 2, 1, -1), times)

    history = filter_history(returns, seconds=HOUR, half_life=30, horizon=1)
    assert history.horizon_volatility(1)[0] == pytest.approx(0.001253 * expected, rel=0.12)


def test_the_first_bar_after_a_weekend_carries_the_gap():
    times = np.array([MONDAY + hour * HOUR for hour in range(24 * 7 * 12 + 24 * 5) if hour // 24 % 7 < 5])
    gap = np.diff(times) > HOUR
    size = np.where(gap, 0.01, 0.001)
    returns = _returns(size * np.where(np.arange(size.size) % 2, 1, -1), times)

    friday_night = filter_history(returns, seconds=HOUR, half_life=30, horizon=2)
    assert friday_night.ahead[0, 0] / friday_night.ahead[1, 0] == pytest.approx(10, rel=0.15)


def test_short_history_assumes_that_trading_continues():
    times = MONDAY + np.arange(3 * 24) * HOUR
    size = np.where(times[1:] % DAY // HOUR == 0, 0.02, 0.001)
    returns = _returns(size * np.where(np.arange(size.size) % 2, 1, -1), times)

    history = filter_history(returns, seconds=HOUR, half_life=30, horizon=2)
    assert history.ahead[0, 0] > history.ahead[1, 0]


def test_longer_paths_have_no_drift_and_grow_with_the_square_root_of_time():
    rng = np.random.default_rng(3)
    trending = rng.normal(0.003, 0.01, 2_000)
    returns = _returns(trending, MONDAY + np.arange(2_001) * DAY)
    history = filter_history(returns, seconds=DAY, half_life=30, horizon=25)

    paths = history.scenarios(25, simulations=20_000, seed=1)[:, 0]
    # Twenty-five bars of the past trend would add 0.075.
    assert abs(paths.mean()) < 0.002
    assert paths.std() == pytest.approx(history.horizon_volatility(25)[0], rel=0.1)
    np.testing.assert_array_equal(paths, history.scenarios(25, simulations=20_000, seed=1)[:, 0])
    assert not np.array_equal(paths, history.scenarios(25, simulations=20_000, seed=2)[:, 0])


def test_simulated_paths_keep_symbols_moving_together():
    times = MONDAY + np.arange(1_001) * DAY
    move = np.random.default_rng(4).normal(0, 0.01, 1_000)
    histories = {
        name: _bars(times, 100 * np.exp(np.r_[0, np.cumsum(sign * move)]))
        for name, sign in (("LONG", 1), ("MIRROR", -1))
    }
    history = filter_history(shared_returns(histories), seconds=DAY, half_life=30, horizon=10)

    paths = history.scenarios(10, simulations=1_000, seed=0)
    np.testing.assert_allclose(paths[:, 0], -paths[:, 1], atol=1e-12)


def test_constant_prices_leave_no_shocks_to_replay():
    returns = _returns(np.zeros(200), MONDAY + np.arange(201) * HOUR)
    assert len(filter_history(returns, seconds=HOUR, half_life=30, horizon=5).shocks) == 0
