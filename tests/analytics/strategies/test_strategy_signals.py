"""Signals of the built-in strategies."""

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.strategy_signals import StrategyRules, entry_events

from ._broker import random_walk

ZIGZAG = pd.Series([3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0])
STRATEGIES = ["sma_cross", "ema_cross", "rsi_reversion"]


@pytest.mark.parametrize("strategy, entries", [
    ("sma_cross", [0.0, 0.0, 1.0, 0.0, -1.0]),
    ("ema_cross", [0.0, 0.0, 1.0, -1.0, 0.0]),
])
def test_a_moving_average_cross_is_held_and_entered_once(strategy, entries):
    positions = StrategyRules(strategy, fast_period=2, slow_period=3).positions(ZIGZAG)
    assert positions.iloc[:2].isna().all()
    assert set(positions.iloc[2:]) <= {-1.0, 0.0, 1.0}
    assert positions.iloc[2] == -1.0
    events = entry_events(positions)
    assert events.iloc[:2].isna().all()
    # The first position may be older than the data, so it is not an entry.
    assert events.iloc[2:].tolist() == entries


def test_rsi_buys_oversold_and_sells_overbought_once_per_visit():
    close = pd.Series([100.0, 90.0, 80.0, 90.0, 100.0, 90.0, 80.0])
    positions = StrategyRules("rsi_reversion", rsi_length=2, oversold=40, overbought=60).positions(close)
    assert positions.iloc[:2].isna().all()
    assert entry_events(positions).iloc[2:].tolist() == [0.0, 0.0, -1.0, 1.0, 0.0]


@pytest.mark.parametrize("values", [
    [100.0] * 30 + list(range(101, 106)),
    list(range(100, 150)),
    list(range(150, 100, -1)),
    [100.0] * 50,
    (100 + np.sin(np.arange(100) / 4)).tolist(),
])
def test_rsi_zones_start_beyond_their_limits(values):
    close = pd.Series(values, dtype=float)
    rules = StrategyRules("rsi_reversion")
    rsi = rules.indicators(close)["rsi"]
    expected = pd.Series(0.0, index=close.index).where(rsi.notna())
    expected[(rsi < 30) & (rsi.shift(1) >= 30)] = 1.0
    expected[(rsi > 70) & (rsi.shift(1) <= 70)] = -1.0
    pd.testing.assert_series_equal(entry_events(rules.positions(close)), expected, check_names=False)


def test_a_price_that_starts_to_rise_after_standing_still_is_overbought_once():
    close = pd.Series([100.0] * 30 + [101.0, 102.0, 103.0])
    rules = StrategyRules("rsi_reversion")
    assert rules.indicators(close)["rsi"].iloc[14:30].eq(50.0).all()
    assert entry_events(rules.positions(close)).iloc[29:].tolist() == [0.0, -1.0, 0.0, 0.0]


def test_rsi_follows_wilders_smoothing():
    close = pd.Series(random_walk(200))
    change = close.diff()
    gain, loss = change.clip(lower=0), -change.clip(upper=0)
    average_gain, average_loss = gain.iloc[1:15].mean(), loss.iloc[1:15].mean()
    for index in range(15, 200):
        average_gain = (average_gain * 13 + gain.iloc[index]) / 14
        average_loss = (average_loss * 13 + loss.iloc[index]) / 14
    expected = 100 - 100 / (1 + average_gain / average_loss)
    assert StrategyRules("rsi_reversion").latest(close)["rsi"] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_first_signal_comes_as_soon_as_the_indicators_exist(strategy):
    rules = StrategyRules(strategy)
    positions = rules.positions(pd.Series(random_walk(200)))
    assert positions.isna().sum() == rules.required_bars - 1
    assert positions.first_valid_index() == rules.required_bars - 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_after_the_settling_time_older_prices_no_longer_change_a_signal(strategy):
    rules = StrategyRules(strategy)
    for seed in range(5):
        close = pd.Series(random_walk(1_200, seed=seed))
        # The first evaluated bar is 400; its history starts settled_bars earlier.
        short = close.iloc[400 - rules.settled_bars:]
        pd.testing.assert_series_equal(
            rules.positions(close).loc[400:], rules.positions(short.reset_index(drop=True)).set_axis(short.index).loc[400:]
        )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_history_that_is_too_short_gives_no_signal(strategy):
    assert StrategyRules(strategy).positions(pd.Series(random_walk(8))).isna().all()


def test_only_the_settings_in_use_are_reported():
    assert StrategyRules("sma_cross").parameters == {"fast_period": 20, "slow_period": 50}
    assert StrategyRules("rsi_reversion").parameters == {"rsi_length": 14, "oversold": 30.0, "overbought": 70.0}


def test_the_latest_values_leave_out_indicators_that_are_not_ready():
    assert StrategyRules("sma_cross", 2, 3).latest(pd.Series([1.0, 2.0])) == {"fast_ma": 1.5}
    assert StrategyRules("sma_cross", 2, 3).latest(pd.Series([1.0, 2.0, 3.0])) == {"fast_ma": 2.5, "slow_ma": 2.0}
    assert np.isfinite(StrategyRules("ema_cross", 2, 3).latest(ZIGZAG)["slow_ma"])
