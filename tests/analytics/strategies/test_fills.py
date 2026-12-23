"""When simulated trades start and end, and at which price."""

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.strategy_validate import _barrier_trades
from mtdata.utils.strategy_execution import MissingFillPrice, reversal_trades


def _reversals(signals, opens=None, closes=None, **settings):
    opens = np.arange(100.0, 100.0 + len(signals)) if opens is None else np.asarray(opens, dtype=float)
    closes = opens + 0.5 if closes is None else np.asarray(closes, dtype=float)
    return reversal_trades(np.asarray(signals, dtype=float), opens, closes, **settings)


def _fills(trades):
    return [(trade.direction, trade.entry_idx, trade.exit_idx, trade.exit_reason) for trade in trades]


def test_a_signal_is_traded_at_the_next_open_until_it_changes():
    trades = _reversals([np.nan, 1, 1, -1, 0, 0])
    assert _fills(trades) == [(1, 2, 4, "signal_reversal"), (-1, 4, 5, "signal_flat")]
    assert [(trade.entry_price, trade.exit_price) for trade in trades] == [(102, 104), (104, 105)]
    assert trades[0].gross_return == pytest.approx(2 / 102)
    assert trades[1].gross_return == pytest.approx(-1 / 104)


def test_an_open_trade_ends_at_the_last_close():
    trade, = _reversals([1, 1, 1])
    assert (trade.exit_reason, trade.exit_at, trade.exit_price, trade.bars_held) == ("end_of_data", "close", 102.5, 2)


def test_signals_before_the_start_are_not_traded():
    assert _fills(_reversals([1, 1, 1, 1], start_signal_idx=2)) == [(1, 3, 3, "end_of_data")]


def test_a_timed_exit_waits_for_a_fresh_signal():
    assert _fills(_reversals([1] * 12, max_hold_bars=3)) == [(1, 1, 4, "max_hold")]
    # The opposite signal arrives exactly when the time is up.
    assert _fills(_reversals([1, 1, 1, -1, -1, -1, -1], max_hold_bars=3)) == [
        (1, 1, 4, "signal_reversal"), (-1, 4, 6, "end_of_data"),
    ]
    # After a pause, the same direction counts as a new signal.
    assert _fills(_reversals([1, 1, 1, 1, 0, 1, 1, 1], max_hold_bars=2)) == [
        (1, 1, 3, "max_hold"), (1, 6, 7, "end_of_data"),
    ]


@pytest.mark.parametrize("bar, field, prices", [
    (1, "open", {"opens": [100, np.nan, 100, 100]}),
    (2, "open", {"opens": [100, 100, 0, 100]}),
    (3, "close", {"opens": [100] * 4, "closes": [100, 100, 100, np.inf]}),
])
def test_a_fill_without_a_price_is_an_error(bar, field, prices):
    with pytest.raises(MissingFillPrice) as raised:
        _reversals([1, -1, -1, -1], **{"closes": [100] * 4, **prices})
    assert (raised.value.index, raised.value.field) == (bar, field)


def _barrier(rows, signals, *, horizon, tp=0.5, sl=0.5, policy="sl_first"):
    bars = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    return _barrier_trades(bars, pd.Series(signals, dtype=float), horizon, tp, sl, policy)


def test_a_barrier_trade_starts_at_the_next_open_even_after_a_gap():
    trade, = _barrier([(100, 101, 99, 100), (110, 111, 109, 110)], [1, np.nan], horizon=1, tp=5, sl=5)
    assert (trade.entry_idx, trade.entry_price, trade.gross_return, trade.exit_at) == (1, 110.0, 0.0, "close")


@pytest.mark.parametrize("policy", ["sl_first", "tp_first", "neutral"])
def test_a_gap_through_the_stop_fills_at_the_open(policy):
    # The same bar later reaches the target, which no longer helps.
    rows = [(100, 100, 100, 100), (100, 101, 99, 100), (90, 125, 89, 110)]
    trade, = _barrier(rows, [1, np.nan, np.nan], horizon=2, tp=20, sl=5, policy=policy)
    assert (trade.exit_price, trade.gross_return, trade.exit_at) == (90.0, pytest.approx(-0.10), "open")


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("policy", ["neutral", "sl_first"])
def test_a_gap_to_the_target_comes_before_a_reversal_in_the_bar(side, policy):
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (100 + side, 102, 98, 100)]
    trade, = _barrier(rows, [side, 0, 0], horizon=2, policy=policy)
    assert (trade.exit_reason, trade.exit_at, trade.gross_return) == ("tp", "open", pytest.approx(0.005))


def test_a_target_that_is_touched_exactly_is_reached_inside_the_bar():
    trade, = _barrier([(100, 100, 100, 100), (100, 100.5, 100, 100)], [1, 0], horizon=1)
    assert (trade.exit_reason, trade.exit_at, trade.gross_return) == ("tp", "inside", pytest.approx(0.005))


def test_a_bar_without_an_opening_price_is_not_traded():
    assert _barrier([(100, 100, 100, 100), (np.nan, 100.5, 100, 100)], [1, 0], horizon=1) == []


def test_barrier_trades_never_overlap():
    rows = [(100, 100.1, 99.9, 100)] * 12
    trades = _barrier(rows, [1] * 12, horizon=3, tp=5, sl=5)
    # The close of an exit bar may already give the next signal.
    assert [(trade.entry_idx, trade.exit_idx) for trade in trades] == [(1, 3), (4, 6), (7, 9)]
    assert {trade.exit_reason for trade in trades} == {"timeout"}
