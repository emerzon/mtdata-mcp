"""What the answers say about the ticks, and how much of it."""

import numpy as np
import pytest


@pytest.fixture
def raw_spread(broker):
    """Two of five quotes have no spread, as on accounts that pay a commission instead."""
    seconds = np.arange(-100.0, 1.0)
    broker.tape("EURUSD", seconds, 1.1, spread=np.where(np.isin(seconds % 5, (0, 1)), 0.0, 1e-4))
    return broker


def test_a_spread_of_zero_is_a_spread(raw_spread):
    """Such ticks were left out, so the mean was too high and the lowest spread was never zero."""
    rows = raw_spread.ticks(limit=5)["data"]
    assert [row["spread"] for row in rows] == [0.0, 0.0001, 0.0001, 0.0001, 0.0][-5:]
    assert all(row["spread_snapshot_valid"] and row["mid"] == pytest.approx(1.1, abs=6e-5) for row in rows)

    summary = raw_spread.ticks(limit=100, detail="summary")
    assert summary["stats"]["spread"] == {"low": 0.0, "high": 0.0001, "mean": pytest.approx(6e-5, abs=1e-6)}

    full = raw_spread.ticks(limit=100, detail="full")
    assert [row["spread_valid"] for row in full["data"]] == [True] * 100
    assert full["meta"]["quality"]["zero_spread_ticks"] == 40
    assert full["meta"]["quality"]["valid_spread_sample_count"] == 100


def test_a_last_quote_without_a_spread_can_be_traded(raw_spread):
    """Orders accept it, and this tool warned of it."""
    answer = raw_spread.ticks(limit=5)
    assert "warnings" not in answer and "execution_blockers" not in answer

    full = raw_spread.ticks(limit=5, detail="full")
    assert (full["last_quote"]["spread"], full["last_quote"]["spread_quality"]) == (0.0, "two_sided")
    assert full["meta"]["freshness"][0]["usable_for_live_trading"] is True


def test_an_ask_below_the_bid_is_no_quote(broker):
    seconds = np.arange(-100.0, 1.0)
    broker.tape("EURUSD", seconds, 1.1, spread=np.where(seconds == 0, -1e-4, 1e-4))

    answer = broker.ticks(limit=2)

    assert answer["data"][-1]["spread_snapshot_valid"] is False and "spread" not in answer["data"][-1]
    assert answer["execution_blockers"] == ["latest_quote_inverted"]


@pytest.mark.parametrize("limit, rate", [(2, 1.0), (5, 1.0), (20, 1.0)])
def test_the_rate_counts_the_pauses_between_the_ticks(broker, limit, rate):
    """One tick per second gave 2.0 a second for two ticks, and 1.25 for five."""
    broker.tape("EURUSD", np.arange(-100.0, 1.0), 1.1)
    assert broker.ticks(limit=limit, detail="summary")["tick_rate_per_second"] == rate


def test_the_summary_says_how_many_ticks_there_are_and_what_the_last_quote_is(broker):
    """It showed the number of changes of the ask, but neither of these two."""
    broker.tape("EURUSD", np.arange(-100.0, 1.0), 1.1)

    summary = broker.ticks(limit=50, detail="summary")

    assert summary["count"] == 50
    assert summary["last_quote"] == {"time": "2026-03-18T12:00:00.000Z", "bid": 1.1, "ask": 1.1001, "spread": 0.0001}
    assert not {"data", "ask_update_count", "bid_update_count", "quote_update_count", "tick_count"} & set(summary)
    full = broker.ticks(limit=50, detail="full")
    assert (full["count"], full["ask_update_count"], full["bid_update_count"]) == (50, 50, 50)


def test_the_short_answer_has_no_statistics_and_the_long_ones_have_all_columns(broker):
    broker.tape("EURUSD", np.arange(-100.0, 1.0), 1.1)
    assert "stats" not in broker.ticks(limit=3)
    for detail in ("standard", "full"):
        assert len(broker.ticks(limit=3, detail=detail)["data"][0]) > 15
