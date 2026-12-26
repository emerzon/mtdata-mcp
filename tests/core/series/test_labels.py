"""labels_triple_barrier on markets with a known direction, spread and volatility."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics import barrier_labels
from mtdata.core import labels
from mtdata.core.labels import labels_triple_barrier
from mtdata.services.data_service import candles
from tests._terminal import utc
from tests.services.candles._market import texts

HALF_A_PERCENT = {"unit": "pct", "take_profit": 0.5, "stop_loss": 0.5}


def _ask(symbol="EURUSD", **request) -> dict:
    return labels_triple_barrier(symbol=symbol, json=True, **request)


@pytest.fixture
def pair(market):
    """Hourly bars of half a year with a spread of 0.2 pips, on Tuesday, 22 December 2026, at 15:30 UTC."""
    market = market()
    market.trade("EURUSD", "H1", days=200)
    return market


def test_without_a_direction_trades_bring_what_the_spread_costs(pair):
    answer = _ask()
    summary = answer["summary"]
    assert summary["labels"] == sum(summary["counts"].values()) == 2_000
    low, high = summary["avg_result_range_pct"]
    assert low < summary["avg_result_without_direction_pct"] < high
    assert summary["avg_result_without_direction_pct"] == pytest.approx(-summary["avg_lowest_spread_pct"], abs=0.002)
    low, high = summary["tp_rate_range"]
    assert low < summary["tp_rate_without_direction"] < high
    assert "no direction beyond chance" in answer["verdict"]


@pytest.mark.parametrize("direction", ["long", "short"])
def test_what_trading_costs_is_no_direction(pair, direction):
    """If a bar touches both levels, the stop counts. So trades of either direction lose more than the spread, and the price
    was said to have moved against both."""
    rows = pair.bars["EURUSD", 16385]
    rows["high"][::40] *= 1.01
    rows["low"][::40] *= 0.99
    answer = _ask(barrier=HALF_A_PERCENT, direction=direction)
    summary = answer["summary"]
    assert summary["avg_result_range_pct"][1] < -0.05 < -10 * summary["avg_lowest_spread_pct"]
    assert "no direction beyond chance" in answer["verdict"]


@pytest.mark.parametrize(("direction", "way"), [("long", "with"), ("short", "against")])
def test_a_direction_shows_in_the_result_and_next_to_the_rate_without_one(market, direction, way):
    market = market()
    market.trade("EURUSD", "H1", days=200, drift=4e-5)
    answer = _ask(direction=direction)
    summary = answer["summary"]
    assert (summary["tp_rate"] > summary["tp_rate_without_direction"] + 0.05) == (direction == "long")
    assert (summary["avg_result_pct"] > 0.05) == (direction == "long")
    assert f"the price moved {way} these trades" in answer["verdict"]


def test_the_default_levels_follow_the_volatility_before_each_entry(market):
    """The documented 0.5% and 0.3% were timeouts only for EURUSD, and always reached within a bar for a coin."""
    market = market()
    calm, wild = 1e-4, 6e-4
    recent = utc("2026-11-10 00:00")
    market.trade(
        "BTCUSD", "H1", days=200, size=lambda local: np.where(local.as_unit("s").asi8 < recent, calm, wild),
    )
    answer = _ask("BTCUSD", start="2026-10-20", end="2026-12-20", limit=5_000, detail="full")
    assert answer["barrier"] == {"unit": "usual_move", "take_profit": 0.75, "stop_loss": 0.75}
    distance = {row["entry_bar_open_time"]: row["tp_price"] / row["entry_price"] - 1 for row in answer["data"]}
    # Twelve hours have 144 steps of five minutes, so the usual move is twelve times that of a step.
    assert distance["2026-11-05T00:00Z"] == pytest.approx(0.75 * 12 * calm, rel=0.25)
    assert distance["2026-12-15T00:00Z"] == pytest.approx(0.75 * 12 * wild, rel=0.25)
    counts = answer["summary"]["counts"]
    assert 0.1 < counts["timeout"] / answer["summary"]["labels"] < 0.45


def test_the_levels_do_not_know_the_future(pair):
    before = _ask(end="2026-11-20T00:00Z", limit=300)["data"][-1]
    rows = pair.bars["EURUSD", 16385]
    later = rows["time"] > pair.raw(utc(before["entry_bar_open_time"].replace("T", " ").rstrip("Z")))
    for field in ("open", "high", "low", "close"):
        rows[field][later] *= 1.05
    after = next(row for row in _ask(end="2026-11-20T00:00Z", limit=300)["data"] if row["entry_bar_open_time"] == before["entry_bar_open_time"])
    assert [after[name] for name in ("entry_price", "tp_price", "sl_price")] == [
        before[name] for name in ("entry_price", "tp_price", "sl_price")
    ]


@pytest.mark.parametrize("direction", ["long", "short"])
def test_the_spread_makes_the_target_harder_to_reach_and_the_stop_easier(market, direction):
    market = market()
    market.trade("EURUSD", "H1", days=200, spread=30)
    levels = {"unit": "pips", "take_profit": 15, "stop_loss": 15}
    free, charged, fixed = (_ask(barrier=levels, direction=direction, spread_bps=bps)["summary"] for bps in (0, None, 2.8))
    assert charged["avg_lowest_spread_pct"] == pytest.approx(0.028, abs=0.001)
    assert charged["counts"]["tp"] < 0.9 * free["counts"]["tp"]
    assert charged["counts"]["sl"] > 1.05 * free["counts"]["sl"]
    assert charged["avg_result_pct"] < free["avg_result_pct"] - 0.015
    assert fixed["counts"]["tp"] == pytest.approx(charged["counts"]["tp"], abs=15)


def test_the_spread_of_a_bar_is_called_its_lowest(pair):
    """It was called the average one. For EURUSD, the labels charged a fifth of what real quotes cost at these times."""
    of_the_bars, given = _ask(), _ask(spread_bps=1)
    assert "after the lowest spread of each bar (95% range" in of_the_bars["verdict"]
    assert "Real costs are higher." in of_the_bars["verdict"]
    assert "after your spread (95% range" in given["verdict"] and "Real costs" not in given["verdict"]
    assert "avg_lowest_spread_pct" in of_the_bars["summary"]
    assert not [name for name in given["summary"] if "spread" in name]
    # Assistants see the first 400 characters of this text.
    assert "after the spread, by default the lowest of each bar" in " ".join(labels_triple_barrier.__doc__.split())[:400]


def test_a_wide_spread_is_named(market):
    market = market()
    market.trade("EURUSD", "H1", days=200, spread=60)
    assert "The spread is 30% of the distance to the stop" in texts(
        _ask(barrier={"unit": "pips", "take_profit": 20, "stop_loss": 20}),
    )
    answer = _ask(barrier={"unit": "pips", "take_profit": 5, "stop_loss": 5})
    assert answer["error_code"] == "barrier_invalid"
    assert "farther away than the spread, which is 0.055% of the price on average" in answer["error"]
    assert _ask(barrier={"unit": "pips", "take_profit": 5, "stop_loss": 5}, spread_bps=0)["success"]


def test_tiny_percentages_are_written_out(market):
    """On minute charts, a spread of a tenth of a point was one of 9.3e-05%."""
    market = market()
    market.trade("EURUSD", "M5", days=5, size=2e-5, spread=0)
    verdict = _ask(timeframe="M5", horizon=1, spread_bps=0.0093)["verdict"]
    assert re.search(r"Without a direction, it would be -0\.0000\d+%, so", verdict), verdict
    assert "e-0" not in verdict


def test_bars_without_a_spread_are_named(market):
    """The lowest spread of four hours of EURUSD is zero, so the trades seemed to have paid one."""
    market = market()
    market.trade("EURUSD", "H4", days=400, spread=0)
    answer = _ask(timeframe="H4")
    assert "The bars hold no spread, so none is charged." in texts(answer)
    assert "without a spread (95% range" in answer["verdict"] and "avg_lowest_spread_pct" not in answer["summary"]
    assert "hold no spread" not in texts(_ask(timeframe="H4", spread_bps=0))


def test_absolute_levels_label_every_entry_that_lies_between_them(pair):
    """The first bar decided for all: if its price lay outside, there was only an error, without the time of the bar."""
    known = pair._known_bars("EURUSD", 16385)["close"][:-1]
    entries = known[-62:-12]
    stop, target = np.quantile(entries, 0.3), entries.max() + 0.001
    answer = _ask(barrier={"unit": "price", "take_profit": target, "stop_loss": stop}, lookback=50)
    assert answer["summary"]["labels"] == pytest.approx(35, abs=2)
    assert "of 50 bars have no label, because their price or the spread leaves no room" in texts(answer)

    nothing = _ask(barrier={"unit": "price", "take_profit": 0.01, "stop_loss": 0.02}, lookback=50)
    assert nothing["error_code"] == "barrier_invalid"
    assert "No entry lies between 0.01 and 0.02: the price went from" in nothing["error"]


@pytest.mark.parametrize("unit", ["pips", "ticks", "pct"])
def test_other_spellings_work_with_every_unit(pair, unit):
    """Tick size, pip size and digits were read under the name that the user typed, so pips failed for EUR/USD."""
    distance = 0.5 if unit == "pct" else 40
    answer = _ask("EUR/USD", barrier={"unit": unit, "take_profit": distance, "stop_loss": distance})
    assert (answer["symbol"], answer["symbol_input"]) == ("EURUSD", "EUR/USD")
    assert all(round(row["tp_price"], 5) == row["tp_price"] for row in answer["data"])


def test_pips_need_a_currency_pair(market):
    market = market()
    market.trade("US500", "H1", days=100)
    answer = _ask("US500", barrier={"unit": "pips", "take_profit": 20, "stop_loss": 20})
    assert answer["error_code"] == "barrier_invalid"
    assert "Pip size unavailable" in answer["error"]


@pytest.mark.parametrize("barrier", [
    {"unit": "pct", "take_profit": float("inf"), "stop_loss": 1}, {"unit": "pct", "take_profit": 1},
    {"unit": "pct", "take_profit": 0, "stop_loss": 1}, {"unit": "miles", "take_profit": 1, "stop_loss": 1},
])
def test_impossible_distances_are_refused(pair, barrier):
    answer = labels_triple_barrier.__wrapped__("EURUSD", barrier=barrier)
    assert answer["error_code"] == "barrier_invalid"


@pytest.mark.parametrize(("request_", "code"), [
    ({"as_of": "2026-12-01", "end": "2026-12-01"}, "conflicting_time_controls"), ({"as_of": "2999-01-01"}, "future_date_range"),
    ({"horizon": 0}, "invalid_input"), ({"limit": 0}, "invalid_input"), ({"lookback": 1.5}, "invalid_input"),
    ({"direction": "sideways"}, "invalid_input"), ({"label_on": "open"}, "invalid_input"), ({"detail": "all"}, "invalid_input"),
    ({"same_bar_policy": "random"}, "invalid_input"),
])
def test_wrong_arguments_are_refused_before_any_bar_is_read(pair, request_, code):
    pair.reads.clear()
    assert labels_triple_barrier.__wrapped__("EURUSD", **request_)["error_code"] == code
    assert pair.reads == []


def test_a_window_without_room_for_the_horizon_is_an_error(pair):
    answer = _ask(start="2026-12-21", end="2026-12-21", horizon=30)
    assert answer["error_code"] == "insufficient_data"
    assert "30 after it, but there are only 24 bars" in answer["error"]


def test_the_window_can_be_chosen(pair):
    day = _ask(start="2026-12-10", end="2026-12-10", horizon=4)
    assert (day["first_entry"], day["last_entry"]) == ("2026-12-10T00:00Z", "2026-12-10T19:00Z")
    until = _ask(end="2026-12-10T12:30Z", lookback=5, horizon=4)
    assert (until["first_entry"], until["last_entry"]) == ("2026-12-10T03:00Z", "2026-12-10T07:00Z")
    assert _ask(as_of="2026-12-10T12:30Z", lookback=5, horizon=4) == until
    since = _ask(start="2026-12-10", lookback=5, horizon=4)
    assert (since["first_entry"], since["last_entry"]) == ("2026-12-10T00:00Z", "2026-12-10T04:00Z")
    assert "Only the first 5 bars since start are labeled" in texts(since)
    assert "lookback has no effect" in texts(_ask(start="2026-12-10", end="2026-12-10", lookback=5, horizon=4))


def test_the_longest_history_is_no_error(pair, monkeypatch):
    """Bars for the horizon and for the usual move come on top of the labels."""
    for module in (labels, candles):
        monkeypatch.setattr(module, "MAX_HISTORY_BARS", 500)
    answer = _ask(lookback=500)
    assert answer["summary"]["labels"] == 500 - 12 - 50
    assert "The first 50 bars have no label" in texts(answer)


def test_few_labels_are_said_to_be_few(pair):
    """Fifty labels in a row were called ok, although they are worth a handful of separate outcomes."""
    answer = _ask(lookback=50)
    assert answer["summary"]["independent_outcomes"] < 15
    assert "separate outcomes. Use a longer lookback" in texts(answer)
    assert answer["verdict"].endswith("These are too few labels to say more.")
    assert "avg_result_range_pct" not in answer["summary"]
    assert "separate outcomes" not in texts(_ask())


def test_ranges_allow_for_a_shared_future():
    """Each label shares its future with the next eleven. With Newey-West errors, 13% of such ranges missed the truth."""
    moves = pd.DataFrame(np.random.default_rng(1).standard_normal((161, 400)))
    ranges = moves.rolling(12).mean().iloc[11:].apply(barrier_labels._range, horizon=12, result_type="expand")
    assert 0.02 < np.mean((ranges.iloc[0] > 0) | (ranges.iloc[1] < 0)) < 0.08
    assert barrier_labels._range(moves[0].iloc[:107], horizon=12) is None


def test_timeouts_say_how_far_the_price_usually_moves(pair):
    answer = _ask(barrier={"unit": "pct", "take_profit": 3, "stop_loss": 3})
    assert "100% of the labels are timeouts" in texts(answer)
    assert "The usual move over the horizon is 0.24%." in texts(answer)


def test_a_stop_that_the_price_only_just_touches_counts(pair):
    """The terminal can return a low of 1.11607 as 1.1160700000000001. That seemed to lie above a stop at 1.11607."""
    rows = pair.bars["EURUSD", 16385]
    for field in ("open", "high", "low", "close"):
        rows[field] = 1.11707
    rows["spread"] = 0
    rows["low"][-5] = 1.1160700000000001
    answer = _ask(barrier={"unit": "pips", "take_profit": 20, "stop_loss": 10}, spread_bps=0, lookback=20, horizon=3)
    assert answer["summary"]["counts"] == {"tp": 0, "sl": 3, "timeout": 17}


def test_rows_tell_when_a_trade_began_and_ended(pair):
    answer = _ask(barrier=HALF_A_PERCENT, limit=300, horizon=48)
    times = pd.to_datetime([row["entry_bar_open_time"] for row in answer["data"]])
    assert (pd.to_datetime([row["entry_price_available_at"] for row in answer["data"]]) - times == pd.Timedelta(hours=1)).all()
    for row in answer["data"]:
        assert row["outcome"] == {1: "tp", -1: "sl", 0: "timeout"}[row["label"]]
        assert row["exit_bar_open_time"] > row["entry_bar_open_time"]
        if row["label"]:
            assert row["result_pct"] == pytest.approx(0.5 * row["label"], abs=0.03)
    assert {"tp", "sl"} <= {row["outcome"] for row in answer["data"]}


def test_a_day_ends_when_the_broker_says(market):
    """When New York sets its clocks back, a daily bar lasts 25 hours."""
    market = market()
    market.trade("BTCUSD", "D1", days=400)
    rows = _ask("BTCUSD", timeframe="D1", limit=100)["data"]
    available = {row["entry_bar_open_time"]: row["entry_price_available_at"] for row in rows}
    assert available["2026-10-30T21:00Z"] == "2026-10-31T21:00Z"
    assert available["2026-10-31T21:00Z"] == "2026-11-01T22:00Z"


def test_the_detail_decides_how_many_rows_are_listed(pair):
    rows = {detail: len(_ask(detail=detail).get("data", [])) for detail in ("summary", "compact", "standard", "full")}
    assert rows == {"summary": 0, "compact": 10, "standard": 50, "full": 200}
    assert len(_ask(detail="full", limit=5_000)["data"]) == 2_000
    compact = _ask()
    assert len(json.dumps(compact)) < 4_000
    assert list(compact)[5:8] == ["barrier", "verdict", "summary"]
    assert compact["summary"]["avg_take_profit_pct"] == compact["summary"]["avg_stop_loss_pct"] > 0.1
    assert "avg_take_profit_pct" not in _ask(barrier=HALF_A_PERCENT)["summary"]  # barrier names it already.


# --- single trades


def _label(*future, long=True, policy="sl_first", on_close=False, spread=0.0, target=101.0, stop=99.0):
    """Label a close of 100 with these bars (open, high, low, close) after it."""
    bars = pd.DataFrame([(100.0,) * 4, *future], columns=["open", "high", "low", "close"])
    levels = (target, stop) if long else (stop, target)
    rows = barrier_labels.label_bars(
        bars, [0], lambda _bar, _entry: levels, horizon=len(future), long=long, spreads=np.full(len(bars), spread),
        policy=policy, on_close=on_close,
    )
    return rows.iloc[0]


@pytest.mark.parametrize(("policy", "outcome", "label"), [("sl_first", "sl", -1), ("tp_first", "tp", 1), ("neutral", "tie", 0)])
def test_a_bar_that_holds_both_levels_follows_the_policy(policy, outcome, label):
    row = _label((100, 102, 98, 100), policy=policy)
    assert (row.outcome, row.label, row.same_bar, row.holding_bars) == (outcome, label, True, 1)
    assert row.result_pct == pytest.approx(label)


@pytest.mark.parametrize(("long", "opening", "label", "result"), [
    (True, 102, 1, 1.0), (True, 98, -1, -2.0), (False, 98, 1, 1.0), (False, 102, -1, -2.0),
])
def test_a_bar_that_opens_beyond_a_level_has_a_known_order(long, opening, label, result):
    """A target is filled at its level, and a stop at the open that skipped it."""
    row = _label((opening, 103, 97, 100), long=long, policy="neutral")
    assert (row.label, row.same_bar) == (label, True)
    assert row.result_pct == pytest.approx(result)


def test_trades_that_run_out_of_time_end_at_the_last_close():
    row = _label((100, 100.5, 99.5, 100.2), (100, 100.5, 99.5, 100.4))
    assert (row.outcome, row.holding_bars) == ("timeout", 2)
    assert row.result_pct == pytest.approx(0.4)


def test_closes_only_ignore_what_happens_within_a_bar():
    row = _label((100, 105, 95, 100), (100, 105, 95, 101.5), on_close=True)
    assert (row.outcome, row.holding_bars, row.same_bar) == ("tp", 2, False)
    assert row.result_pct == pytest.approx(1.5)


def test_a_short_trade_is_closed_at_the_ask():
    assert _label((100, 100, 98.95, 99), long=False, spread=0.1).outcome == "timeout"
    assert _label((100, 100, 98.89, 99), long=False, spread=0.1).outcome == "tp"
    assert _label((100, 100.95, 100, 100), long=False, spread=0.1).outcome == "sl"
