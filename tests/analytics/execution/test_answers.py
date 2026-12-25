"""What the report says at each level of detail, and when there is little to say."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.utils.minimal_output import format_result_minimal
from mtdata.utils.statistics import mean_confidence_interval

from ._desk import BUY, SELL, report


def _busy(desk, fills: int = 40):
    """Market orders whose slippage scatters around 0.9 basis points."""
    desk.quote_every(1, 120)
    prices = 1.1002 + 0.00005 * np.random.default_rng(4).normal(size=fills)
    for seconds, price in enumerate(prices, start=10):
        desk.fill_at(seconds, round(float(price), 5), BUY, commission=-0.35, sent=0.25)
    return desk


def test_the_short_answer_fits_on_a_screen(desk):
    raw = report(minutes_back=600) if _busy(desk) else {}
    text = format_result_minimal(shape_public_tool_output(raw, tool_name="trade_execution_quality", detail="compact"))

    assert len(text.splitlines()) < 32
    assert "\n  market,40,37.8,0.859," in text  # fills, money, basis points


def test_the_mean_comes_with_its_range(desk):
    row, = report()["slippage"] if _busy(desk) else [None]

    slippage = [fill["slippage_bps"] for fill in report(detail="full")["items"]]
    assert row["mean_bps"] == pytest.approx(np.mean(slippage), abs=0.001)
    assert row["mean_range_95"] == pytest.approx(mean_confidence_interval(slippage), abs=0.006)  # three digits
    assert row["median_bps"] <= row["p90_bps"] <= row["worst_bps"]
    assert "p99_bps" not in row


def test_one_of_a_hundred_needs_a_hundred_fills(desk):
    assert "p99_bps" in report()["slippage"][0] if _busy(desk, 100) else False


@pytest.mark.parametrize("detail, more", [
    ("compact", set()), ("summary", set()),
    ("standard", {"breakdowns", "quote_age_seconds"}),
    ("full", {"breakdowns", "quote_age_seconds", "definitions", "session_definition", "items"}),
])
def test_more_detail_adds_and_never_changes(desk, detail, more):
    _busy(desk)
    short, longer = report(), report(detail=detail)

    assert longer.keys() - short.keys() == more
    assert {name: longer[name] for name in short} == short


def test_a_few_fills_say_little(desk):
    answer = report() if _busy(desk, 12) else {}

    assert answer["warnings"] == ["Only 12 market orders could be measured. Averages of fewer than 30 say little."]


def test_the_newest_fills_come_first_and_the_answer_says_how_many_are_left(desk):
    answer = report(limit=15, min_sample=1, detail="full") if _busy(desk) else {}

    assert (answer["fills"], answer["fills_in_period"], len(answer["items"])) == (15, 40, 15)
    assert answer["items"][0]["fill_time"] == "2026-12-22T10:00:49Z"
    warning, = answer["warnings"]
    assert warning.startswith("Only the newest 15 of 40 fills are examined, those since 2026-12-22T10:00:35Z.")


def test_no_fills_are_no_error(desk):
    answer = report()

    assert (answer["success"], answer["fills"], answer["status"]) == (True, 0, "no_fills")
    assert answer["message"] == "There are no fills in this period."
    assert report(symbol="EURUSD")["message"] == "There are no fills that match in this period."
    assert answer["note"] == "Without start or minutes_back, the period has 7 days."
    assert "slippage" not in answer and "warnings" not in answer


def test_a_side_keeps_only_its_fills(desk):
    desk.quote_every(1, 60)
    desk.fill_at(10, 1.1001, BUY)
    desk.fill_at(11, 1.1, SELL)

    assert [fill["side"] for fill in report(side="sell", detail="full")["items"]] == ["SELL"]


def test_a_symbol_can_be_written_as_people_do(desk):
    _busy(desk)

    answer = report(symbol="eur/usd")

    assert (answer["symbol"], answer["symbol_input"], answer["fills"]) == ("EURUSD", "EUR/USD", 40)


def test_an_unknown_symbol_is_an_error(desk):
    assert (report(symbol="NOPE")["success"], report(symbol="NOPE")["error_code"]) == (False, "symbol_not_found")


def test_a_period_in_the_future_is_refused(desk):
    assert report(start="2030-01-01", end="2030-01-02")["error_code"] == "future_date_range"


@pytest.mark.parametrize("snapshot", ["deals", "orders"])
def test_a_history_that_cannot_be_read_is_no_empty_one(desk, monkeypatch, snapshot):
    monkeypatch.setattr(desk, f"history_{snapshot}_get", lambda *_args, **_settings: None)

    answer = report()

    assert (answer["success"], answer["error_code"]) == (False, f"history_{snapshot}_snapshot_unavailable")
