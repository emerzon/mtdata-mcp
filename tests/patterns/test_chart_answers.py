"""Answers of the tool for chart patterns, from made-up bars to the finished rows."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.core import patterns_engines
from mtdata.patterns.classic import ClassicDetectorConfig
from tests.patterns._bars import bars_through, random_bars
from tests.patterns.test_chart_shapes import DOUBLE_TOP, RECTANGLE, TRIANGLE
from tests.patterns.test_wave_answers import FORECAST_WORDS, all_keys, atr_of, time_of

BROKEN = [*DOUBLE_TOP[:-1], (105, 98.0), (110, 98.5)]
# Three lows on a rising line. The price comes near it once more at bar 124 and then leaves it upwards.
FAR_LINE = [
    (0, 110.0), (40, 100.0), (50, 106.0), (70, 103.0), (82, 110.0), (100, 106.0), (112, 112.0), (124, 108.8), (150, 136.0),
]


@pytest.fixture
def classic(ask):
    return lambda frame, **request: ask({"H1": frame}, mode="classic", timeframe="H1", **request)


def test_a_forming_pattern_tells_what_completes_and_what_ends_it(classic):
    frame = bars_through(DOUBLE_TOP)
    answer = classic(frame)
    row, = answer["patterns"]
    atr = atr_of(frame)

    assert answer["n_patterns"] == 1 and answer["last_close"] == 101.0 and answer["searched_bars"] == 101
    assert row == {
        "name": "Double Top",
        "direction": "bearish",
        "status": "forming",
        "start_date": time_of(frame, 40),
        "end_date": time_of(frame, 80),
        "age_bars": 20,
        "trigger_price": 100.0,
        "support": None,
        "resistance": None,
        "distance_bar_ranges": round(1.0 / atr, 1),
        "target_price": 95.0,
        "invalidation_price": pytest.approx(105.0 + 105.0 / 101.0 * atr / 2, abs=0.001),
    }


def test_full_detail_adds_the_turning_points_and_when_the_pattern_was_known(classic):
    frame = bars_through(DOUBLE_TOP)
    row, = classic(frame, detail="full")["patterns"]

    assert row["confirmation_date"] == time_of(frame, 84, closed=True) and row["breakout_date"] is None
    assert [(point["label"], point["date"], point["price"]) for point in row["points"]] == [
        ("top", time_of(frame, 40), 105.0), ("neckline", time_of(frame, 60), 100.0), ("top", time_of(frame, 80), 105.0),
    ]


# ── Breaks and lines ─────────────────────────────────────────────────────


@pytest.mark.parametrize("bars_ago, status", [
    (0, "broke down with the last bar"), (1, "broke down 1 bar ago"), (4, "broke down 4 bars ago"), (5, None),
])
def test_a_break_is_news_for_five_bars(classic, bars_ago, status):
    """A pattern left the default answer at the very moment when its neckline gave way."""
    frame = bars_through(BROKEN).iloc[: 100 + bars_ago]
    usual, asked = classic(frame), classic(frame, include_completed=True, detail="full")

    assert [row["status"] for row in usual["patterns"]] == ([] if status is None else [status])
    assert usual.get("hidden_patterns", 0) == (status is None)
    assert asked["patterns"][0]["breakout_date"] == time_of(frame, 99, closed=True)
    assert asked["patterns"][0]["status"] == (status or "broke down 5 bars ago")


def test_an_empty_answer_tells_how_to_see_what_is_hidden(classic):
    answer = classic(bars_through(BROKEN))

    assert (answer["n_patterns"], answer["hidden_patterns"], answer["patterns"]) == (0, 1, [])
    assert answer["note"] == (
        "No current chart patterns in the searched bars. include_completed=true lists 1 more, which broke 5 or more "
        "bars ago or are far from the price."
    )


@pytest.mark.parametrize("price, word", [(94.0, "target reached"), (106.0, "invalidated")])
def test_what_became_of_a_break_follows_it(classic, price, word):
    frame = bars_through([*DOUBLE_TOP[:-1], (105, 98.0), (125, price)])
    row, = classic(frame, include_completed=True)["patterns"]

    assert row["status"] == f"broke down 26 bars ago, {word}" and row["distance_bar_ranges"] is None


def test_a_single_line_is_listed_while_the_price_is_near(classic):
    """Lines once led every answer, however far away: a quarter of them were more than five ranges off."""
    frame = bars_through(FAR_LINE)
    far, near = classic(frame), classic(frame.iloc[:125])
    all_of_them = classic(frame, include_completed=True)
    line, = [row for row in all_of_them["patterns"] if row["name"] == "Ascending Support Line"]

    assert [row["name"] for row in near["patterns"]] == ["Ascending Support Line"]
    assert near["patterns"][0]["distance_bar_ranges"] <= 2.0 < line["distance_bar_ranges"]
    assert line["end_date"] == time_of(frame, 100) and line["status"] == "forming"
    assert "Ascending Support Line" not in [row["name"] for row in far["patterns"]] and far["hidden_patterns"] >= 1


def test_a_shape_that_can_break_both_ways_shows_its_two_lines(classic):
    row, = classic(bars_through(RECTANGLE))["patterns"]

    assert (row["name"], row["direction"], row["support"], row["resistance"]) == ("Rectangle", "neutral", 100.0, 105.0)
    assert row["trigger_price"] is row["target_price"] is row["invalidation_price"] is None


# ── How much history is searched ─────────────────────────────────────────


@pytest.mark.parametrize("mode", ["classic", "all"])
def test_a_longer_lookback_keeps_prices_and_dates_of_the_same_patterns(ask, mode):
    """Beyond 1,500 bars targets and stops once came from bars far in the past."""
    frame = random_bars(3_000, 11)
    answers = [
        ask({"H1": frame}, mode=mode, timeframe="H1", lookback=lookback, detail="full", include_completed=True)
        for lookback in (1_000, 2_500)
    ]
    short, long = ([row for row in answer["patterns"] if row.get("mode") in (None, "classic")] for answer in answers)
    recent = [row for row in long if (row["breakout_date"] or row["end_date"]) > time_of(frame, 2_000)]

    assert len(short) > 1 and len(long) > len(short)
    assert short == recent


def test_too_few_bars_are_an_error_that_says_how_many_are_needed(classic):
    """The answer once said that nothing was found, although nothing had been searched."""
    answer = classic(random_bars(99, 1))

    assert (answer["success"], answer["error_code"]) == (False, "insufficient_data")
    assert answer["error"] == "Chart patterns need at least 100 bars, got 99. A shorter timeframe has more."
    assert answer["remediation"] == "Use a shorter timeframe, which has more bars."


@pytest.mark.parametrize("newest, status", [(103.0, "forming"), (105.5, None)])
def test_a_scan_of_all_modes_checks_daily_patterns_against_the_newest_price(ask, newest, status):
    """The last daily close can be a day old, and the tops may have been passed since."""
    daily = bars_through(DOUBLE_TOP, timeframe="D1")
    recent = bars_through([(0, 101.0), (20, newest)], timeframe="M30")
    recent["time"] += 120 * 86400
    frames = {"M30": recent, "D1": daily, **dict.fromkeys(("H1", "H4", "W1"), "No data")}
    answer = ask(frames, mode="all")
    rows = [row for row in answer["patterns"] if (row["mode"], row["timeframe"]) == ("classic", "D1")]

    assert answer["last_close"] == newest
    assert [row["status"] for row in rows] == ([] if status is None else [status])
    assert all(row["distance_bar_ranges"] == round((newest - 100.0) / atr_of(daily), 1) for row in rows)


# ── Notes and warnings ───────────────────────────────────────────────────


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
def test_the_answers_hold_no_score_and_no_suggestion(ask, classic, detail):
    """Price went the reported way in 49% of 5,562 patterns, whatever the score."""
    frame = random_bars(300, 3)
    answer = classic(frame, detail=detail, include_completed=True)
    scan = ask({"H1": frame}, mode="all", timeframe="H1", detail=detail)
    gone = {"summary", "relevance", "recency", "bars_to_completion", "support_count", "volume_confirmation"}

    assert answer["n_patterns"] > 0 and answer["is_signal"] is False
    assert not (all_keys(answer) | all_keys(scan)) & (FORECAST_WORDS | gone)


def test_flat_prices_are_an_empty_answer_and_no_error(classic):
    answer = classic(bars_through([(0, 5.0), (199, 5.0)]))

    assert answer["n_patterns"] == 0
    assert answer["note"] == "No chart patterns in the searched bars." and "hidden_patterns" not in answer


# ── Several searches at once ─────────────────────────────────────────────


def test_several_swing_sizes_share_one_row_per_pattern(classic):
    frame = random_bars(300, 3)
    single = classic(frame, detail="full", include_completed=True)["patterns"]
    several = classic(
        frame, detail="full", include_completed=True,
        config={"native_multiscale": True, "native_scale_factors": [0.8, 1.0, 1.25]},
    )["patterns"]
    factors = [row["native_scale_factors"] for row in several]

    assert {row["name"] for row in single} <= {row["name"] for row in several}
    assert all(set(found) <= {0.8, 1.0, 1.25} for found in factors) and any(len(found) > 1 for found in factors)
    assert all((row.get("breakout_date") is None) == (row["status"] == "forming") for row in several)


def test_a_shape_that_has_ended_hides_no_other_one_of_the_same_name(classic):
    """Rows of several swing sizes were once one shape if they shared their time, so that every thirtieth forming one
    was lost, here to a smaller double bottom that failed between its two lows."""
    frame = bars_through([
        (0, 115.0), (40, 100.0), (50, 110.0), (60, 104.0), (75, 108.0), (90, 104.0), (100, 110.5), (140, 100.0), (150, 105.0),
    ])

    for config in ({}, {"native_multiscale": True}):
        row, = classic(frame, config=config)["patterns"]
        assert (row["name"], row["status"], row["trigger_price"]) == ("Double Bottom", "forming", 110.5)


@pytest.mark.parametrize("flag, count", [("false", 1), ("true", 2)])
def test_a_larger_swing_size_sees_only_the_larger_shapes(monkeypatch, flag, count):
    """The setting once scaled a limit by name and would have stopped working with the new limits."""
    sizes = []
    monkeypatch.setattr(
        patterns_engines, "chart_rows", lambda df, cfg, price=None: sizes.append(cfg.swing_atr) or []
    )
    options = {"native_multiscale": flag, "native_scale_factors": [1.0, 2.0]}
    assert patterns_engines.find_chart_patterns("EURUSD", None, ClassicDetectorConfig(), options) == ([], {})

    assert sizes == [3.0, 6.0][:count]


def test_other_shapes_of_the_triangle_do_not_double_it(classic):
    """One structure once had up to five names, and some of them pointed the other way."""
    rows = classic(bars_through(TRIANGLE))["patterns"]

    assert [(row["name"], row["direction"]) for row in rows] == [("Ascending Triangle", "bullish")]
    assert np.isclose(rows[0]["target_price"] - rows[0]["trigger_price"], 15.0)
