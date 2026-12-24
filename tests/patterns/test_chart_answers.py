"""Answers of the tool for chart patterns, from made-up bars to the finished rows."""

from __future__ import annotations

import numpy as np
import pytest

from mtdata.core import patterns as core_patterns
from mtdata.core.patterns_requests import PatternsDetectRequest
from tests.patterns._bars import bars_through, random_bars
from tests.patterns.test_chart_shapes import DOUBLE_TOP, RECTANGLE, TRIANGLE
from tests.patterns.test_wave_answers import FORECAST_WORDS, all_keys, atr_of, time_of

BROKEN = [*DOUBLE_TOP[:-1], (105, 98.0), (110, 98.5)]


@pytest.fixture
def classic(ask):
    return lambda frame, **request: ask({"H1": frame}, mode="classic", timeframe="H1", **request)


def test_a_forming_pattern_tells_what_completes_and_what_ends_it(classic):
    frame = bars_through(DOUBLE_TOP)
    answer = classic(frame)
    row, = answer["top_patterns"]
    atr = atr_of(frame)

    assert answer["n_patterns"] == 1 and answer["current_price"] == 101.0 and answer["searched_bars"] == 101
    assert row == {
        "name": "Double Top",
        "direction": "bearish",
        "status": "forming",
        "start_date": time_of(frame, 40),
        "end_date": time_of(frame, 80),
        "trigger_price": 100.0,
        "target_price": 95.0,
        "invalidation_price": pytest.approx(105.0 + 105.0 / 101.0 * atr / 2, abs=0.001),
        "distance_atr": round(1.0 / atr, 1),
    }


def test_full_detail_adds_the_turning_points_and_when_the_pattern_was_known(classic):
    frame = bars_through(DOUBLE_TOP)
    row, = classic(frame, detail="full", include_series=True)["patterns"]

    assert (row["start_index"], row["end_index"], row["confirmed_at_index"]) == (40, 80, 84)
    assert row["confirmation_date"] == time_of(frame, 84, closed=True)
    assert [(point["label"], point["index"], point["price"]) for point in row["points"]] == [
        ("top", 40, 105.0), ("neckline", 60, 100.0), ("top", 80, 105.0),
    ]


def test_patterns_that_broke_out_are_counted_and_shown_on_request(classic):
    frame = bars_through(BROKEN)
    usual, asked = classic(frame), classic(frame, include_completed=True)
    row, = asked["top_patterns"]

    assert usual["n_patterns"] == 0 and usual["top_patterns"] == [] and usual["completed_patterns_hidden"] == 1
    assert usual["note"].startswith("No forming chart patterns in the 111 H1 bars searched.")
    assert (row["status"], row["breakout_date"], row["bars_since_breakout"]) == (
        "completed", time_of(frame, 99, closed=True), 11,
    )
    assert "completed_patterns_hidden" not in asked and "note" not in asked


def test_a_shape_that_can_break_both_ways_shows_its_two_lines(classic):
    row, = classic(bars_through(RECTANGLE))["top_patterns"]

    assert (row["name"], row["direction"], row["support"], row["resistance"]) == ("Rectangle", "neutral", 100.0, 105.0)
    assert not {"trigger_price", "target_price", "invalidation_price"} & set(row)


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
def test_the_latest_event_comes_first(classic, detail):
    """Rows were once ranked by a score that said nothing about what followed."""
    answer = classic(random_bars(400, 2), detail=detail, include_completed=True, config={"scan_historical": True}, top_k=5)
    rows = answer["patterns" if detail in ("standard", "full") else "top_patterns"]
    finished = [row["status"] in ("target_reached", "invalidated", "expired") for row in rows]
    events = [row.get("breakout_date") or row["end_date"] for row, is_finished in zip(rows, finished) if not is_finished]

    assert len(rows) == (answer["n_patterns"] if detail == "full" else 5)
    assert finished == sorted(finished) and events == sorted(events, reverse=True)
    assert [("distance_atr" in row) for row in rows] == [not is_finished for is_finished in finished]


# ── How much history is searched ─────────────────────────────────────────


@pytest.mark.parametrize("mode", ["classic", "all"])
def test_a_longer_lookback_keeps_prices_and_dates_of_the_same_patterns(ask, mode):
    """Beyond 1,500 bars targets and stops once came from bars far in the past."""
    frame = random_bars(2_000, 11)
    answers = [
        ask({"H1": bars}, mode=mode, timeframe="H1", lookback=len(bars), detail="full", include_completed=True)
        for bars in (frame.iloc[-1_500:].reset_index(drop=True), frame)
    ]
    short, long = ((answer if mode == "classic" else answer["classic"])["patterns"] for answer in answers)

    assert len(short) > 1
    for key in ("name", "status", "start_date", "breakout_date", "trigger_price", "target_price", "distance_atr"):
        assert [row.get(key) for row in short] == [row.get(key) for row in long]
    assert [row["end_index"] + 500 for row in short] == [row["end_index"] for row in long]
    assert "warnings" not in answers[0]
    assert answers[1]["warnings"] == [
        "Only the newest 1500 bars were searched for chart patterns: max_bars in config limits them."
    ]


@pytest.mark.parametrize(
    "options, loaded",
    [({"lookback": 200}, 200), ({"lookback": 5_000}, 1_500), ({"lookback": 5_000, "config": {"max_bars": 400}}, 400)],
)
def test_no_more_bars_are_loaded_than_are_searched(monkeypatch, options, loaded):
    asked = []

    def fetch(symbol, timeframe, limit, denoise, **_):
        asked.append(limit)
        return random_bars(limit, 1), None

    monkeypatch.setattr(core_patterns, "ensure_mt5_connection_or_raise", lambda: None)
    monkeypatch.setattr(core_patterns, "_fetch_pattern_data", fetch)
    request = PatternsDetectRequest(symbol="EURUSD", mode="classic", **options)
    answer = core_patterns.patterns_detect(request=request, __cli_raw=True)

    assert asked == [loaded] and answer["searched_bars"] == loaded


@pytest.mark.parametrize("mode", ["classic", "all"])
def test_a_lookback_beyond_the_history_leaves_nothing_out(ask, mode):
    """The answer once said that only 1,500 bars had been searched, although there were no more."""
    answer = ask({"H1": bars_through([(0, 5.0), (199, 5.0)])}, mode=mode, timeframe="H1", lookback=5_000)

    assert "warnings" not in answer
    if mode == "classic":
        assert answer["note"] == "No forming chart patterns in the 200 H1 bars searched."


def test_too_few_bars_are_an_error_that_says_how_many_are_needed(ask, classic):
    """The answer once said that nothing was found, although nothing had been searched."""
    answer = classic(random_bars(99, 1))
    scan = ask({"W1": random_bars(99, 1, timeframe="W1")}, mode="all", timeframe="W1")

    assert answer["success"] is False
    assert answer["error"] == (
        "Chart patterns need at least 100 bars, got 99. "
        "Use a longer lookback or time window, or a shorter timeframe."
    )
    assert scan["success"] is True and scan["partial_failure"] is True
    assert scan["failed_items"] == [{"section": "classic", "timeframe": "W1", "error": answer["error"]}]


# ── Settings ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("config", [{"swing_atr": -1}, {"max_consolidation_bars": 0}, {"tolerance_atr": 2.0}])
def test_a_senseless_setting_is_an_error(ask, classic, config):
    answer = classic(random_bars(150, 1), config=config)
    scan = ask({"H1": random_bars(150, 1)}, mode="all", timeframe="H1", config={"classic": config})

    assert answer["success"] is False and answer["error_code"] == "invalid_parameter"
    assert answer["error"].startswith(f"Invalid classic config: {next(iter(config))} must be")
    assert set(scan["errors"]) == {"classic"}


@pytest.mark.parametrize("key", ["min_r2", "calibrate_confidence", "use_volume_confirmation", "ensemble_weights"])
def test_removed_settings_are_refused(classic, key):
    assert classic(random_bars(150, 1), config={key: 1})["error"] == f"Invalid config key(s): ['{key}']"


# ── All modes ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("newest, status", [(103.0, "forming"), (105.5, None)])
def test_a_scan_of_all_modes_checks_daily_patterns_against_the_newest_price(ask, newest, status):
    """The last daily close can be a day old, and the tops may have been passed since."""
    daily = bars_through(DOUBLE_TOP, timeframe="D1")
    recent = bars_through([(0, 101.0), (20, newest)], timeframe="M30")
    recent["time"] += 120 * 86400
    frames = {"M30": recent, "D1": daily, **dict.fromkeys(("H1", "H4", "W1"), "No data")}
    answer = ask(frames, mode="all")
    rows = [row for row in answer["classic"]["patterns"] if row["timeframe"] == "D1"]

    assert answer["current_price"] == newest
    assert [row["status"] for row in rows] == ([] if status is None else [status])
    assert all(row["distance_atr"] == round((newest - 100.0) / atr_of(daily), 1) for row in rows)


def test_a_scan_of_all_modes_has_the_same_rows_as_the_mode_alone(ask, classic):
    frame = bars_through(BROKEN)
    alone = classic(frame, include_completed=True)["top_patterns"]
    section = ask({"H1": frame}, mode="all", timeframe="H1", include_completed=True)["classic"]

    assert section["patterns"] == [{"timeframe": "H1", **row} for row in alone]
    assert ask({"H1": frame}, mode="all", timeframe="H1")["classic"] == {
        "n_patterns": 0, "completed_patterns_hidden": 1, "patterns": [],
    }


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
    assert answer["note"] == (
        "No forming chart patterns in the 200 H1 bars searched. A longer lookback covers more history."
    )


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
        row, = classic(frame, config=config)["top_patterns"]
        assert (row["name"], row["status"], row["trigger_price"]) == ("Double Bottom", "forming", 110.5)


@pytest.mark.parametrize("flag, count", [("false", 1), ("true", 2)])
def test_a_larger_swing_size_sees_only_the_larger_shapes(monkeypatch, flag, count):
    """The setting once scaled a limit by name and would have stopped working with the new limits."""
    sizes = []
    monkeypatch.setattr(
        core_patterns, "_format_chart_patterns", lambda df, cfg, price=None: sizes.append(cfg.swing_atr) or []
    )
    options = {"native_multiscale": flag, "native_scale_factors": [1.0, 2.0]}
    assert core_patterns._run_classic_engine("native", "EURUSD", None, core_patterns._ClassicCfg(), options) == ([], None)

    assert sizes == [3.0, 6.0][:count]


def test_other_shapes_of_the_triangle_do_not_double_it(classic):
    """One structure once had up to five names, and some of them pointed the other way."""
    rows = classic(bars_through(TRIANGLE))["top_patterns"]

    assert [(row["name"], row["direction"]) for row in rows] == [("Ascending Triangle", "bullish")]
    assert np.isclose(rows[0]["target_price"] - rows[0]["trigger_price"], 15.0)
