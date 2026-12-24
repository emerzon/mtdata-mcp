"""Answers of the tool for the modes that name swings, from made-up bars to the finished rows."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mtdata.core import patterns as core_patterns
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.patterns.common import median_atr_share, ohlc_arrays
from mtdata.utils.freshness import completed_bar_freshness_fields
from tests.patterns._bars import WAVES, bars_through, random_bars

# A bullish ABCD that completes at 130 in bar 80, with its first target at 149.1
ABCD = [(0, 175.0), (20, 200.0), (40, 150.0), (60, 180.0), (80, 130.0)]
# A wide ABCD that is still open, and a small one inside its rise that has met its target
TWO_ABCD = [
    (0, 175.0), (60, 200.0), (120, 150.0), (180, 180.0), (240, 130.0),
    (264, 147.0), (274, 139.0), (280, 144.0), (290, 136.0), (300, 142.0),
]


@pytest.fixture
def ask(monkeypatch):
    """Ask the tool about ``{timeframe: bars}``; a text in place of bars is the error of the broker.

    ``freshness`` is what the answer says about the age of the bars. The real one depends on the day of the test.
    """

    def _ask(frames, freshness=None, **request):
        def fetch(symbol, timeframe, limit, denoise, **_):
            frame = frames[timeframe]
            return (None, {"error": frame}) if isinstance(frame, str) else (frame, None)

        monkeypatch.setattr(core_patterns, "ensure_mt5_connection_or_raise", lambda: None)
        monkeypatch.setattr(core_patterns, "_fetch_pattern_data", fetch)
        monkeypatch.setattr(core_patterns, "completed_bar_freshness_fields", lambda *_, **__: dict(freshness or {}))
        request = PatternsDetectRequest(symbol="EURUSD", **request)
        return core_patterns.patterns_detect(request=request, __cli_raw=True)

    return _ask


def time_of(frame, index, *, closed=False):
    epoch = float(frame["time"].iloc[index]) + (float(frame["time"].iloc[1] - frame["time"].iloc[0]) if closed else 0)
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def atr_of(frame):
    """Usual range of a bar at the last close."""
    return median_atr_share(*ohlc_arrays(frame)[1:]) * float(frame["close"].iloc[-1])


def all_keys(value):
    if isinstance(value, dict):
        return set(value).union(*(all_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(all_keys(item) for item in value))
    return set()


# ── Elliott ──────────────────────────────────────────────────────────────


def test_an_old_impulse_says_how_long_ago_it_was_confirmed(ask):
    """Every count once claimed to be confirmed 0 bars ago."""
    frame = bars_through(WAVES)
    answer = ask({"H1": frame}, mode="elliott", timeframe="H1", detail="full")
    correction, impulse = answer["patterns"]
    turned = next(bar for bar in range(75, 131) if frame["low"][bar] <= 125.0 - answer["swing_size"])

    assert answer["n_patterns"] == 2
    assert {key: impulse[key] for key in impulse if key != "points"} == {
        "name": "Impulse",
        "direction": "up",
        "status": "confirmed",
        "start_date": time_of(frame, 12),
        "start_price": 90.0,
        "end_date": time_of(frame, 74),
        "end_price": 125.0,
        "bars_since_confirmation": 130 - turned,
        "confirmed_at_index": turned,
    }
    assert 50 < impulse["bars_since_confirmation"] < 55
    assert (correction["name"], correction["direction"], correction["end_price"]) == ("Correction", "down", 100.0)


def test_full_detail_lists_every_point_with_the_close_of_the_bar_that_confirmed_it(ask):
    """The opening time of that bar would be one bar before the turn was known."""
    frame = bars_through(WAVES)
    _, impulse = ask({"H1": frame}, mode="elliott", timeframe="H1", detail="full")["patterns"]

    assert [(point["label"], point["index"], point["price"]) for point in impulse["points"]] == [
        ("0", 12, 90.0), ("1", 24, 102.0), ("2", 32, 95.0), ("3", 50, 118.0), ("4", 60, 108.0), ("5", 74, 125.0),
    ]
    assert impulse["points"][-1]["date"] == time_of(frame, 74)
    assert impulse["points"][-1]["confirmation_date"] == time_of(frame, impulse["confirmed_at_index"], closed=True)


@pytest.mark.parametrize("seed", range(3))
def test_points_alternate_and_are_confirmed_after_they_happened(ask, seed):
    answer = ask({"H1": random_bars(1500, seed)}, mode="elliott", timeframe="H1", detail="full")

    assert answer["n_patterns"] > 5
    for row in answer["patterns"]:
        points = row["points"]
        ups = [later["price"] > earlier["price"] for earlier, later in zip(points, points[1:])]
        assert all(ups[::2]) != all(ups[1::2]) and len(set(ups[::2])) == len(set(ups[1::2])) == 1
        assert ups[0] is (row["direction"] == "up")
        assert all(point["confirmation_date"] is None or point["confirmation_date"] > point["date"] for point in points)


@pytest.mark.parametrize("detail", ["summary", "compact", "standard"])
def test_short_answers_have_the_same_rows_without_the_points(ask, detail):
    answer = ask({"H1": bars_through(WAVES)}, mode="elliott", timeframe="H1", detail=detail, top_k=1)
    rows = answer["patterns" if detail == "standard" else "top_patterns"]

    assert answer["n_patterns"] == 2 and answer["patterns_shown"] == 1
    assert [set(row) for row in rows] == [
        {"name", "direction", "status", "start_date", "start_price", "end_date", "end_price", "bars_since_confirmation"}
    ]
    assert rows[0]["name"] == "Correction"
    assert answer["current_price"] == 108.0


def test_a_running_wave_is_developing_and_has_no_confirmation(ask):
    row, = ask({"H1": bars_through(WAVES).iloc[:76]}, mode="elliott", timeframe="H1", detail="full")["patterns"]

    assert row["status"] == "developing"
    assert "bars_since_confirmation" not in row and "confirmed_at_index" not in row
    assert row["points"][-1]["confirmation_date"] is None


@pytest.mark.parametrize("timeframe", ["W1", "MN1", "D1", "M5"])
def test_waves_are_found_on_every_timeframe(ask, timeframe):
    """A limit in days once allowed 15 weekly bars per pattern, too few for any wave count."""
    answer = ask({timeframe: bars_through(WAVES, timeframe=timeframe)}, mode="elliott", timeframe=timeframe)

    assert [row["name"] for row in answer["top_patterns"]] == ["Correction", "Impulse"]
    assert "note" not in answer


def test_a_scan_shows_every_timeframe_before_a_second_row_of_one(ask):
    frames = {timeframe: bars_through(WAVES, timeframe=timeframe) for timeframe in ("H1", "H4", "D1")}
    answer = ask(frames, mode="elliott")

    assert answer["timeframe"] == "ALL"
    assert answer["n_patterns"] == 6 and answer["patterns_shown"] == 3
    assert [(row["timeframe"], row["name"]) for row in answer["top_patterns"]] == [
        ("D1", "Correction"), ("H4", "Correction"), ("H1", "Correction"),
    ]
    assert [(row["timeframe"], row["n_patterns"], row["searched_bars"]) for row in answer["timeframe_findings"]] == [
        ("H1", 2, 131), ("H4", 2, 131), ("D1", 2, 131),
    ]


def test_the_scanned_timeframes_can_be_chosen(ask):
    frames = {timeframe: bars_through(WAVES, timeframe=timeframe) for timeframe in ("M15", "H4")}
    answer = ask(frames, mode="elliott", config={"scan_timeframes": "m15,H4"})

    assert [row["timeframe"] for row in answer["timeframe_findings"]] == ["M15", "H4"]


def test_a_scan_lists_each_row_once_in_full_detail(ask):
    frames = {timeframe: bars_through(WAVES, timeframe=timeframe) for timeframe in ("H1", "H4", "D1")}
    answer = ask(frames, mode="elliott", detail="full")

    assert len(answer["patterns"]) == 6
    assert "patterns" not in all_keys(answer["timeframe_findings"])


def test_a_scan_goes_on_without_a_timeframe_that_fails(ask):
    frames = {"H1": bars_through(WAVES), "H4": "No data", "D1": bars_through(WAVES, timeframe="D1")}
    answer = ask(frames, mode="elliott")

    assert answer["success"] is True and answer["n_patterns"] == 4
    assert answer["failed_timeframes"] == {"H4": "No data"}
    failed = ask(dict.fromkeys(frames, "No data"), mode="elliott")
    assert failed["success"] is False and set(failed["failed_timeframes"]) == {"H1", "H4", "D1"}


@pytest.mark.parametrize("timeframe", ["H1", None])
def test_a_history_that_is_too_short_is_named_with_and_without_a_timeframe(ask, timeframe):
    frames = {name: bars_through(WAVES, timeframe=name) for name in ("H1", "H4", "D1")}
    answer = ask(frames, mode="elliott", timeframe=timeframe)

    assert answer["recommended_min_bars"] == 150
    assert answer["data_quality"]["status"] == "insufficient_history"
    assert "short history misses many" in answer["data_quality"]["note"]


def test_an_empty_answer_names_the_bars_that_were_searched(ask):
    frame = bars_through([(0, 100.0), (199, 150.0)])
    answer = ask({"H1": frame}, mode="elliott", timeframe="H1", lookback=500)

    assert answer["n_patterns"] == 0 and answer["searched_bars"] == 200
    assert answer["note"] == "No Elliott waves in the 200 H1 bars searched. A longer lookback covers more history."


def test_prices_have_the_digits_of_the_symbol(ask):
    frame = bars_through([(bar, price / 97.0) for bar, price in WAVES])
    frame.attrs["price_digits"] = 3
    answer = ask({"H1": frame}, mode="elliott", timeframe="H1")

    assert answer["price_precision"] == 3
    assert answer["current_price"] == round(108.0 / 97.0, 3)
    assert answer["top_patterns"][1]["start_price"] == round(90.0 / 97.0, 3)


def test_warnings_about_the_bars_reach_the_answer(ask):
    frame = bars_through(WAVES)
    frame.attrs["warnings"] = ["Two bars are missing."]

    assert ask({"H1": frame}, mode="elliott", timeframe="H1")["warnings"] == ["Two bars are missing."]
    scan = ask({"H1": frame, "H4": frame, "D1": frame}, mode="elliott")
    assert scan["warnings"] == ["H1: Two bars are missing.", "H4: Two bars are missing.", "D1: Two bars are missing."]


def test_a_series_can_be_added_to_look_up_the_points(ask):
    answer = ask({"H1": bars_through(WAVES)}, mode="elliott", timeframe="H1", detail="full", include_series=True)
    _, impulse = answer["patterns"]

    assert [answer["series_close"][point["index"]] for point in impulse["points"]] == [90, 102, 95, 118, 108, 125]
    assert answer["series_time"][74] == impulse["end_date"]


@pytest.mark.parametrize("key", ["scale_mode", "min_prominence_pct", "scan_min_distances", "recent_bars", "top_k"])
def test_settings_without_effect_are_rejected(ask, key):
    answer = ask({"H1": bars_through(WAVES)}, mode="elliott", timeframe="H1", config={key: 3})

    assert answer["error"] == f"Invalid config key(s): ['{key}']"


def test_the_swing_size_can_be_chosen(ask):
    frame = bars_through(WAVES)
    usual = ask({"H1": frame}, mode="elliott", timeframe="H1")
    larger = ask({"H1": frame}, mode="elliott", timeframe="H1", config={"swing_atr": 14})

    atr = atr_of(frame)

    assert usual["atr"] == pytest.approx(atr, rel=0.01)
    assert usual["swing_size"] == pytest.approx(3 * atr, rel=0.01)
    assert larger["swing_size"] == pytest.approx(14 * atr, rel=0.01) and larger["n_patterns"] == 0
    assert ask({"H1": frame}, mode="elliott", timeframe="H1", config={"swing_atr": 0})["error"].startswith(
        "Invalid Elliott config: swing_atr"
    )


# ── Harmonic ─────────────────────────────────────────────────────────────


def test_an_open_harmonic_pattern_measures_its_levels_from_the_last_close(ask):
    """The completion price was once called entry, although nobody could trade it when the pattern was shown."""
    frame = bars_through([*ABCD, (84, 134.0)])
    answer = ask({"H1": frame}, mode="harmonic", timeframe="H1", config={"pattern_types": "abcd"})
    row, = answer["top_patterns"]
    atr = atr_of(frame)

    assert answer["current_price"] == 134.0
    assert row == {
        "name": "ABCD",
        "direction": "bullish",
        "status": "unconfirmed",
        "start_date": time_of(frame, 20),
        "end_date": time_of(frame, 80),
        "completion_price": 130.0,
        "target_price": 149.1,
        "invalidation_price": pytest.approx(130.0 - 130.0 / 134.0 * atr / 2),
        "age_bars": 4,
        "target_distance_atr": round((149.1 - 134.0) / atr, 1),
        "invalidation_distance_atr": round((134.0 - 130.0 + atr / 2) / atr, 1),
    }


def test_a_finished_harmonic_pattern_has_no_distances_and_follows_the_open_ones(ask):
    rows = ask({"H1": bars_through(TWO_ABCD)}, mode="harmonic", timeframe="H1", config={"pattern_types": "abcd"})
    wide, small = rows["top_patterns"]

    assert (wide["completion_price"], wide["status"]) == (130.0, "completed")
    assert (small["completion_price"], small["status"]) == (136.0, "target_reached")
    assert small["end_date"] > wide["end_date"]
    assert "target_distance_atr" in wide and "target_distance_atr" not in small


def test_full_detail_of_a_harmonic_pattern_adds_ratios_zone_and_points(ask):
    frame = bars_through([*ABCD, (84, 134.0)])
    row, = ask(
        {"H1": frame}, mode="harmonic", timeframe="H1", detail="full", config={"pattern_types": "abcd"}
    )["patterns"]

    assert row["ratios"] == {"BC/AB": 0.6, "CD/BC": 1.667, "CD/AB": 1.0}
    assert row["expected_ratios"]["CD/AB"] == [0.9, 1.2]
    assert row["zone_low"] < 130.0 < row["zone_high"]
    assert row["target_price_2"] == 160.9
    assert [(point["label"], point["price"]) for point in row["points"]] == [("A", 200), ("B", 150), ("C", 180), ("D", 130)]


def test_a_harmonic_request_without_a_timeframe_uses_hourly_bars(ask):
    answer = ask({"H1": bars_through([*ABCD, (84, 134.0)])}, mode="harmonic")

    assert answer["timeframe"] == "H1" and answer["searched_bars"] == 85
    assert answer["recommended_min_bars"] == 120
    assert ask({"H1": "No data"}, mode="harmonic")["error"] == "No data"


def test_an_empty_harmonic_answer_names_the_bars_that_were_searched(ask):
    answer = ask({"H1": bars_through([(0, 100.0), (199, 150.0)])}, mode="harmonic")

    assert answer["note"] == "No harmonic patterns in the 200 H1 bars searched. A longer lookback covers more history."


# ── Fractal levels ───────────────────────────────────────────────────────


def test_the_nearest_unbroken_levels_come_first_on_both_sides(ask):
    """The rows were once ranked by how far a level stood out, so the nearest one was missing in 3 of 4 answers."""
    frame = bars_through(WAVES)
    frame.loc[102, "high"] = 126.0  # the newer high is further away than the one at 125
    answer = ask({"H1": frame}, mode="fractal", timeframe="H1", top_k=2)

    assert answer["current_price"] == 108.0
    assert [(row["name"], row["level_price"]) for row in answer["top_patterns"]] == [
        ("resistance", 125.0), ("resistance", 126.0), ("support", 100.0), ("support", 95.0),
    ]
    assert {row["status"] for row in answer["top_patterns"]} == {"active"}
    assert answer["broken_levels_hidden"] > 0


def test_a_level_tells_its_distance_and_when_it_was_known(ask):
    frame = bars_through(WAVES)
    atr = atr_of(frame)
    row, *_ = ask({"H1": frame}, mode="fractal", timeframe="H1", detail="full")["patterns"]

    assert row == {
        "name": "support",
        "status": "active",
        "level_price": 100.0,
        "distance_atr": round(8.0 / atr, 1),
        "date": time_of(frame, 121),  # opens at the low that bar 120 closed at
        "bars_since_confirmation": 7,
        "index": 121,
        "confirmation_date": time_of(frame, 123, closed=True),
    }


def test_broken_levels_follow_on_request_with_the_close_that_broke_them(ask):
    frame = bars_through(WAVES)
    answer = ask({"H1": frame}, mode="fractal", timeframe="H1", detail="full", include_completed=True)
    broken = [row for row in answer["patterns"] if row["status"] == "broken"]
    breaks = [row["bars_since_breakout"] for row in broken]

    assert "broken_levels_hidden" not in answer
    assert answer["patterns"][-len(broken):] == broken and breaks == sorted(breaks)
    first_wave = next(row for row in broken if row["level_price"] == 102.0)
    crossed = next(bar for bar in range(27, 131) if frame["close"][bar] > 102.0)
    assert first_wave["name"] == "resistance"
    assert first_wave["breakout_date"] == time_of(frame, crossed, closed=True)
    assert first_wave["bars_since_breakout"] == 130 - crossed
    short = ask({"H1": frame}, mode="fractal", timeframe="H1", include_completed=True, top_k=1)["top_patterns"]
    assert [row["status"] for row in short] == ["active", "active", "broken"]


# ── All modes ────────────────────────────────────────────────────────────


@pytest.fixture
def ask_all(ask, monkeypatch):
    monkeypatch.setattr(core_patterns, "_detect_candlestick_patterns", lambda **_: {"data": []})
    return lambda frames, **request: ask(frames, mode="all", **request)


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
@pytest.mark.parametrize("mode", ["harmonic", "elliott", "fractal"])
def test_a_scan_of_all_modes_has_the_same_rows_as_the_mode_alone(ask, ask_all, mode, detail):
    frame = bars_through([*WAVES, (150, 88.0), (165, 96.0)])
    answer = ask_all({"H1": frame}, timeframe="H1", detail=detail)
    alone = ask({"H1": frame}, mode=mode, timeframe="H1", detail=detail)

    assert answer["current_price"] == 96.0
    assert answer[mode]["n_patterns"] == alone["n_patterns"] >= 1
    assert answer[mode]["patterns"] == [
        {"timeframe": "H1", **row} for row in alone["top_patterns" if detail == "compact" else "patterns"]
    ]


def test_a_summary_of_all_modes_counts_the_rows_of_each(ask_all):
    answer = ask_all({"H1": bars_through(WAVES)}, timeframe="H1", detail="summary", top_k=1)

    assert answer["section_counts"]["elliott"] == 2 and answer["section_counts"]["fractal"] > 2
    assert answer["current_price"] == 108.0
    assert not {"harmonic", "elliott", "fractal"} & set(answer)


def test_a_level_of_several_timeframes_is_listed_once_for_the_largest(ask_all):
    """All timeframes have the same bars here. The last close comes from the bars that reach furthest."""
    frames = {name: bars_through(WAVES, timeframe=name) for name in ("M30", "H1", "H4", "D1", "W1")}
    frames["W1"].loc[130, ["high", "close"]] = 121.0
    answer = ask_all(frames, top_k=2)

    assert answer["current_price"] == 121.0
    assert [(row["timeframe"], row["name"], row["level_price"]) for row in answer["fractal"]["patterns"]] == [
        ("W1", "resistance", 125.0), ("W1", "support", 100.0), ("W1", "support", 95.0),
    ]


@pytest.mark.parametrize(
    "newest, status", [(140.0, "unconfirmed"), (150.0, "target_reached"), (125.0, "invalidated")]
)
def test_a_scan_of_all_modes_measures_every_timeframe_from_the_newest_close(ask_all, newest, status):
    """The last daily close can be a day old. Distances once ran from there, beside a newer current_price."""
    daily = bars_through([*ABCD, (84, 134.0)], timeframe="D1")
    recent = bars_through([(0, 134.0), (10, newest)], timeframe="M30")
    recent["time"] += 90 * 86400
    frames = {"M30": recent, "D1": daily, **dict.fromkeys(("H1", "H4", "W1"), "No data")}
    answer = ask_all(frames, detail="full", config={"harmonic": {"pattern_types": "abcd"}})
    pattern, = answer["harmonic"]["patterns"]
    levels = [row for row in answer["fractal"]["patterns"] if row["timeframe"] == "D1"]
    atr = atr_of(daily)

    assert answer["current_price"] == newest
    assert pattern["status"] == status
    assert pattern.get("target_distance_atr") == (round((149.1 - newest) / atr, 1) if status == "unconfirmed" else None)
    assert levels
    assert all(row["distance_atr"] == round(abs(row["level_price"] - newest) / atr, 1) for row in levels)


# ── No answer reads like a forecast ──────────────────────────────────────

FORECAST_WORDS = {
    "confidence", "match_score", "pattern_confidence", "structural_score", "template_fit", "bias", "signal_bias",
    "pattern_status", "review_recommended", "suggested_review", "dominant_direction", "signal_eligible", "calibration",
    "confidence_basis", "bias_scope", "lifecycle", "blocker", "entry_price", "reference_price",
}


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
@pytest.mark.parametrize("mode", ["elliott", "harmonic", "fractal"])
def test_wave_answers_hold_no_score_and_no_suggestion(ask, mode, detail):
    """The moves after 13,815 wave counts went their way in half of the cases, whatever the score."""
    answer = ask({"H1": bars_through([*WAVES, (150, 88.0), (165, 96.0)])}, mode=mode, timeframe="H1", detail=detail)

    assert answer["n_patterns"] > 0
    assert not all_keys(answer) & FORECAST_WORDS
    assert answer["is_signal"] is False


@pytest.mark.parametrize("mode", ["elliott", "harmonic", "fractal"])
def test_flat_prices_are_an_empty_answer_and_no_error(ask, mode):
    answer = ask({"H1": bars_through([(0, 5.0), (199, 5.0)])}, mode=mode, timeframe="H1")

    assert answer["n_patterns"] == 0 and "in the 200 H1 bars searched" in answer["note"]


def test_a_closed_market_does_not_hide_why_an_answer_is_empty(ask):
    """On weekends the note about the closed market replaced the one about the searched bars."""
    saturday = datetime(2026, 12, 26, 12, tzinfo=timezone.utc).timestamp()
    closed = completed_bar_freshness_fields("EURUSD", "H1", saturday - 15 * 3600, now_epoch=saturday)
    answer = ask({"H1": bars_through([(0, 5.0), (199, 5.0)])}, mode="elliott", timeframe="H1", freshness=closed)

    assert closed["note"] == "Market is closed; showing the latest completed session bar."
    assert answer["note"] == (
        "No Elliott waves in the 200 H1 bars searched. A longer lookback covers more history. " + closed["note"]
    )
