"""Answers of the tool for the modes that name swings, from made-up bars to the finished rows."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from mtdata.core import patterns_use_cases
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


def test_an_old_impulse_says_how_long_ago_it_ended_and_when_it_was_confirmed(ask):
    """Every count once claimed to be recent, and confirmed 0 bars ago."""
    frame = bars_through(WAVES)
    answer = ask({"H1": frame}, mode="elliott", timeframe="H1", detail="full")
    correction, impulse = answer["patterns"]
    turned = next(bar for bar in range(75, 131) if frame["low"][bar] <= 125.0 * (1 - 3 * atr_of(frame) / 108.0))

    assert answer["n_patterns"] == 2
    assert {key: impulse[key] for key in impulse if key != "points"} == {
        "name": "Impulse",
        "direction": "up",
        "status": "confirmed",
        "start_date": time_of(frame, 12),
        "end_date": time_of(frame, 74),
        "age_bars": 56,
        "start_price": 90.0,
        "end_price": 125.0,
        "confirmation_date": time_of(frame, turned, closed=True),
    }
    assert (correction["name"], correction["direction"], correction["end_price"]) == ("Correction", "down", 100.0)


def test_full_detail_lists_every_point_with_the_close_of_the_bar_that_confirmed_it(ask):
    """The opening time of that bar would be one bar before the turn was known."""
    frame = bars_through(WAVES)
    _, impulse = ask({"H1": frame}, mode="elliott", timeframe="H1", detail="full")["patterns"]

    assert [(point["label"], point["date"], point["price"]) for point in impulse["points"]] == [
        (label, time_of(frame, bar), price) for label, (bar, price) in zip("012345", WAVES[1:7])
    ]
    assert impulse["points"][-1]["confirmation_date"] == impulse["confirmation_date"] > time_of(frame, 74)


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


@pytest.mark.parametrize("detail", ["compact", "standard"])
def test_short_answers_have_the_same_rows_without_the_points(ask, detail):
    answer = ask({"H1": bars_through(WAVES)}, mode="elliott", timeframe="H1", detail=detail, top_k=1)
    row, = answer["patterns"]

    assert answer["n_patterns"] == 2 and answer["patterns_shown"] == 1
    assert list(row) == ["name", "direction", "status", "start_date", "end_date", "age_bars", "start_price", "end_price"]
    assert row["name"] == "Correction" and answer["last_close"] == 108.0


def test_a_running_wave_is_developing_and_has_no_confirmation(ask):
    row, = ask({"H1": bars_through(WAVES).iloc[:76]}, mode="elliott", timeframe="H1", detail="full")["patterns"]

    assert row["status"] == "developing"
    assert row["confirmation_date"] is row["points"][-1]["confirmation_date"] is None


@pytest.mark.parametrize("timeframe", ["W1", "MN1", "D1", "M5"])
def test_waves_are_found_on_every_timeframe(ask, timeframe):
    """A limit in days once allowed 15 weekly bars per pattern, too few for any wave count."""
    answer = ask({timeframe: bars_through(WAVES, timeframe=timeframe)}, mode="elliott", timeframe=timeframe)

    assert [row["name"] for row in answer["patterns"]] == ["Correction", "Impulse"]
    assert "note" not in answer


def test_a_scan_shows_every_timeframe_before_a_second_row_of_one(ask):
    frames = {timeframe: bars_through(WAVES, timeframe=timeframe) for timeframe in ("H1", "H4", "D1")}
    answer = ask(frames, mode="elliott")

    assert "timeframe" not in answer
    assert answer["n_patterns"] == 6 and answer["patterns_shown"] == 3
    assert [(row["timeframe"], row["name"]) for row in answer["patterns"]] == [
        ("D1", "Correction"), ("H4", "Correction"), ("H1", "Correction"),
    ]
    assert [(row["timeframe"], row["elliott"], row["searched_bars"]) for row in answer["timeframes"]] == [
        ("H1", 2, 131), ("H4", 2, 131), ("D1", 2, 131),
    ]


def test_the_scanned_timeframes_can_be_chosen(ask):
    """Of more than three, the others were once left out without a word."""
    frames = {timeframe: bars_through(WAVES, timeframe=timeframe) for timeframe in ("M15", "M30", "H4", "D1")}
    answer = ask(frames, mode="elliott", config={"scan_timeframes": "m15,M30,H4,D1,H4"})

    assert [row["timeframe"] for row in answer["timeframes"]] == ["M15", "M30", "H4", "D1"]


def test_a_scan_lists_each_row_once_in_full_detail(ask):
    frames = {timeframe: bars_through(WAVES, timeframe=timeframe) for timeframe in ("H1", "H4", "D1")}
    answer = ask(frames, mode="elliott", detail="full")

    assert len(answer["patterns"]) == 6
    assert "patterns" not in all_keys(answer["timeframes"])


def test_a_scan_goes_on_without_a_timeframe_that_fails(ask):
    frames = {"H1": bars_through(WAVES), "H4": "No data", "D1": bars_through(WAVES, timeframe="D1")}
    answer = ask(frames, mode="elliott")

    assert answer["success"] is True and answer["n_patterns"] == 4
    assert answer["failed_items"] == [{"timeframe": "H4", "error": "No data"}]
    failed = ask(dict.fromkeys(frames, "No data"), mode="elliott")
    assert failed["success"] is False and failed["error"] == "No data"


def test_an_empty_answer_names_the_bars_that_were_searched(ask):
    frame = bars_through([(0, 100.0), (199, 150.0)])
    answer = ask({"H1": frame}, mode="elliott", timeframe="H1", lookback=200)

    assert answer["n_patterns"] == 0 and answer["searched_bars"] == 200
    assert answer["note"] == "No Elliott waves in the searched bars."


def test_prices_have_the_digits_of_the_symbol(ask, monkeypatch):
    frame = bars_through([(bar, price / 97.0) for bar, price in WAVES])
    monkeypatch.setattr(patterns_use_cases, "get_symbol_info_cached", lambda _symbol: SimpleNamespace(digits=3))
    answer = ask({"H1": frame}, mode="elliott", timeframe="H1")

    assert answer["last_close"] == round(108.0 / 97.0, 3)
    assert answer["patterns"][1]["start_price"] == round(90.0 / 97.0, 3)


def test_warnings_about_the_bars_reach_the_answer(ask):
    frame = bars_through(WAVES)
    frame.attrs["warnings"] = ["Two bars are missing."]

    assert ask({"H1": frame}, mode="elliott", timeframe="H1")["warnings"] == ["Two bars are missing."]
    scan = ask({"H1": frame, "H4": frame, "D1": frame}, mode="elliott")
    assert scan["warnings"] == ["H1: Two bars are missing.", "H4: Two bars are missing.", "D1: Two bars are missing."]


def test_a_series_can_be_added_to_look_up_the_points(ask):
    answer = ask({"H1": bars_through(WAVES)}, mode="elliott", timeframe="H1", detail="full", include_series=True)
    _, impulse = answer["patterns"]
    closes = dict(zip(answer["series_time"], answer["series_close"]))

    assert [closes[point["date"]] for point in impulse["points"]] == [90, 102, 95, 118, 108, 125]
    epochs = ask({"H1": bars_through(WAVES)}, mode="elliott", timeframe="H1", include_series=True, series_time="epoch")
    assert len(epochs["series_epoch"]) == 131 and "series_time" not in epochs


def test_the_swing_size_can_be_chosen(ask):
    frame = bars_through(WAVES)
    usual = ask({"H1": frame}, mode="elliott", timeframe="H1")
    larger = ask({"H1": frame}, mode="elliott", timeframe="H1", config={"swing_atr": 14})

    assert usual["usual_bar_range"] == larger["usual_bar_range"] == pytest.approx(atr_of(frame), rel=0.01)
    assert (usual["n_patterns"], larger["n_patterns"]) == (2, 0)


# ── Harmonic ─────────────────────────────────────────────────────────────


def test_an_open_harmonic_pattern_measures_its_levels_from_the_last_close(ask):
    """The completion price was once called entry, although nobody could trade it when the pattern was shown."""
    frame = bars_through([*ABCD, (84, 134.0)])
    answer = ask({"H1": frame}, mode="harmonic", timeframe="H1", config={"pattern_types": "abcd"})
    row, = answer["patterns"]
    atr = atr_of(frame)

    assert answer["last_close"] == 134.0
    assert row == {
        "name": "ABCD",
        "direction": "bullish",
        "status": "unconfirmed",
        "start_date": time_of(frame, 20),
        "end_date": time_of(frame, 80),
        "age_bars": 4,
        "end_price": 130.0,
        "target_price": 149.1,
        "invalidation_price": pytest.approx(130.0 - 130.0 / 134.0 * atr / 2),
        "target_distance_bar_ranges": round((149.1 - 134.0) / atr, 1),
        "invalidation_distance_bar_ranges": round((134.0 - 130.0 + atr / 2) / atr, 1),
    }


def test_a_finished_harmonic_pattern_has_no_distances_and_follows_the_open_ones(ask):
    rows = ask({"H1": bars_through(TWO_ABCD)}, mode="harmonic", timeframe="H1", config={"pattern_types": "abcd"})
    wide, small = rows["patterns"]

    assert (wide["end_price"], wide["status"]) == (130.0, "completed")
    assert (small["end_price"], small["status"]) == (136.0, "target reached")
    assert small["end_date"] > wide["end_date"]
    assert wide["target_distance_bar_ranges"] > 0 and small["target_distance_bar_ranges"] is None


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
    assert ask({"H1": "No data"}, mode="harmonic")["error"] == "No data"


def test_an_empty_harmonic_answer_names_the_bars_that_were_searched(ask):
    answer = ask({"H1": bars_through([(0, 100.0), (199, 150.0)])}, mode="harmonic")

    assert answer["note"] == "No harmonic patterns in the searched bars." and answer["searched_bars"] == 200


# ── Fractal levels ───────────────────────────────────────────────────────


def test_the_nearest_unbroken_levels_come_first_on_both_sides(ask):
    """The rows were once ranked by how far a level stood out, so the nearest one was missing in 3 of 4 answers."""
    frame = bars_through(WAVES)
    frame.loc[102, "high"] = 126.0  # the newer high is further away than the one at 125
    answer = ask({"H1": frame}, mode="fractal", timeframe="H1", top_k=2)

    assert answer["last_close"] == 108.0
    assert [(row["name"], row["level_price"]) for row in answer["patterns"]] == [
        ("resistance", 125.0), ("resistance", 126.0), ("support", 100.0), ("support", 95.0),
    ]
    assert {row["status"] for row in answer["patterns"]} == {"active"}
    assert answer["hidden_patterns"] > 0


def test_a_level_tells_its_distance_and_when_it_was_known(ask):
    frame = bars_through(WAVES)
    atr = atr_of(frame)
    row, *_ = ask({"H1": frame}, mode="fractal", timeframe="H1", detail="full")["patterns"]

    assert row == {
        "name": "support",
        "status": "active",
        "end_date": time_of(frame, 121),  # opens at the low that bar 120 closed at
        "age_bars": 9,
        "level_price": 100.0,
        "distance_bar_ranges": round(8.0 / atr, 1),
        "breakout_date": None,
        "confirmation_date": time_of(frame, 123, closed=True),
    }


def test_broken_levels_follow_on_request_with_the_close_that_broke_them(ask):
    frame = bars_through(WAVES)
    answer = ask({"H1": frame}, mode="fractal", timeframe="H1", detail="full", include_completed=True)
    broken = [row for row in answer["patterns"] if row["status"].startswith("broke ")]
    breaks = [row["breakout_date"] for row in broken]

    assert "hidden_patterns" not in answer
    assert answer["patterns"][-len(broken):] == broken and breaks == sorted(breaks, reverse=True)
    first_wave = next(row for row in broken if row["level_price"] == 102.0)
    crossed = next(bar for bar in range(27, 131) if frame["close"][bar] > 102.0)
    assert first_wave["name"] == "resistance"
    assert first_wave["breakout_date"] == time_of(frame, crossed, closed=True)
    assert first_wave["status"] == f"broke up {130 - crossed} bars ago"
    short = ask({"H1": frame}, mode="fractal", timeframe="H1", include_completed=True, top_k=1)["patterns"]
    assert [row["status"] for row in short] == ["active", "active", broken[0]["status"]]


def test_a_level_that_has_just_broken_is_listed_after_the_others(ask):
    """The break of a level is news, but only broken levels of any age could be asked for."""
    frame = bars_through([*WAVES, (138, 121.0), (150, 122.0)])
    crossed = next(bar for bar in range(131, 151) if frame["close"][bar] > 119.0)
    for bars_later, is_listed in ((4, True), (5, False)):
        rows = ask({"H1": frame.iloc[: crossed + bars_later + 1]}, mode="fractal", timeframe="H1")["patterns"]
        broken = [row for row in rows if row["status"] == f"broke up {bars_later} bars ago"]
        assert [(row["name"], row["level_price"]) for row in broken] == ([("resistance", 119.0)] if is_listed else [])
        assert rows[-1:] == broken or not is_listed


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

    assert answer["n_patterns"] == 0 and answer["note"].endswith("in the searched bars.")


def test_a_closed_market_does_not_hide_why_an_answer_is_empty(ask):
    """On weekends the note about the closed market replaced the one about the searched bars."""
    saturday = datetime(2026, 12, 26, 12, tzinfo=timezone.utc).timestamp()
    closed = completed_bar_freshness_fields("EURUSD", "H1", saturday - 15 * 3600, now_epoch=saturday)
    answer = ask({"H1": bars_through([(0, 5.0), (199, 5.0)])}, mode="elliott", timeframe="H1", freshness=closed)

    assert closed["note"] == "Market is closed; showing the latest completed session bar."
    assert answer["note"] == "No Elliott waves in the searched bars." and answer["market_status"] == "closed"
