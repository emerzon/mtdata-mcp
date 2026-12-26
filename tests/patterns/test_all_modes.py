"""A scan of all modes: one table for all of them, and what fails is named."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mtdata.core.patterns_rows import COLUMNS, FULL_DETAIL_COLUMNS
from mtdata.shared.constants import TIMEFRAME_SECONDS
from tests.patterns._bars import START, WAVES, bars_through, random_bars
from tests.patterns.test_wave_answers import ABCD, atr_of

MODES = ("candlestick", "classic", "harmonic", "elliott", "fractal")
TIMEFRAMES = ["M30", "H1", "H4", "D1", "W1"]


@pytest.fixture
def frames():
    """Bars of all timeframes until the same moment."""
    frames = {timeframe: random_bars(400, seed, timeframe=timeframe) for seed, timeframe in enumerate(TIMEFRAMES)}
    end = START + 400 * TIMEFRAME_SECONDS["W1"]
    for timeframe, frame in frames.items():
        frame["time"] += end - TIMEFRAME_SECONDS[timeframe] - frame["time"].iloc[-1]
    return frames


def closing_time(date, timeframe):
    closed = datetime.fromisoformat(date).timestamp() + TIMEFRAME_SECONDS[timeframe]
    return datetime.fromtimestamp(closed, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def rows_of(answer, mode):
    """The rows of one mode as the mode alone has them."""
    return [
        {key: value for key, value in row.items() if key not in ("mode", "timeframe") and value is not None}
        for row in answer["patterns"] if row["mode"] == mode
    ]


# ── One table ────────────────────────────────────────────────────────────


def test_every_mode_has_its_first_rows_in_one_table(ask, frames):
    answer = ask(frames, mode="all", top_k=2)
    rows = answer["patterns"]

    assert list(rows[0]) == [column for column in COLUMNS if column in rows[0]]
    assert all(row.keys() == rows[0].keys() for row in rows)
    for mode in MODES:
        assert 0 < len(rows_of(answer, mode)) <= (6 if mode == "fractal" else 2)
    assert answer["patterns_shown"] == len(rows) < answer["n_patterns"]
    assert not {"timeframe", "candlestick", "errors", "failed_items", "partial_failure"} & set(answer)


def test_the_latest_pattern_comes_first_and_finished_ones_come_last(ask, frames):
    """The rows were once ranked by a fixed weight per mode, so that chart patterns filled the first places."""
    rows = ask(frames, mode="all", detail="full", include_completed=True)["patterns"]
    finished = [any(word in (row["status"] or "") for word in ("target reached", "invalidated")) for row in rows]
    closed = [
        row["breakout_date"] or closing_time(row["end_date"], row["timeframe"]) for row in rows
    ]

    assert finished == sorted(finished) and {*finished} == {True, False}
    for state in (False, True):
        times = [time for time, done in zip(closed, finished) if done is state]
        assert times == sorted(times, reverse=True)


def test_every_timeframe_tells_how_many_patterns_of_each_mode_it_has(ask, frames):
    answer = ask(frames, mode="all", detail="full", top_k=10_000)

    assert [row["timeframe"] for row in answer["timeframes"]] == TIMEFRAMES
    for own in answer["timeframes"]:
        for mode in MODES:
            count = sum((row["mode"], row["timeframe"]) == (mode, own["timeframe"]) for row in answer["patterns"])
            assert own[mode] == count
        assert own["searched_bars"] == 400 and own["usual_bar_range"] == float(f"{atr_of(frames[own['timeframe']]):.3g}")
    assert answer["n_patterns"] == len(answer["patterns"]) and "patterns_shown" not in answer
    assert set(answer["patterns"][0]) <= {*COLUMNS, *FULL_DETAIL_COLUMNS}


def test_the_full_answer_of_all_modes_has_twenty_rows_of_each(ask, frames):
    """It had up to 59,000 tokens, nearly as many as the descriptions of all tools together."""
    answer = ask(frames, mode="all", detail="full")
    shown = {mode: len(rows_of(answer, mode)) for mode in MODES}

    assert shown["candlestick"] == 20 and max(shown.values()) <= 60  # Fractals have three kinds: above, below, broken.
    left_out = answer["n_patterns"] - answer["patterns_shown"]
    assert left_out > 300 and answer["note"].startswith(f"{left_out} more patterns are left out. Raise top_k")
    assert "points" in answer["patterns"][0]


@pytest.mark.parametrize("mode, more", [("all", "or search one mode"), ("candlestick", "or leave it out for all.")])
def test_a_number_of_rows_counts_in_the_full_answer_too(ask, frames, mode, more):
    """top_k had no effect there."""
    timeframe = {} if mode == "all" else {"timeframe": "H1"}
    answer = ask(frames, mode=mode, detail="full", top_k=1, **timeframe)
    assert len([row for row in answer["patterns"] if row.get("mode", mode) == "candlestick"]) == 1
    assert answer["patterns_shown"] == len(answer["patterns"]) and more in answer["note"]
    if mode != "all":
        whole = ask(frames, mode=mode, detail="full", **timeframe)
        assert len(whole["patterns"]) == whole["n_patterns"] > 20 and "note" not in whole


@pytest.mark.parametrize("mode", MODES)
def test_a_summary_counts_and_lists_no_rows(ask, frames, mode):
    alone, scan = (
        ask(frames, detail="summary", include_completed=True, **request)
        for request in ({"mode": mode, "timeframe": "H1"}, {"mode": "all"})
    )

    assert "patterns" not in alone and "patterns" not in scan
    assert alone["n_patterns"] == next(row for row in scan["timeframes"] if row["timeframe"] == "H1")[mode] > 0


def test_a_scan_can_add_the_closes_of_every_timeframe(ask, frames):
    series = ask(frames, mode="all", include_series=True)["series_by_timeframe"]

    assert {name: own["series_close"] for name, own in series.items()} == {
        name: frame["close"].tolist() for name, frame in frames.items()
    }


def test_one_timeframe_can_be_chosen(ask, frames):
    answer = ask(frames, mode="all", timeframe="H4")

    assert [row["timeframe"] for row in answer["timeframes"]] == ["H4"]
    assert {row["timeframe"] for row in answer["patterns"]} == {"H4"}


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
@pytest.mark.parametrize("mode", MODES)
def test_a_scan_has_the_same_rows_as_the_mode_alone(ask, mode, detail):
    frame = random_bars(500, 21)
    scan, alone = (
        ask({"H1": frame}, mode=own, timeframe="H1", detail=detail, include_completed=True, **more)
        for own, more in (("all", {"top_k": 10_000} if detail == "full" else {}), (mode, {}))
    )
    rows = [{key: value for key, value in row.items() if value is not None} for row in alone["patterns"]]

    assert scan["last_close"] == alone["last_close"]
    assert len(rows) > 0 and sorted(map(str, rows_of(scan, mode))) == sorted(map(str, rows))


# ── Prices of several timeframes ─────────────────────────────────────────


@pytest.mark.parametrize(
    "newest, status", [(140.0, "unconfirmed"), (150.0, "target reached"), (125.0, "invalidated")]
)
def test_every_timeframe_is_measured_from_the_newest_close(ask, newest, status):
    """The last daily close can be a day old. Distances once ran from there, beside a newer price."""
    daily = bars_through([*ABCD, (84, 134.0)], timeframe="D1")
    recent = bars_through([(0, 134.0), (10, newest)], timeframe="M30")
    recent["time"] += 90 * 86400
    frames = {"M30": recent, "D1": daily, **dict.fromkeys(("H1", "H4", "W1"), "No data")}
    answer = ask(frames, mode="all", detail="full", config={"harmonic": {"pattern_types": "abcd"}})
    pattern, = rows_of(answer, "harmonic")
    levels = [row for row in answer["patterns"] if (row["mode"], row["timeframe"]) == ("fractal", "D1")]
    atr = atr_of(daily)

    assert answer["last_close"] == newest
    assert pattern["status"] == status
    assert pattern.get("target_distance_bar_ranges") == (round((149.1 - newest) / atr, 1) if status == "unconfirmed" else None)
    assert levels
    assert all(row["distance_bar_ranges"] == round(abs(row["level_price"] - newest) / atr, 1) for row in levels)


def test_a_level_of_several_timeframes_is_listed_once_for_the_largest(ask):
    """All timeframes have the same bars here. The last close comes from the bars that reach furthest."""
    frames = {name: bars_through(WAVES, timeframe=name) for name in TIMEFRAMES}
    frames["W1"].loc[130, ["high", "close"]] = 121.0
    answer = ask(frames, mode="all", top_k=2)
    levels = [row for row in answer["patterns"] if row["mode"] == "fractal" and row["status"] == "active"]

    assert answer["last_close"] == 121.0
    assert sorted((row["timeframe"], row["name"], row["level_price"]) for row in levels) == [
        ("W1", "resistance", 125.0), ("W1", "support", 95.0), ("W1", "support", 100.0),
    ]


# ── What fails ───────────────────────────────────────────────────────────


def test_bars_that_cannot_be_loaded_fail_their_timeframe_alone(ask, frames):
    answer = ask({**frames, "H1": "No data"}, mode="all")

    assert answer["success"] is True and answer["partial_failure"] is True
    assert answer["failed_items"] == [{"timeframe": "H1", "error": "No data"}]
    assert [row["timeframe"] for row in answer["timeframes"]] == ["M30", "H4", "D1", "W1"]


def test_a_mode_that_needs_more_bars_is_not_counted_as_zero(ask, frames):
    """Weekly chart patterns of a young symbol were once "0 patterns", as if somebody had looked."""
    answer = ask({**frames, "W1": random_bars(60, 1, timeframe="W1")}, mode="all")
    weekly = answer["timeframes"][-1]

    assert answer["failed_items"] == [{
        "timeframe": "W1", "mode": "classic",
        "error": "Chart patterns need at least 100 bars, got 60. A shorter timeframe has more.",
    }]
    assert weekly["classic"] is None and weekly["candlestick"] > 0


@pytest.mark.parametrize("mode", ["all", "elliott"])
def test_a_strict_scan_fails_if_any_part_fails(ask, frames, mode):
    answer = ask({**frames, "H1": "No data"}, mode=mode, allow_partial=False)

    assert answer["success"] is False and answer["error_code"] == "patterns_partial_failure"
    assert answer["patterns"] and answer["failed_items"]


def test_without_any_bars_the_answer_is_the_reason(ask):
    """The answer once was that no patterns had been detected."""
    answer = ask(dict.fromkeys(TIMEFRAMES, "The terminal is asleep."), mode="all")

    assert answer["success"] is False and answer["error"] == "The terminal is asleep."
    assert "try again in a few seconds" in answer["remediation"]


def test_an_error_in_one_search_leaves_the_others(ask, frames, monkeypatch):
    def fail(*_args):
        raise RuntimeError("wave fit failed")

    monkeypatch.setattr("mtdata.core.patterns_use_cases.elliott_rows", fail)
    answer = ask(frames, mode="all")

    assert {item["timeframe"] for item in answer["failed_items"]} == set(TIMEFRAMES)
    assert {(item["mode"], item["error"]) for item in answer["failed_items"]} == {("elliott", "wave fit failed")}
    assert {row["mode"] for row in answer["patterns"]} == {*MODES} - {"elliott"}
