"""A scan of all modes: one section per mode, and what fails is named."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mtdata.core.patterns_requests import PatternsDetectRequest
from tests.patterns._bars import random_bars

SECTIONS = ("candlestick", "classic", "harmonic", "elliott", "fractal")
TIMEFRAMES = ["M30", "H1", "H4", "D1", "W1"]


@pytest.fixture
def frames():
    return {timeframe: random_bars(400, seed, timeframe=timeframe) for seed, timeframe in enumerate(TIMEFRAMES)}


def test_every_mode_has_a_section_with_its_first_rows(ask, frames):
    answer = ask(frames, mode="all", top_k=2, lookback=400)

    assert answer["timeframes"] == TIMEFRAMES and answer["requested_count"] == answer["succeeded_count"] == 25
    assert answer["partial_failure"] is False and "errors" not in answer
    for section in SECTIONS:
        rows = answer[section]["patterns"]
        assert 0 < len(rows) <= (6 if section == "fractal" else 2)
        assert answer[section]["n_patterns"] >= len(rows)
        assert {row["timeframe"] for row in rows} <= set(TIMEFRAMES)


def test_full_detail_has_every_row(ask, frames):
    answer = ask(frames, mode="all", detail="full", lookback=400)

    assert all(answer[section]["n_patterns"] == len(answer[section]["patterns"]) for section in SECTIONS)
    assert answer["total_patterns"] == sum(answer[section]["n_patterns"] for section in SECTIONS)


def test_a_summary_counts_and_lists_no_rows(ask, frames):
    answer = ask(frames, mode="all", detail="summary", lookback=400)

    assert set(answer["section_counts"]) == set(SECTIONS)
    assert answer["total_patterns"] == sum(answer["section_counts"].values())
    assert not set(SECTIONS) & set(answer)


def test_one_timeframe_can_be_chosen(ask, frames):
    answer = ask(frames, mode="all", timeframe="H4")

    assert answer["timeframes"] == ["H4"] and answer["requested_count"] == 5


@pytest.mark.parametrize(
    "config, failed",
    [
        ({"breakout_basiz": "high_low"}, {"classic", "harmonic", "elliott", "fractal"}),
        ({"right_bars": "oops"}, {"fractal"}),
        ({"min_height_atr": 0}, {"classic"}),
        ({"candlestick": {"min_strength": 0.5}}, {"candlestick"}),
    ],
)
def test_a_wrong_setting_fails_only_the_modes_that_it_was_meant_for(ask, frames, config, failed):
    answer = ask(frames, mode="all", timeframe="H1", config=config)

    assert answer["success"] is True and set(answer["errors"]) == failed
    for section in failed:
        assert answer[section]["patterns"] == []
        assert next(iter(config.get("candlestick", config))) in answer["errors"][section]["H1"]


def test_bars_that_cannot_be_loaded_fail_their_timeframe_alone(ask, frames):
    answer = ask({**frames, "H1": "No data"}, mode="all")

    assert answer["success"] is True and answer["partial_failure"] is True
    assert answer["failed_count"] == 5 and answer["succeeded_count"] == 20
    assert answer["failed_items"] == [{"section": section, "timeframe": "H1", "error": "No data"} for section in SECTIONS]


def test_a_strict_scan_fails_if_any_part_fails(ask, frames):
    answer = ask({**frames, "H1": "No data"}, mode="all", allow_partial=False)

    assert answer["success"] is False and answer["error_code"] == "patterns_partial_failure"
    assert answer["candlestick"]["patterns"]


def test_without_any_bars_the_scan_is_an_error(ask):
    answer = ask(dict.fromkeys(TIMEFRAMES, "No data"), mode="all")

    assert answer["success"] is False and answer["error_code"] == "patterns_all_sections_failed"
    assert answer["failed_count"] == answer["requested_count"] == 25 and answer["partial_failure"] is False


def test_a_whitelist_needs_the_candlestick_mode(ask, frames):
    answer = ask(frames, mode="all", whitelist="engulfing")

    assert answer["error"] == "whitelist applies only to mode='candlestick'."


def test_an_unknown_mode_names_the_valid_ones():
    with pytest.raises(ValidationError, match="'all'"):
        PatternsDetectRequest(symbol="EURUSD", mode="bad_mode")
