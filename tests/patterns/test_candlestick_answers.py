"""Answers of the tool about candlestick patterns, from made-up bars to the finished rows."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from mtdata.core import patterns as core_patterns
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.patterns.candlestick import WARMUP_BARS, detect_candlestick_patterns
from tests.patterns._bars import random_bars


@pytest.fixture
def frame():
    return random_bars(400, 7)


def time_of(frame, index):
    return datetime.fromtimestamp(float(frame["time"].iloc[index]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def all_keys(value):
    if isinstance(value, dict):
        return set(value).union(*(all_keys(item) for item in value.values()))
    return set().union(*(all_keys(item) for item in value)) if isinstance(value, list) else set()


def test_the_newest_patterns_come_first_with_their_bars_and_age(ask, frame):
    """The answer once listed three rows with a score of 1.0 from anywhere in the last 150 bars."""
    answer = ask({"H1": frame})
    newest = detect_candlestick_patterns(frame, first=250)

    assert answer["n_patterns"] == len(newest) > 100
    assert answer["patterns_shown"] == 3 and answer["searched_bars"] == 150
    assert answer["top_patterns"] == [
        {
            "name": pattern.name,
            "direction": pattern.direction,
            "start_date": time_of(frame, pattern.start_index),
            "end_date": time_of(frame, pattern.end_index),
            "end_price": round(float(frame["close"][pattern.end_index]), 8),
            "age_bars": 399 - pattern.end_index,
        }
        for pattern in newest[:3]
    ]


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
def test_no_row_and_no_field_reads_like_a_forecast(ask, frame, detail):
    """What followed 60,000 patterns went their way in half of the cases, whatever the score."""
    answer = ask({"H1": frame}, detail=detail)
    rows = answer["patterns" if detail in ("standard", "full") else "top_patterns"]

    assert len(rows) == (answer["n_patterns"] if detail == "full" else 3)
    assert answer["is_signal"] is False
    assert not all_keys(answer) & {
        "confidence", "match_score", "raw_signal", "bias", "pattern_status", "pattern_confidence", "suggested_review",
        "review_recommended", "conflict", "volume_confirmation", "regime_context", "calibration", "confidence_basis",
        "latest_bar_pattern",
    }


def test_the_last_bars_can_be_searched_alone(ask, frame):
    answer = ask({"H1": frame}, last_n_bars=5, detail="full")

    assert answer["searched_bars"] == 5 and answer["first_bar_open"] == time_of(frame, 395).replace("Z", ":00Z")
    assert {row["age_bars"] for row in answer["patterns"]} <= set(range(5))
    assert answer["patterns"] == [row for row in ask({"H1": frame}, detail="full")["patterns"] if row["age_bars"] < 5]
    nothing = ask({"H1": frame}, last_n_bars=5, whitelist="kicking")
    assert nothing["note"] == "No candlestick patterns in the 5 H1 bars searched."


def test_a_start_keeps_earlier_bars_for_the_detectors_only(ask, frame):
    """A window with a start had no bars before it, and its first eleven bars lost most of their patterns."""
    start = time_of(frame, 380)
    answer = ask({"H1": frame}, start=start, detail="full")

    assert answer["searched_bars"] == 20 and answer["effective_start"] == start.replace("Z", ":00Z")
    assert answer["patterns"] == [row for row in ask({"H1": frame}, detail="full")["patterns"] if row["age_bars"] < 20]
    assert "warnings" not in answer


def test_a_window_that_is_cut_says_so(ask, frame):
    """Whoever asked for two months saw no patterns in the first one and could believe that there were none."""
    answer = ask({"H1": frame}, start=time_of(frame, 100), lookback=50)

    assert answer["searched_bars"] == 50 and answer["effective_start"] == time_of(frame, 350).replace("Z", ":00Z")
    assert answer["warnings"] == [
        f"Only the last 50 bars were searched, not all since {time_of(frame, 100)}: lookback and last_n_bars limit them."
    ]


def test_a_start_after_the_last_bar_is_an_error(ask, frame):
    answer = ask({"H1": frame}, start="2024-06-01", end="2024-06-02")

    assert answer["error"] == "No closed H1 bars for EURUSD in the requested time range."


def test_what_the_loader_warns_about_reaches_the_answer(ask, frame):
    frame.attrs["warnings"] = ["Recent bars may still be loading. Try again in a few seconds."]

    assert ask({"H1": frame})["warnings"] == frame.attrs["warnings"]


def test_unknown_names_are_named(ask, frame):
    answer = ask({"H1": frame}, whitelist="hammer,foo", detail="full")

    assert answer["warnings"] == ["Unknown candlestick patterns were skipped: foo."]
    assert {row["name"] for row in answer["patterns"]} == {"HAMMER"}


@pytest.mark.parametrize("request_", [{"whitelist": "foo"}, {"whitelist": "doji", "robust_only": True}])
def test_a_whitelist_without_any_known_name_lists_the_valid_ones(ask, frame, request_):
    answer = ask({"H1": frame}, **request_)
    names = answer["valid_values"]["whitelist"]

    assert answer["success"] is False and answer["error_code"] == "unsupported_detector"
    assert f"whitelist '{request_['whitelist']}'" in answer["error"]
    assert "ENGULFING" in names and names == sorted(names) and ("DOJI" in names) is ("robust_only" not in request_)


def test_curated_patterns_come_without_a_warning(ask, frame):
    """Every such request once warned that only 10 of 10 detectors had run."""
    answer = ask({"H1": frame}, robust_only=True, detail="full")

    assert answer["n_patterns"] > 50 and "warnings" not in answer


def test_the_series_belongs_to_the_searched_bars(ask, frame):
    """This option was once ignored without a word."""
    answer = ask({"H1": frame}, include_series=True, lookback=40)

    assert answer["series_time"] == [time_of(frame, index) for index in range(360, 400)]
    assert answer["series_close"] == pytest.approx(frame["close"].iloc[360:].tolist())


def test_smoothing_that_fails_is_not_claimed(ask, frame):
    """The answer once said that smoothed prices were used."""
    answer = ask({"H1": frame}, denoise={"method": "ema", "columns": ["close"]})

    assert answer["denoise_applied"] is False and answer["preprocessing_causality"] == "raw_prices"
    assert "requires all OHLC columns" in answer["denoise_error"]
    assert ask({"H1": frame}, denoise={"method": "ema"})["denoise_applied"] is True


def test_only_the_needed_bars_are_loaded(monkeypatch, frame):
    """A start some years back once made the terminal send all bars since then."""
    load = MagicMock(side_effect=lambda symbol, timeframe, count, end=None: frame.iloc[-count:].reset_index(drop=True))
    monkeypatch.setattr("mtdata.services.data_service.candles.fetch_history_frame", load)

    core_patterns._fetch_candles("EURUSD", "H1", 100, start="2020-01-01", end="2024-02-01")

    load.assert_called_once_with("EURUSD", "H1", 100 + WARMUP_BARS, end="2024-02-01")


def test_an_error_of_the_broker_is_the_answer(ask):
    assert ask({"H1": "No connection"})["error"] == "No connection"


def test_the_score_and_the_gap_are_no_parameters_any_more():
    for name in ("min_strength", "min_gap"):
        with pytest.raises(ValueError, match=name):
            PatternsDetectRequest(symbol="EURUSD", **{name: 1})


def test_curated_patterns_exist_for_candlesticks_only(ask, frame):
    answer = ask({"H1": frame}, mode="harmonic", robust_only=True)

    assert answer["error"] == "robust_only applies only to mode='candlestick' or mode='all'."


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_a_scan_of_all_modes_has_the_same_rows(ask, frame, detail):
    answer = ask({"H1": frame}, mode="all", timeframe="H1", detail=detail)["candlestick"]
    alone = ask({"H1": frame}, timeframe="H1", detail=detail)

    assert answer["n_patterns"] == alone["n_patterns"]
    assert answer["patterns"] == [
        {"timeframe": "H1", **row} for row in alone["patterns" if detail == "full" else "top_patterns"]
    ]


def test_a_scan_of_all_modes_shows_every_timeframe_and_survives_one_that_fails(ask, frame):
    frames = {"M30": frame, "H1": "No data", "H4": frame, "D1": frame, "W1": frame}
    answer = ask(frames, mode="all", top_k=4)

    assert sorted(row["timeframe"] for row in answer["candlestick"]["patterns"]) == ["D1", "H4", "M30", "W1"]
    assert answer["errors"]["candlestick"] == {"H1": "No data"}
