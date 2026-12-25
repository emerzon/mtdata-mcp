"""What a look-back or a start changes: how old the listed patterns may be, and nothing else."""

from __future__ import annotations

import pytest

MODES = ("candlestick", "classic", "harmonic", "elliott", "fractal")
NOW = "2026-12-22 15:30:20"


def is_since(row, first_bar):
    """Whether the last event of a row is at this bar or later. A break has the time at which its bar closed."""
    return row["breakout_date"] > first_bar if "breakout_date" in row else (row.get("end_date") or row["date"]) >= first_bar


def without_indices(row):
    """Indices count from the first loaded bar."""
    if isinstance(row, dict):
        return {key: without_indices(value) for key, value in row.items() if not key.endswith("index")}
    return [without_indices(item) for item in row] if isinstance(row, list) else row


@pytest.mark.parametrize("mode", MODES)
def test_the_same_chart_has_the_same_patterns_whatever_the_lookback(market, mode):
    """Of the recent chart patterns only a quarter was the same with 150 and 300 bars."""
    market = market(NOW, ("H1", 120))
    long = market.detect(mode=mode, timeframe="H1", lookback=1_200, detail="full", include_completed=True)

    for lookback in (100, 150, 300, 700):
        short = market.detect(mode=mode, timeframe="H1", lookback=lookback, detail="full", include_completed=True)
        first_bar = short["first_bar_open"].replace(":00Z", "Z")
        assert short.get("atr") == long.get("atr")
        assert [without_indices(row) for row in short["patterns"]] == [
            without_indices(row) for row in long["patterns"] if is_since(row, first_bar)
        ]
    assert 0 < short["n_patterns"] < long["n_patterns"]


@pytest.mark.parametrize("mode", MODES)
def test_a_start_alone_covers_everything_since_then(market, mode):
    """Whoever asked for November got the last week of it, and in candlestick mode nothing said so."""
    market = market(NOW, ("H1", 120))
    november = {"mode": mode, "timeframe": "H1", "start": "2026-11-02", "end": "2026-11-30", "include_completed": True}
    answer, cut = market.detect(**november), market.detect(**november, lookback=150)

    assert (answer["effective_start"], answer["effective_end"]) == ("2026-11-02T00:00:00Z", "2026-11-30T23:00:00Z")
    assert answer["searched_bars"] == 504 and "warnings" not in answer
    assert answer["n_patterns"] > cut["n_patterns"]
    assert cut["warnings"] == ["Only the last 150 bars since 2026-11-02 are searched, because of lookback."]


@pytest.mark.parametrize("mode", MODES)
def test_a_start_within_the_lookback_counts(market, mode):
    answer = market(NOW, ("H1", 60)).detect(mode=mode, timeframe="H1", start="2026-12-21", lookback=500)

    assert answer["effective_start"] == "2026-12-21T00:00:00Z" and answer["searched_bars"] == 39
    assert "warnings" not in answer


def test_a_period_with_too_many_bars_is_refused(market):
    answer = market(NOW, ("M1", 25)).detect(timeframe="M1", start="2026-12-01")

    assert answer["error"] == (
        "The period has 22,530 M1 bars, and at most 20,000 are searched. Use a shorter period or a longer timeframe."
    )


@pytest.mark.parametrize("mode", MODES)
def test_a_history_that_is_shorter_than_the_lookback_is_named(market, mode):
    """Three modes blamed a setting that was not reached, and the other two said nothing."""
    market = market(NOW, ("H1", 60))
    market.bars["EURUSD", market.TIMEFRAME_H1] = market.bars["EURUSD", market.TIMEFRAME_H1][-150:]
    answer = market.detect(mode=mode, timeframe="H1", lookback=500)
    known = answer["searched_bars"]

    assert 100 < known < 150
    assert answer["warnings"] == [f"MT5 has only {known} H1 bars of EURUSD, not 500."]


def test_a_short_lookback_is_enough_for_every_mode(market):
    """Chart patterns need 100 bars. With fewer the answer was once empty, as if there were no patterns."""
    market = market(NOW, ("H1", 120))

    assert market.detect(mode="classic", timeframe="H1", lookback=5)["success"] is True
    assert market.detect(mode="all", timeframe="H1", lookback=5)["partial_failure"] is False


def test_long_patterns_have_the_bars_that_they_need(market):
    """A longer span would otherwise change nothing beyond 300 bars."""
    market = market(NOW, ("H1", 200))
    for mode in ("classic", "elliott"):
        market.reads.clear()
        market.detect(mode=mode, timeframe="H1", config={"max_pattern_span_bars": 700})
        assert max(rows for _, rows in market.reads) >= 850
