"""What clients of the tool read: the short answer, the text of it, and single fields."""

from __future__ import annotations

import pytest

from mtdata.core._mcp_tools import (
    _DECLARED_OUTPUT_PATHS,
    answer_text,
    shape_public_tool_output,
)
from mtdata.core.patterns_rows import COLUMNS, FULL_DETAIL_COLUMNS
from tests.patterns._bars import bars_through, random_bars
from tests.patterns.test_chart_shapes import DOUBLE_TOP

TIMEFRAMES = ("M30", "H1", "H4", "D1", "W1")


def shown(answer, detail="compact", **selection):
    return shape_public_tool_output(answer, tool_name="patterns_detect", detail=detail, **selection)


@pytest.fixture
def scan(ask):
    frames = {timeframe: random_bars(400, seed, timeframe=timeframe) for seed, timeframe in enumerate(TIMEFRAMES)}
    return lambda **request: ask(frames, mode="all", lookback=150, **request)


@pytest.mark.parametrize("detail", ["compact", "standard"])
def test_a_scan_of_all_modes_fits_on_one_page(scan, detail):
    """It had about 200 lines on the command line, and three rows without prices for MCP clients."""
    text = answer_text(shown(scan(detail=detail), detail), as_json=False)

    assert text.count("\n") < 40 and len(text) < 4_500
    for part in ("last_close: ", "patterns[", "timeframes[5]{timeframe,candlestick,classic,harmonic,elliott,fractal,"):
        assert part in text
    for mode in ("candlestick", "classic", "harmonic", "elliott", "fractal"):
        assert f"\n  {mode}," in text


@pytest.mark.parametrize("mode", ["candlestick", "classic", "harmonic", "fractal"])
def test_the_answer_of_one_mode_is_short_and_says_everything_once(ask, mode):
    """The first and last bar stood in five fields, and twelve lines told that the bars were fresh."""
    fresh = {
        "data_as_of": "2024-01-07T06:00:00Z", "data_as_of_epoch": 1.0, "data_age_seconds": 60, "data_stale": False,
        "stale_after_seconds": 10_800, "freshness": "fresh, bar 1m ago", "history_policy_ok": True,
    }
    answer = shown(ask({"H1": random_bars(400, 3)}, freshness=fresh, mode=mode, timeframe="H1"))

    assert answer_text(answer, as_json=False).count("\n") < 25
    assert list(answer) == [
        name for name in (
            "success", "symbol", "timeframe", "mode", "last_close", "n_patterns", "patterns_shown", "hidden_patterns",
            "patterns", "first_bar", "last_bar", "searched_bars", "usual_bar_range", "is_signal", "input_bar_policy", "source",
        ) if name in answer
    ]


@pytest.mark.parametrize("mode", ["classic", "harmonic", "fractal"])
def test_the_unit_of_distances_is_not_called_atr(ask, mode):
    """The level tools and the indicator call the ATR(14) of the last bars atr. The usual bar range here is the median of
    300 bars. Under the same name, the two differed by more than a quarter in 32 to 43% of the cases."""
    answer = ask({"H1": random_bars(400, 3)}, mode=mode, timeframe="H1")

    assert answer["usual_bar_range"] > 0
    assert not [name for name in (*answer, *COLUMNS, *FULL_DETAIL_COLUMNS) if "atr" in name.split("_")]


def test_a_short_answer_leaves_out_columns_that_no_row_fills(ask):
    answer = ask({"H1": bars_through(DOUBLE_TOP)}, mode="classic")
    row, = shown(answer)["patterns"]

    assert row["trigger_price"] == 100.0 and not {"support", "resistance"} & set(row)
    assert {"support", "resistance"} <= set(shown(answer, "full")["patterns"][0])


def test_bars_that_are_too_old_are_one_warning(ask):
    old = {
        "data_as_of": "2024-01-07T06:00:00Z", "data_age_seconds": 90_000, "data_stale": True,
        "stale_warning": "The last complete bar is too old.", "history_policy_ok": False,
    }
    frames = {timeframe: random_bars(150, 1, timeframe=timeframe) for timeframe in TIMEFRAMES}
    warning, = shown(ask(frames, mode="all", freshness=old))["warnings"]

    assert (warning["code"], warning["message"]) == ("data_stale", "M30: The last complete bar is too old.")


@pytest.mark.parametrize("fields", ["patterns.name", "patterns.trigger_price,patterns.status"])
def test_fields_of_an_empty_table_can_be_selected(ask, fields):
    """Two of five requests for chart patterns find none, and their answer was success=false."""
    answer = ask({"H1": bars_through([(0, 5.0), (199, 5.0)])}, mode="classic")

    assert answer["n_patterns"] == 0
    assert {key: shown(answer, output_fields=fields)[key] for key in ("success", "patterns")} == {
        "success": True, "patterns": [],
    }


def test_all_columns_are_known_to_the_selection_of_fields():
    assert _DECLARED_OUTPUT_PATHS["patterns_detect"] == {
        f"patterns.{column}" for column in (*COLUMNS, *FULL_DETAIL_COLUMNS)
    }
