"""What does an answer with fewer rows say about the candles behind them?"""

from typing import get_args

import numpy as np
import pandas as pd
import pytest

from mtdata.shared.schema import SimplifyModeLiteral
from mtdata.utils.time import timeframe_bar_open_epoch

from ._market import codes, texts, times


@pytest.mark.parametrize("request_", [{"limit": 500}, {"start": "2026-11-20", "end": "2026-12-18"}])
@pytest.mark.parametrize("mode", get_args(SimplifyModeLiteral))
def test_every_mode_makes_the_answer_shorter(market, mode, request_):
    """Two of them return a text instead of candles, and the tool failed with a KeyError."""
    market = market()
    market.load("EURUSD", "H1", 60)
    whole = market.ask(**{"limit": 1000, **request_})["data"]

    answer = market.ask(**request_, simplify={"mode": mode})

    assert answer["success"], answer
    assert 0 < len(answer["data"]) < len(whole)
    assert answer["simplify"]["original_rows"] == len(whole)
    assert codes(answer) == []


@pytest.mark.parametrize("mode", ["select", "approximate", "resample"])
def test_a_short_answer_stays_as_it_is(market, mode):
    """150 candles are fewer than the 200 points of the default. Some buckets still held two of them."""
    market = market()
    market.load("EURUSD", "H1", 20)
    answer, whole = market.ask(limit=150, simplify={"mode": mode}), market.ask(limit=150)
    assert answer["data"] == whole["data"]
    # It said nothing, as if the option had been overlooked.
    assert answer["simplified"] is False and "simplify" not in answer
    assert answer["simplify_note"].startswith("All 150 rows are shown, because simplify keeps up to 200.")
    assert not {"simplified", "simplify_note"} & whole.keys()


def test_fewer_rows_are_no_shortfall(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    assert market.ask(limit=500, simplify=True)["limit_satisfied"] is True
    assert market.ask(limit=5000, simplify=True)["limit_satisfied"] is False


@pytest.mark.parametrize("mode", ["select", "resample", "encode"])
def test_a_forming_bar_within_the_last_row_is_named(market, mode):
    """The last bucket of four hours opened before the forming bar, so it passed for complete."""
    market = market()
    market.load("EURUSD", "H1", 20)
    simplify = {"mode": mode, **{"resample": {"bucket_seconds": 14_400}, "select": {"points": 10}}.get(mode, {})}
    for include, status in ((True, "included"), (False, "skipped")):
        answer = market.ask(limit=50, include_incomplete=include, simplify=simplify)
        assert answer["forming_candle_status"] == status
        assert ("forming_candle_included" in codes(answer)) is include


@pytest.mark.parametrize("limit", [96, 97, 98, 99, 101])
def test_merged_rows_are_the_candles_of_the_broker(market, limit):
    """They counted from the first row. With limits of 96, 97 and 98, no row was equal to any H4 candle."""
    market = market()
    market.load("EURUSD", "H1", 30)
    source = pd.DataFrame(market.ask(limit=limit + 40, timestamp_format="epoch")["data"])
    source["opened"] = [timeframe_bar_open_epoch(epoch, "H4") for epoch in source["time"]]
    expected = source.groupby("opened").agg({"open": "first", "high": "max", "low": "min", "close": "last"})

    answer = market.ask(limit=limit, timestamp_format="epoch", simplify={"mode": "resample", "bucket_seconds": 14_400})

    rows = pd.DataFrame(answer["data"]).set_index("time")
    cut = answer["simplify"]["partial_rows"]
    whole = rows.iloc[int("first" in cut):len(rows) - int("last" in cut)]
    np.testing.assert_allclose(whole[list(expected)], expected.loc[whole.index])
    assert len(whole) >= 23 and "timeframe=H4 loads such candles directly" in answer["simplify"]["note"]


def test_a_row_without_all_its_bars_is_not_called_closed(market):
    """The last row began at 14:00 and held one of four hours."""
    market = market()  # Tuesday, 15:30 UTC
    market.load("EURUSD", "H1", 30)
    simplify = {"mode": "resample", "bucket_seconds": 14_400}
    answer = market.ask(limit=50, simplify=simplify, detail="full")
    states = [row["bar_state"] for row in answer["data"]]
    assert states == ["partial"] + ["closed"] * (len(states) - 2) + ["partial"]
    assert answer["simplify"]["partial_rows"] == ["first", "last"]
    # The time of the data is the end of the last candle in the row, not of the first one.
    assert answer["data"][-1]["time"] == "2026-12-22T14:00Z" and answer["meta"]["time"]["data_as_of"] == "2026-12-22T15:00:00Z"
    spacing = answer["meta"]["quality"]["bar_spacing"]
    assert (spacing["requested_bar_seconds"], spacing["status"]) == (14_400, "ok")
    running = market.ask(limit=50, simplify=simplify, detail="full", include_incomplete=True)
    assert running["data"][-1]["bar_state"] == "forming"


def test_a_sketch_with_one_candle_a_day_is_not_called_regular(market):
    """A stock has one H8 candle a day, and that counts as right. A sketch of a forex pair passed for that, too."""
    market = market()
    market.load("EURUSD", "H8", 200)
    answer = market.ask(timeframe="H8", limit=100, simplify={"points": 38}, detail="full")
    spacing = answer["meta"]["quality"]["bar_spacing"]
    assert (spacing["observed_median_bar_seconds"], spacing["status"]) == (86_400, "simplified_irregular")
    assert answer["returned_spacing_irregular"] is True


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
@pytest.mark.parametrize("simplify", [{"mode": "resample", "bucket_seconds": 604_800}, "segment", "encode"])
def test_every_answer_says_how_new_the_data_are(market, simplify, detail):
    """Short answers gave the end of the first hour in the last week, and with a text instead of rows no time at all."""
    market = market()  # Tuesday, 15:30 UTC
    market.load("EURUSD", "H1", 30)
    answer = market.ask(limit=200, simplify=simplify, detail=detail)
    assert answer.get("data_as_of", answer.get("meta", {}).get("time", {}).get("data_as_of")) == "2026-12-22T15:00:00Z"


@pytest.mark.parametrize(("simplify", "kind"), [
    ("lttb", "visualization samples"), ("segment", "visualization samples"), ({"mode": "approximate"}, "segment means"),
])
def test_sketches_say_what_they_are_no_good_for(market, simplify, kind):
    market = market()
    market.load("EURUSD", "H1", 60)
    answer = market.ask(limit=500, simplify=simplify, indicators="rsi(14)", detail="full")
    assert answer["series_type"] == "downsampled_visualization"
    assert answer["equal_interval"] is answer["analysis_compatible"] is False
    assert kind in texts(answer)
    assert answer["simplify"].get("segment_mean_columns") == (["rsi_14"] if kind == "segment means" else None)
    assert answer["meta"]["quality"]["candle_counts"]["source_rows_returned"] == 500


@pytest.mark.parametrize(("simplify", "problem"), [
    ({"ratio": 1.5}, "less than 1"), ({"points": -5}, "greater than or equal to 2"),
    ({"method": "pla", "segments": 0}, "greater than or equal to 2"), ({"method": "rdp", "epsilon": -1}, "greater than 0"),
    ({"mode": "resample", "bucket_seconds": -60}, "greater than or equal to 1"),
    ({"mode": "resample", "bucket_seconds": 5400}, "Use a multiple of 3600"),
    ({"mode": "encode", "schema": "sax"}, "'delta' or 'envelope'"), ({"mode": "encode", "bits": 8}, "bits"),
    ({"mode": "encode", "points": 10}, "simplify: points has no effect with encode"),
    ({"method": "lttb", "epsilon": 0.1}, "simplify: epsilon has no effect with lttb, which takes points, ratio"),
    ({"mode": "resample", "method": "rdp"}, "simplify: method has no effect with resample"),
    ({"method": "rdp", "epsilon": 0.1, "points": 9}, "simplify: Use only one of points and epsilon"),
    ({"mode": "symbolic", "alphabet": "abca"}, "the same letter twice"),
    ({"mode": "encode", "value_col": "rsi"}, "there is no column 'rsi'. Available: open"),
])
def test_settings_that_would_do_nothing_are_refused(market, simplify, problem):
    """ratio=1.5 returned all rows, points=-5 became 3 and schema=sax became delta, all without a word."""
    market = market()
    market.load("EURUSD", "H1", 20)
    answer = market.ask(limit=100, simplify=simplify)
    assert answer["success"] is False and problem in answer["error"]
    assert answer["error_code"] == "invalid_input"


def test_texts_come_with_what_is_needed_to_read_them(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    closes = [row["close"] for row in market.ask(limit=500)["data"]]
    answer = market.ask(limit=500, simplify="encode")
    found, steps = answer["simplify"], [int(step) for step in answer["data"][0]["encoding"].split(",")]
    decoded = found["start"] + found["scale"] * np.cumsum(steps)
    assert np.abs(decoded - closes).max() <= found["scale"] / 2 * (1 + 1e-6)
    assert market.ask(limit=500, simplify="symbolic")["simplify"]["alphabet"].startswith("abc")
    assert market.ask(limit=500, simplify="segment")["simplify"]["threshold_pct"] > 0
    assert market.ask(limit=500, simplify={"method": "pla", "segments": 9})["simplify"]["observed_max_error"] > 0


def test_a_size_in_price_is_not_replaced_by_the_usual_number_of_rows(market):
    """All 150 candles came back, because they were fewer than the 200 points that nobody had asked for."""
    market = market()
    market.load("EURUSD", "H1", 20)
    answer = market.ask(limit=150, simplify={"method": "rdp", "epsilon": 0.002})
    assert 2 < len(answer["data"]) < 100 and answer["simplify"]["observed_max_error"] <= 0.002
    assert times(answer)[0] == times(market.ask(limit=150))[0]
