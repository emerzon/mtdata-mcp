"""Chart patterns of several engines, or of several swing sizes: which of them found a shape, and one row per shape."""

from itertools import permutations
from types import SimpleNamespace

import pandas as pd
import pytest

from mtdata.core import patterns_engines
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.core.patterns_rows import in_order
from mtdata.core.patterns_settings import PatternsError
from mtdata.patterns.ensemble import merge_classic_ensemble
from tests.patterns._bars import bars_through, random_bars
from tests.patterns.test_chart_shapes import DOUBLE_TOP


@pytest.mark.parametrize("name", ["lookback", "top_k"])
def test_pattern_counts_require_whole_observations(name):
    for value in (True, "1.00000000000000001"):
        with pytest.raises(ValueError):
            PatternsDetectRequest(symbol="EURUSD", **{name: value})
    request = PatternsDetectRequest(symbol=" EURUSD.m ", **{name: "5.0"})
    assert request.symbol == "EURUSD.m" and getattr(request, name) == 5


def test_a_blank_symbol_is_rejected():
    with pytest.raises(ValueError):
        PatternsDetectRequest(symbol=" ")


def _shape(start=0, end=2, status="forming", **fields):
    return {
        "name": "Triangle", "status": status, "start_index": start, "end_index": end, "event_time": float(end),
        "finished": False, "hidden": False, **fields,
    }


# ── Which engines ran ────────────────────────────────────────────────────


@pytest.fixture
def search(monkeypatch):
    """Search with both engines, whose results are given: rows, the text of an error, or an exception."""

    def _search(engine="native,stock_pattern", **results):
        def run(name, *_args):
            result = results[name]
            if isinstance(result, Exception):
                raise result
            return ([], result) if isinstance(result, str) else (result, None)

        monkeypatch.setattr(patterns_engines, "_run_classic_engine", run)
        return patterns_engines.find_chart_patterns("EURUSD", None, None, {}, engine=engine)

    return _search


def test_every_engine_is_named_even_if_it_finds_nothing(search):
    rows, facts = search(native=[_shape()], stock_pattern=[])

    assert [row["source_engines"] for row in rows] == [["native"]]
    assert facts == {
        "engine": "ensemble",
        "engine_findings": [{"engine": "native", "n_patterns": 1}, {"engine": "stock_pattern", "n_patterns": 0}],
    }


def test_an_engine_that_fails_leaves_the_rows_of_the_other(search):
    rows, facts = search(native=[_shape()], stock_pattern=RuntimeError("offline"))

    assert [row["source_engines"] for row in rows] == [["native"]]
    assert facts["partial_failure"] is True and facts["engine_errors"] == {"stock_pattern": "offline"}
    with pytest.raises(PatternsError, match="native: too few bars; stock_pattern: offline") as failed:
        search(native="too few bars", stock_pattern=RuntimeError("offline"))
    assert failed.value.payload["error_code"] == "pattern_engines_failed"


def test_our_own_engine_alone_needs_no_mention(search):
    assert search(engine=None, native=[]) == ([], {})
    assert search(engine="stock_pattern", stock_pattern=[]) == ([], {"engine": "stock_pattern"})
    with pytest.raises(ValueError, match="^too few bars$"):
        search(engine=None, native="too few bars")


def test_a_library_that_is_missing_is_an_error_with_its_address(ask, monkeypatch):
    monkeypatch.setattr(patterns_engines, "_load_stock_pattern_utils", lambda _: (None, "Install it from https://example.org"))
    answer = ask({"H1": random_bars(200, 1)}, mode="classic", engine="stock_pattern")

    assert (answer["success"], answer["error_code"]) == (False, "pattern_engines_failed")
    assert answer["error"] == "Install it from https://example.org"


@pytest.mark.parametrize("engine, valid", [("native,stock_pattern", True), ("precise_patterns", False)])
def test_engines_are_named_in_a_list(engine, valid):
    if valid:
        assert PatternsDetectRequest(symbol="EURUSD", mode="classic", engine=engine, ensemble=True).engine == engine
    else:
        with pytest.raises(ValueError, match="engine"):
            PatternsDetectRequest(symbol="EURUSD", mode="classic", engine=engine)


# ── One row per shape ────────────────────────────────────────────────────


def test_shapes_that_more_engines_found_come_first():
    """The mean of two scores was once lower than the better one, so that what both engines saw came last. And rows of
    the library, which all end at the newest bar and have no prices, came before ours."""
    ours = [_shape(10, 90, name="Double Top"), _shape(100, 190, name="Double Bottom")]
    theirs = [
        _shape(12, 199, name="Double Top", event_time=0.0), _shape(150, 199, name="Bull Flag", event_time=0.0),
    ]
    rows = in_order(merge_classic_ensemble({"native": ours, "stock_pattern": theirs}))

    assert [(row["name"], row["source_engines"]) for row in rows] == [
        ("Double Top", ["native", "stock_pattern"]), ("Double Bottom", ["native"]), ("Bull Flag", ["stock_pattern"]),
    ]


def test_the_same_shape_of_several_engines_is_one_row_whatever_their_order():
    """The third shape overlaps with both others, which are too far apart to be one shape without it."""
    rows = {"left": [_shape(0, 9), _shape(0, 9)], "right": [_shape(6, 15)], "bridge": [_shape(3, 12)]}
    results = [merge_classic_ensemble(dict(order)) for order in permutations(rows.items())]
    assert all(result == results[0] for result in results)
    pattern, = results[0]
    assert pattern == {**_shape(6, 15), "source_engines": ["bridge", "left", "right"]}
    assert len(merge_classic_ensemble({key: rows[key] for key in ("left", "right")})) == 2


@pytest.mark.parametrize("wide, tight, count", [((60, 200), (100, 140), 1), ((0, 40), (120, 160), 2)])
def test_a_shape_within_another_is_the_same_one(wide, tight, count):
    """One engine counts the bars up to the break, another only those between the peaks."""
    merged = merge_classic_ensemble({"native": [_shape(*tight)], "stock_pattern": [_shape(*wide)]})
    assert len(merged) == count
    others = merge_classic_ensemble({"native": [_shape()], "stock_pattern": [{**_shape(), "name": "Double Top"}]})
    assert len(others) == 2


@pytest.mark.parametrize("bars, count", [((10, 20, 30), 1), ((10, 20, 40), 1), ((10, 40, 50), 2)])
def test_rows_with_turning_points_are_one_shape_if_most_of_them_agree(bars, count):
    """The time that they share says little: two double tops can lie within each other."""
    first, second = (
        _shape(0, 60, points=[{"date": bar, "price": 1.0} for bar in own]) for own in ((10, 20, 30), bars)
    )
    assert len(merge_classic_ensemble({"0.8": [first], "1": [second]})) == count


def test_a_shape_that_both_engines_find_keeps_its_prices():
    """The rows of stock_pattern have none and always end at the newest bar, so that they once took the place of ours."""
    ours = _shape(10, 90, trigger_price=1.1, points=[{"date": bar, "price": 1.0} for bar in (10, 50, 90)])
    pattern, = merge_classic_ensemble({"native": [ours], "stock_pattern": [_shape(8, 120)]})
    assert pattern == {**ours, "source_engines": ["native", "stock_pattern"]}


def test_a_merged_pattern_that_is_completed_has_its_break():
    """The state once came from one version of the pattern and the rest from another that was still forming."""
    broken = _shape(0, 118, "completed", direction="bearish", breakout_date="2026-01-05T04:00Z")
    forming = _shape(0, 125, direction="bullish")
    expired = _shape(0, 130, "expired", direction="bullish")

    pattern, = merge_classic_ensemble({"a": [forming], "b": [broken], "c": [expired]})
    assert pattern == {**broken, "source_engines": ["a", "b", "c"]}
    pattern, = merge_classic_ensemble({"a": [forming], "c": [expired]})
    assert pattern["status"] == "forming"


def test_the_engines_together_answer_in_the_same_table(ask, monkeypatch):
    frame = bars_through(DOUBLE_TOP)
    first, last = pd.to_datetime(frame["time"].iloc[[40, -1]], unit="s")
    library = SimpleNamespace(
        get_max_min=lambda *_, **__: frame,
        find_double_top=lambda *_: {"pattern": "DTOP", "start": first, "end": last},
        find_triangles=lambda *_: {"pattern": "TRNG", "alt_name": "Ascending", "start": first, "end": last},
    )
    monkeypatch.setattr(patterns_engines, "_load_stock_pattern_utils", lambda _: (library, None))
    answer = ask({"H1": frame}, mode="classic", ensemble=True)

    assert answer["engine"] == "ensemble"
    assert [(row["name"], row["trigger_price"], row["source_engines"]) for row in answer["patterns"]] == [
        ("Double Top", 100.0, ["native", "stock_pattern"]), ("Ascending Triangle", None, ["stock_pattern"]),
    ]


def test_stock_pattern_cannot_invent_a_span_from_unresolved_timestamps(monkeypatch):
    frame = pd.DataFrame(
        {column: [1., 2., 3.] for column in ("open", "high", "low", "close", "volume")},
        index=pd.date_range("2026-01-01", periods=3, freq="h", tz="America/New_York"),
    )
    first, second, third = frame.index
    engine = SimpleNamespace(
        get_max_min=lambda *a, **k: frame,
        find_triangles=lambda *_: {"pattern": "TRNG", "start": first, "end": second},
        find_double_top=lambda *_: {"pattern": "DTOP", "start": second, "end": None},
        find_double_bottom=lambda *_: {"pattern": "DBOT", "start": third, "end": first},
    )
    monkeypatch.setattr(patterns_engines, "_load_stock_pattern_utils", lambda _: (engine, None))
    rows, error = patterns_engines._run_classic_engine_stock_pattern("TEST", frame, None, {})
    assert not error
    assert [(r["start_index"], r["end_index"]) for r in rows] == [(0, 1)]
    assert rows[0]["start_date"].startswith("2026-01-01T05:00")
    frame.iloc[1, 0] = float("nan")
    rows, error = patterns_engines._run_classic_engine_stock_pattern("TEST", frame, None, {})
    assert not rows and error
