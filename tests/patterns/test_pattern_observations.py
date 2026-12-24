from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from mtdata.core import patterns
from mtdata.core.patterns import _patterns_detect_deps
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.core.patterns_support import _pattern_series
from mtdata.core.patterns_use_cases import run_patterns_detect
from mtdata.patterns.elliott import ElliottWaveConfig
from mtdata.patterns.ensemble import merge_classic_ensemble


@pytest.mark.parametrize("name", ["lookback", "top_k", "last_n_bars"])
def test_pattern_counts_require_whole_observations(name):
    for value in (True, "1.00000000000000001"):
        with pytest.raises(ValueError):
            PatternsDetectRequest(symbol="EURUSD", **{name: value})
    request = PatternsDetectRequest(symbol=" EURUSD.m ", **{name: "5.0"})
    assert request.symbol == "EURUSD.m" and getattr(request, name) == 5


def test_a_blank_symbol_is_rejected():
    with pytest.raises(ValueError):
        PatternsDetectRequest(symbol=" ")


def _classic(**options):
    return PatternsDetectRequest(symbol="TEST", mode="classic", engine="native,stock_pattern", **options)


@pytest.fixture
def detectors():
    frame = pd.DataFrame({**dict.fromkeys(("open", "high", "low", "close"), [1., 2., 3.]), "time": [10, 20, 30]})
    return replace(
        _patterns_detect_deps(), fetch_pattern_data=Mock(return_value=(frame, None)),
        run_classic_engine=Mock(return_value=([], None)),
    )


def _shape(start=0, end=2, status="forming", **fields):
    return {"name": "Triangle", "status": status, "start_index": start, "end_index": end, **fields}


def test_every_engine_is_named_even_if_it_finds_nothing(detectors):
    detectors.run_classic_engine.side_effect = [([_shape()], None), ([], None)]
    output = run_patterns_detect(_classic(detail="full"), detectors)
    assert output["engine"] == "ensemble"
    assert output["patterns"][0]["source_engines"] == ["native"]
    assert output["engine_findings"] == [
        {"engine": "native", "n_patterns": 1}, {"engine": "stock_pattern", "n_patterns": 0},
    ]


def test_an_engine_that_fails_leaves_the_rows_of_the_other(detectors):
    detectors.run_classic_engine.side_effect = [([_shape()], None), RuntimeError("offline")]
    output = run_patterns_detect(_classic(detail="full"), detectors)
    assert output["partial_failure"] and output["engine_errors"] == {"stock_pattern": "offline"}
    assert output["patterns"][0]["source_engines"] == ["native"]

    detectors.run_classic_engine.side_effect = [([], "too few bars"), RuntimeError("offline")]
    failed = run_patterns_detect(_classic(), detectors)
    assert (failed["success"], failed["error_code"]) == (False, "pattern_engines_failed")
    assert failed["error"] == "native: too few bars; stock_pattern: offline"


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
        _shape(0, 60, points=[{"index": bar, "price": 1.0} for bar in own]) for own in ((10, 20, 30), bars)
    )
    assert len(merge_classic_ensemble({"0.8": [first], "1": [second]})) == count


def test_a_shape_that_both_engines_find_keeps_its_prices():
    """The rows of stock_pattern have none and always end at the newest bar, so that they once took the place of ours."""
    ours = _shape(10, 90, trigger_price=1.1, points=[{"index": bar, "price": 1.0} for bar in (10, 50, 90)])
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


@pytest.fixture
def all_modes(detectors):
    candles = pd.DataFrame({"close": [1., 2., 3.], "time": [10, 20, 30]})
    candles.attrs["warmup_bars"] = 1
    return replace(
        detectors, fetch_candles=Mock(return_value=(candles, None)), format_candlestick_patterns=Mock(return_value=[]),
        format_elliott_patterns=Mock(return_value=[]), format_fractal_patterns=Mock(return_value=[]),
        format_harmonic_patterns=Mock(return_value=[]),
    )


def _all(**options):
    return PatternsDetectRequest(symbol="TEST", mode="all", detail="full", **options)


def test_all_mode_failed_detectors_supply_no_rows(all_modes):
    all_modes.format_candlestick_patterns.side_effect = ValueError("no candles")
    all_modes.run_classic_engine.return_value = ([_shape()], "missing engine")
    output = run_patterns_detect(_all(timeframe="H1", allow_partial=False), all_modes)
    assert output["error_code"] == "patterns_partial_failure" and output["failed_count"] == 2
    assert output["total_patterns"] == 0


def test_all_mode_timeframe_fetch_failure_keeps_independent_results_and_indices(all_modes):
    candle = {"name": "HAMMER", "direction": "bullish", "end_date": "2026-01-05T00:00Z"}
    all_modes.format_candlestick_patterns.return_value = [candle]
    good = all_modes.fetch_pattern_data.return_value
    all_modes.fetch_pattern_data.side_effect = [good, RuntimeError("offline"), good, good, good]
    output = run_patterns_detect(_all(), all_modes)
    assert output["failed_count"] == 4 and output["succeeded_count"] == 21
    assert all(item["timeframe"] == "H1" for item in output["failed_items"])
    assert {r["timeframe"] for r in output["candlestick"]["patterns"]} == set(output["timeframes"])
    assert "timeframe" not in candle


@pytest.mark.parametrize("section,config", [
    ("classic", {"max_pattern_span_bars": 1.3}), ("harmonic", {"ratio_tolerance": True}),
    ("fractal", {"right_bars": "2.00000000000000001"}), ("elliott", {"swing_atr": True}),
    ("elliott", {"validate": "bad"}), ("classic", {"tolerance_atr": float("nan")}),
    ("classic", {"scan_historical": 2}), ("harmonic", "wrong"),
])
def test_invalid_nested_controls_fail_only_their_own_detector(all_modes, section, config):
    result = run_patterns_detect(_all(timeframe="H1", config={section: config}), all_modes)
    assert result["failed_count"] == 1 and result["failed_items"][0]["section"] == section
    assert result[section]["patterns"] == []
    engine = all_modes.run_classic_engine if section == "classic" else getattr(all_modes, f"format_{section}_patterns")
    engine.assert_not_called()


def test_nested_override_can_repair_one_detector_without_hiding_invalid_shared_control(all_modes):
    output = run_patterns_detect(_all(
        timeframe="H1", config={"swing_atr": -1, "elliott": {"swing_atr": 5}},
    ), all_modes)
    assert set(output["errors"]) == {"classic", "harmonic"}
    all_modes.format_elliott_patterns.assert_called_once()


def test_combined_scan_reads_the_requested_history_of_every_timeframe(all_modes):
    """Weekly bars were once cut to 52 without a word, too few for most shapes."""
    output = run_patterns_detect(_all(lookback=400), all_modes)
    assert [call.args[1:3] for call in all_modes.fetch_pattern_data.call_args_list] == [
        (timeframe, 400) for timeframe in output["timeframes"]
    ]
    assert [call.args[1:3] for call in all_modes.fetch_candles.call_args_list] == [
        (timeframe, 400) for timeframe in output["timeframes"]
    ]


def test_scoped_detector_settings_preserve_independent_timeframe_defaults(all_modes):
    output = run_patterns_detect(_all(timeframe="W1", config={
        "classic": {"native_multiscale": True, "max_pattern_age_bars": 31},
        "elliott": {"swing_atr": 2, "max_pattern_span_bars": 43},
    }), all_modes)
    assert not output["failed_count"]
    classic, options = all_modes.run_classic_engine.call_args.args[-2:]
    elliott = all_modes.format_elliott_patterns.call_args.args[1]
    assert options["native_multiscale"]
    assert classic.max_pattern_age_bars == 31
    assert elliott.max_pattern_span_bars == 43 and classic.max_pattern_span_bars == 250
    assert elliott.swing_atr == 2.0


def test_bad_candlestick_namespace_cannot_fall_back_to_defaults(all_modes):
    result = run_patterns_detect(_all(timeframe="H1", config={"candlestick": {"typo": 1}}), all_modes)
    assert set(result["errors"]) == {"candlestick"}
    all_modes.fetch_candles.assert_not_called()


@pytest.mark.parametrize("mode", ["all", "elliott"])
def test_a_timeframe_that_fails_does_not_stop_an_elliott_scan(all_modes, mode):
    good = all_modes.fetch_pattern_data.return_value
    count = 5 if mode == "all" else 3
    all_modes.fetch_pattern_data.side_effect = [good, RuntimeError("offline")] + [good] * (count - 2)
    row = [{"name": "Impulse", "status": "confirmed"}]
    all_modes.format_elliott_patterns.side_effect = [row, RuntimeError("wave fit failed")] + [row] * (count - 3)
    output = run_patterns_detect(PatternsDetectRequest(mode=mode, symbol="TEST", detail="full"), all_modes)
    errors = output["errors"]["elliott"] if mode == "all" else output["failed_timeframes"]
    assert set(errors.values()) == {"offline", "wave fit failed"}
    assert output.get("elliott", output)["n_patterns"] == count - 2


@pytest.mark.parametrize("clock, key", [("string", "series_time"), ("epoch", "series_epoch")])
def test_a_series_keeps_one_place_per_bar(clock, key):
    """The indices of the rows count in it."""
    series = _pattern_series(pd.DataFrame({"time": [60, float("nan"), 180], "close": [float("inf"), 2., 3.]}), clock)
    assert series["series_close"] == [None, 2., 3.]
    assert series[key][1] is None and series[key][0] < series[key][2]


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
    monkeypatch.setattr(patterns, "_load_stock_pattern_utils", lambda _: (engine, None))
    rows, error = patterns._run_classic_engine_stock_pattern("TEST", frame, None, {})
    assert not error
    assert [(r["start_index"], r["end_index"]) for r in rows] == [(0, 1)]
    assert rows[0]["start_date"].startswith("2026-01-01T05:00")
    frame.iloc[1, 0] = float("nan")
    rows, error = patterns._run_classic_engine_stock_pattern("TEST", frame, None, {})
    assert not rows and error


@pytest.mark.parametrize("config", [
    {"native_multiscale": 2},
    {"native_scale_factors": [True, .8]}, {"native_scales": "1.0,bad"},
    {"stock_bars_left": 1.5}, {"stock_bars_right": False},
])
def test_invalid_engine_adapter_config_fails_before_fetch(detectors, config):
    output = run_patterns_detect(_classic(config=config), detectors)
    assert output["error_code"] == "invalid_parameter"
    detectors.fetch_pattern_data.assert_not_called()


@pytest.mark.parametrize("engine, valid", [("native,stock_pattern", True), ("precise_patterns", False)])
def test_engines_are_named_in_a_list(engine, valid):
    if valid:
        assert PatternsDetectRequest(symbol="EURUSD", mode="classic", engine=engine, ensemble=True).engine == engine
    else:
        with pytest.raises(ValueError, match="engine"):
            PatternsDetectRequest(symbol="EURUSD", mode="classic", engine=engine)


def test_unknown_elliott_timeframes_do_not_become_m1():
    assert patterns._resolve_elliott_scan_timeframes(ElliottWaveConfig(scan_timeframes=["HOUR", "H1h"])) == []
