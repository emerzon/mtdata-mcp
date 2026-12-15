from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from mtdata.core import patterns
from mtdata.core.patterns import _patterns_detect_deps
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.core.patterns_use_cases import run_patterns_detect
from mtdata.patterns.enrichment import _apply_confidence_delta
from mtdata.patterns.ensemble import merge_classic_ensemble


@pytest.mark.parametrize("name", ["lookback", "top_k", "min_gap", "last_n_bars"])
def test_pattern_counts_require_whole_observations(name):
    for value in (True, "1.00000000000000001"):
        with pytest.raises(ValueError):
            PatternsDetectRequest(symbol="EURUSD", **{name: value})
    request = PatternsDetectRequest(symbol=" EURUSD.m ", **{name: "5.0"})
    assert request.symbol == "EURUSD.m" and getattr(request, name) == 5


@pytest.mark.parametrize("params", [{"min_strength": False}, {"min_strength": True}, {"symbol": " "}])
def test_pattern_filters_reject_blank_symbols_and_boolean_scores(params):
    with pytest.raises(ValueError):
        PatternsDetectRequest(**{"symbol": "TEST", **params})


def _classic(**options):
    return PatternsDetectRequest(symbol="TEST", mode="classic", engine="native,stock_pattern", **options)


@pytest.fixture
def detectors():
    frame = pd.DataFrame({"close": [1., 2., 3.], "time": [10, 20, 30]})
    return replace(
        _patterns_detect_deps(), fetch_pattern_data=Mock(return_value=(frame, None)),
        run_classic_engine=Mock(return_value=([], None)), enrich_classic_patterns=lambda rows, *_: rows,
    )


@pytest.mark.parametrize("weights", [
    {"native": False}, {"native": float("inf")}, {"native": -1}, {"other": 1},
    {"native": 0, "stock_pattern": 0}, {"stock-pattern": 1, "Stock_Pattern": 0},
])
def test_invalid_weights_fail_before_data_fetch_even_for_empty_scans(detectors, weights):
    for options in ({"ensemble_weights": weights}, {"config": {"ensemble_weights": weights}}):
        output = run_patterns_detect(_classic(**options), detectors)
        assert output["error_code"] == "invalid_parameter"
    detectors.fetch_pattern_data.assert_not_called()


def test_excluded_engine_cannot_change_empty_scan_or_mask_a_failure(detectors):
    request = _classic(ensemble_weights={"stock_pattern": 0})
    empty = run_patterns_detect(request, detectors)
    assert empty["engine"] == "ensemble" and empty["engines_run"] == ["native"]
    assert empty["n_patterns"] == 0 and empty["ensemble_weights"]["stock_pattern"] == 0
    assert detectors.run_classic_engine.call_count == 1
    detectors.run_classic_engine.return_value = ([], "unavailable")
    failed = run_patterns_detect(request, detectors)
    assert not failed["success"] and failed["engine_errors"] == {"native": "unavailable"}


def test_ensemble_identity_is_independent_of_number_of_successful_detections(detectors):
    pattern = {"name": "Triangle", "status": "forming", "start_index": 0, "end_index": 2, "confidence": .8}
    detectors.run_classic_engine.side_effect = [([pattern], None), ([], None)]
    output = run_patterns_detect(_classic(ensemble_weights={"native": 2}, detail="full"), detectors)
    assert output["engine"] == "ensemble"
    assert output["patterns"][0]["source_engines"] == ["native"]
    assert [row["n_patterns"] for row in output["engine_findings"]] == [1, 0]


@pytest.mark.parametrize("weight", [1e308, 5e-324])
def test_ensemble_consensus_is_invariant_to_extreme_weight_scaling(detectors, weight):
    row = {"name": "Triangle", "status": "forming", "start_index": 0, "end_index": 2, "confidence": .8}
    detectors.run_classic_engine.side_effect = [([row, row], None), ([{**row, "confidence": .4}], None)]
    output = run_patterns_detect(_classic(
        ensemble_weights={"native": weight, "stock_pattern": weight}, detail="full",
    ), detectors)
    assert output["patterns"][0]["confidence"] == pytest.approx(.6)
    breakdown = output["ensemble_breakdown"]
    assert [item["effective_weight"] for item in breakdown] == [.5, .5]
    if weight > 1:
        assert breakdown[0]["contribution_score"] is None


def test_late_bridge_merges_both_components_with_one_vote_per_engine():
    def triangle(start, score):
        return {"name": "Triangle", "start_index": start, "end_index": start + 9, "confidence": score}

    rows = {"left": [triangle(0, .8), triangle(0, .2)], "right": [triangle(6, .8)], "bridge": [triangle(3, .5)]}
    results = [merge_classic_ensemble(dict(order), {}) for order in permutations(rows.items())]
    assert all(result == results[0] for result in results)
    pattern, = results[0]
    assert pattern["confidence"] == pytest.approx(.7)
    assert pattern["support_count"] == 3 and pattern["end_index"] == 15
    assert len(merge_classic_ensemble(rows, {"bridge": 0})) == 2


@pytest.mark.parametrize("invalid", [
    {"confidence": float("nan")}, {"confidence": True}, {"confidence": -1}, {"confidence": 1.01},
    {"confidence": "bad"}, {"start_index": 2.5}, {"end_index": -1}, {"end_index": None},
])
def test_malformed_detection_cannot_promote_or_outvote_a_valid_pattern(invalid):
    good = {"name": "Triangle", "start_index": 2, "end_index": 9, "confidence": .6, "status": "forming"}
    bad = {**good, "status": "completed", **invalid}
    result, = merge_classic_ensemble({"first": [bad], "second": [good]}, {})
    assert result["source_engines"] == ["second"]
    assert result["confidence"] == .6 and result["status"] == "forming"


def test_classic_engine_exception_keeps_verified_sibling_and_reweights_breakdown(detectors):
    row = {"name": "Triangle", "status": "forming", "start_index": 0, "end_index": 2, "confidence": .6}
    detectors.run_classic_engine.side_effect = [([row], None), RuntimeError("offline")]
    output = run_patterns_detect(_classic(detail="full"), detectors)
    assert output["partial_failure"] and output["engine_errors"] == {"stock_pattern": "offline"}
    assert output["patterns"][0]["support_count"] == 1
    assert output["ensemble_breakdown"][0]["effective_weight"] == 1


@pytest.fixture
def all_modes(detectors):
    return replace(
        detectors, detect_candlestick_patterns=Mock(return_value={"data": []}),
        format_elliott_patterns=Mock(return_value=[]), format_fractal_patterns=Mock(return_value=[]),
        format_harmonic_patterns=Mock(return_value=[]),
    )


def _all(**options):
    return PatternsDetectRequest(symbol="TEST", mode="all", detail="full", **options)


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
@pytest.mark.parametrize("end, active", [(159, True), (149, False), (159.5, False), (True, False)])
def test_latest_candle_uses_full_frame_before_top_k(all_modes, detail, end, active):
    from mtdata.core.market_snapshot import _latest_bar_has_pattern

    all_modes.detect_candlestick_patterns.return_value = {
        "index_frame_bars": 160, "candles": 150,
        "data": [
            {"pattern": "Hammer", "direction": "bullish", "confidence": .9, "end_index": 158},
            {"pattern": "Doji", "direction": "neutral", "confidence": .6, "end_index": end},
        ],
    }
    request = PatternsDetectRequest(symbol="TEST", mode="candlestick", lookback=150, top_k=1, detail=detail)
    result = run_patterns_detect(request, all_modes)
    if detail == "summary":
        assert [r["name"] for r in result["highlights"]] == ["Hammer"]
    assert result["latest_bar_has_pattern"] is active
    assert _latest_bar_has_pattern(result) is active


def test_oversized_recency_filter_does_not_expose_warmup_candles(monkeypatch):
    from mtdata.patterns.candlestick import detect_candlestick_patterns
    from tests.patterns.test_patterns_candlestick import _install_fake_aggregate_backend

    _install_fake_aggregate_backend(monkeypatch, catalog=["doji"], signals={"doji": [100., 100.]})
    result = detect_candlestick_patterns(
        symbol="TEST", timeframe="H1", limit=1, last_n_bars=2,
        min_gap=0, min_strength=0, robust_only=False, whitelist="doji", top_k=2,
    )
    assert result["index_frame_bars"] == 2
    assert [r["end_index"] for r in result["data"]] == [1]


@pytest.mark.parametrize("observed, window", [(150, 3), (2, 2)])
def test_candlestick_status_reports_actual_filter_window(all_modes, observed, window):
    all_modes.detect_candlestick_patterns.return_value = {
        "candles": observed, "requested_lookback": 150,
        "data": [{"pattern": "Hammer", "direction": "bullish", "confidence": .9}],
    }
    request = PatternsDetectRequest(symbol="TEST", mode="candlestick", lookback=150, last_n_bars=3, detail="summary")
    result = run_patterns_detect(request, all_modes)
    assert result["status_window_bars"] == result["effective_window"]["pattern_filter_bars"] == window


def test_candlestick_summary_preserves_conflict_outside_ranked_preview(all_modes):
    all_modes.detect_candlestick_patterns.return_value = {"data": [
        {"pattern": "Hammer", "direction": "bullish", "confidence": .9},
        {"pattern": "Star", "direction": "bearish", "confidence": .7},
    ]}
    result = run_patterns_detect(
        PatternsDetectRequest(symbol="TEST", mode="candlestick", top_k=1, detail="summary"), all_modes,
    )
    assert len(result["highlights"]) == 1
    assert result["conflict"] == "both_bullish_and_bearish_patterns_present"


def test_all_mode_failed_detectors_cannot_supply_highlights(all_modes):
    stale = {"name": "Triangle", "status": "forming", "confidence": 1., "bias": "bullish"}
    all_modes.detect_candlestick_patterns.return_value = {"success": False, "data": [stale]}
    all_modes.run_classic_engine.return_value = ([stale], "missing engine")
    output = run_patterns_detect(_all(timeframe="H1", allow_partial=False), all_modes)
    assert output["error_code"] == "patterns_partial_failure" and output["failed_count"] == 2
    assert output["total_patterns"] == 0 and output["highlights"] == []


def test_all_mode_timeframe_fetch_failure_keeps_independent_results_and_indices(all_modes):
    candle = {"pattern": "Hammer", "confidence": .75, "direction": "bullish", "end_index": 2}
    all_modes.detect_candlestick_patterns.return_value = {"data": [candle], "candles": 3}
    good = all_modes.fetch_pattern_data.return_value
    all_modes.fetch_pattern_data.side_effect = [good, RuntimeError("offline"), good, good, good]
    output = run_patterns_detect(_all(), all_modes)
    assert output["failed_count"] == 4 and output["succeeded_count"] == 21
    assert all(item["timeframe"] == "H1" for item in output["failed_items"])
    assert {r["timeframe"] for r in output["candlestick"]["patterns"]} == set(output["timeframes"])
    assert "timeframe" not in candle and "relevance" not in candle


@pytest.mark.parametrize("section,config", [
    ("classic", {"min_distance": 1.3}), ("harmonic", {"min_confidence": True}),
    ("fractal", {"right_bars": "2.00000000000000001"}), ("elliott", {"recent_bars": True}),
    ("elliott", {"validate": "bad"}), ("classic", {"min_confidence": float("nan")}),
    ("classic", {"use_robust_fit": 2}), ("harmonic", "wrong"),
])
def test_invalid_nested_controls_fail_only_their_own_detector(all_modes, section, config):
    result = run_patterns_detect(_all(timeframe="H1", config={section: config}), all_modes)
    assert result["failed_count"] == 1 and result["failed_items"][0]["section"] == section
    assert result[section]["patterns"] == []
    engine = all_modes.run_classic_engine if section == "classic" else getattr(all_modes, f"format_{section}_patterns")
    engine.assert_not_called()


def test_nested_override_can_repair_one_detector_without_hiding_invalid_shared_control(all_modes):
    output = run_patterns_detect(_all(
        timeframe="H1", config={"min_distance": 1.5, "classic": {"min_distance": 5}},
    ), all_modes)
    assert set(output["errors"]) == {"harmonic", "elliott"}
    all_modes.run_classic_engine.assert_called_once()


def test_scoped_detector_settings_preserve_independent_timeframe_defaults(all_modes):
    output = run_patterns_detect(_all(timeframe="W1", config={
        "classic": {"native_multiscale": True, "max_pattern_age_bars": 31},
        "elliott": {"recent_bars": 7, "max_pattern_span_bars": 43},
        "use_volume_confirmation": True, "candlestick": {"use_volume_confirmation": False},
    }), all_modes)
    assert not output["failed_count"]
    classic, options = all_modes.run_classic_engine.call_args.args[-2:]
    elliott = all_modes.format_elliott_patterns.call_args.args[1]
    assert options["native_multiscale"] and classic.use_volume_confirmation
    assert classic.max_pattern_age_bars == 31 and elliott.max_pattern_age_bars is not None
    assert elliott.max_pattern_span_bars == 43 and classic.max_pattern_span_bars < 43
    assert elliott.recent_bars == 7
    assert all_modes.detect_candlestick_patterns.call_args.kwargs["config"] == {"use_volume_confirmation": False}


def test_bad_candlestick_namespace_cannot_fall_back_to_defaults(all_modes):
    result = run_patterns_detect(_all(timeframe="H1", config={"candlestick": {"typo": 1}}), all_modes)
    assert set(result["errors"]) == {"candlestick"}
    all_modes.detect_candlestick_patterns.assert_not_called()


@pytest.mark.parametrize("mode", ["all", "elliott"])
def test_elliott_denoise_decision_uses_each_frame_and_isolates_failures(all_modes, mode):
    raw, _ = all_modes.fetch_pattern_data.return_value
    smoothed = raw.copy()
    smoothed.attrs["pattern_denoise_applied"] = True
    count = 5 if mode == "all" else 3
    all_modes.fetch_pattern_data.side_effect = [(smoothed, None), RuntimeError("offline")] + [(raw, None)] * (count - 2)
    flags = []

    def detect(frame, config):
        flags.append(config._external_denoise_applied)
        if len(flags) == 2:
            raise RuntimeError("wave fit failed")
        return [{"wave_type": "Impulse", "status": "forming", "confidence": .8}]

    all_modes.format_elliott_patterns.side_effect = detect
    output = run_patterns_detect(PatternsDetectRequest(mode=mode, symbol="TEST", detail="full"), all_modes)
    assert flags == [True] + [False] * (count - 2)
    errors = output["errors"]["elliott"] if mode == "all" else output["failed_timeframes"]
    assert set(errors.values()) == {"offline", "wave fit failed"}
    assert output.get("elliott", output)["n_patterns"] == count - 2


@pytest.mark.parametrize("mode", ["all", "elliott", "classic"])
@pytest.mark.parametrize("clock", ["string", "epoch"])
def test_incomplete_series_preserve_bar_alignment_across_modes(all_modes, mode, clock):
    frame, _ = all_modes.fetch_pattern_data.return_value
    frame["time"] = [60, float("nan"), 180]
    frame["close"] = [float("inf"), 2., 3.]
    output = run_patterns_detect(PatternsDetectRequest(
        mode=mode, symbol="TEST", detail="full", include_series=True, series_time=clock,
    ), all_modes)
    series = output if mode == "classic" else output["series_by_timeframe"]["H1"]
    assert series["series_close"] == [None, 2., 3.]
    times = series["series_epoch" if clock == "epoch" else "series_time"]
    assert len(times) == 3 and times[1] is None and times[0] < times[2]


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -.1, 1.01, True, "bad"])
def test_invalid_fit_cannot_turn_into_a_perfect_match_or_gain_confirmation(monkeypatch, bad):
    def triangle(score):
        return SimpleNamespace(
            confidence=score, start_time=10, end_time=30, name="Triangle",
            status="completed", start_index=0, end_index=2, details={},
        )

    monkeypatch.setattr(patterns, "_detect_classic_patterns", lambda *_: [triangle(bad), triangle(0)])
    rows = patterns._format_classic_native_patterns(pd.DataFrame({"close": [1, 2, 3]}), None)
    assert [row["confidence"] for row in rows] == [0]
    rejected = {"confidence": bad, "strength": 1.}
    assert _apply_confidence_delta(rejected, .1) == 0
    assert patterns._summarize_pattern_bias([{"bias": "bullish", **rejected}, {"bias": "bearish"}]) is None


def test_ensemble_diagnostics_count_only_visible_valid_detections(detectors):
    row = {"name": "Triangle", "status": "developing", "start_index": 0, "end_index": 2, "confidence": 0}
    detectors.run_classic_engine.side_effect = [
        ([{**row, "confidence": float("nan")}, row], None),
        ([{**row, "start_index": -1}, {**row, "name": "Other", "status": "confirmed"}], None),
    ]
    result = run_patterns_detect(_classic(detail="full"), detectors)
    assert result["rejected_detections"] == {"native": 1, "stock_pattern": 1}
    assert [item["n_patterns"] for item in result["engine_findings"]] == [1, 0]
    assert [item["n_patterns"] for item in result["ensemble_breakdown"]] == [1, 0]
    assert [item["top_confidence"] for item in result["ensemble_breakdown"]] == [0, None]


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
def test_combined_scan_keeps_provisional_structures_out_of_bias_and_highlights(all_modes, detail):
    all_modes.format_harmonic_patterns.return_value = [
        {"name": "Candidate", "bias": "bullish", "confidence": .99, "signal_eligible": False},
        {"name": "Old", "bias": "bullish", "confidence": .98, "lifecycle": "expired"},
        {"name": "Current", "bias": "bearish", "confidence": .6, "signal_eligible": True},
    ]
    result = run_patterns_detect(_all(timeframe="H1").model_copy(update={"detail": detail}), all_modes)
    bias = result.get("harmonic", result)["signal_bias"]
    assert bias["net_bias"] == "bearish" and not bias["conflict"]
    assert [item["name"] for item in result["highlights"]] == ["Current"]
    if detail == "full":
        assert result["harmonic"]["n_patterns"] == 3


def test_single_mode_bias_and_review_do_not_promote_rounded_scores(all_modes):
    all_modes.format_harmonic_patterns.return_value = [
        {"name": "Second", "bias": "bullish", "confidence": .49993},
        {"name": "Best", "bias": "bullish", "confidence": .49994},
        {"name": "Blocked", "bias": "bearish", "confidence": .99, "signal_eligible": False},
    ]
    request = PatternsDetectRequest(symbol="TEST", mode="harmonic", detail="full")
    output = run_patterns_detect(request, all_modes)
    bias = output["summary"]["signal_bias"]
    assert bias["strongest_bullish"]["pattern"] == "Best" and not bias["conflict"]
    compact = run_patterns_detect(request.model_copy(update={"detail": "compact"}), all_modes)
    assert compact["pattern_status"] == "uncertain" and not compact["review_recommended"]


@pytest.mark.parametrize("mode", ["candlestick", "classic", "elliott", "harmonic", "fractal"])
def test_ranked_preview_is_consistent_across_output_formats(all_modes, mode):
    rows = [
        {"name": name, "pattern": name, "wave_type": name, "status": "active" if mode == "fractal" else "forming",
         "bias": "bullish" if score > .5 else "bearish", "confidence": score, "end_index": end, "start_index": 0}
        for name, score, end in [
            ("Low", .3, 2), ("First", .8, 1), ("Latest", .8, 2), ("Tie", .8, 1), ("Best", .80001, 0),
        ]
    ]
    all_modes.detect_candlestick_patterns.return_value = {"data": rows, "count": len(rows)}
    all_modes.run_classic_engine.return_value = (rows, None)
    for detector in (all_modes.format_elliott_patterns, all_modes.format_harmonic_patterns, all_modes.format_fractal_patterns):
        detector.return_value = rows
    request = PatternsDetectRequest(symbol="TEST", mode=mode, timeframe="H1", top_k=3)
    for detail in ("compact", "standard", "summary", "full"):
        output = run_patterns_detect(request.model_copy(update={"detail": detail}), all_modes)
        shown = output.get("data", output.get("patterns", output.get("top_patterns", output.get("highlights"))))
        if detail == "full":
            assert len(shown) == 5
        else:
            assert [row["name"] for row in shown] == ["Best", "Latest", "First"]
        if detail == "standard":
            assert output["available_count"] == 5
            if mode in {"classic", "harmonic", "fractal"}:
                assert output["summary"]["signal_bias"]["bearish_patterns"] == 1


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
def test_combined_ranking_uses_precise_fit_and_only_observed_recency(all_modes, detail):
    all_modes.format_harmonic_patterns.return_value = [
        {"name": name, "confidence": score, "end_index": end}
        for name, score, end in [
            ("Outside", .99, 3), ("Fractional", .99, 2.5), ("Bad", float("nan"), 2),
            ("Close", .70001, 2), ("Best", .70002, 2),
        ]
    ]
    request = _all(timeframe="H1", top_k=1).model_copy(update={"detail": detail})
    output = run_patterns_detect(request, all_modes)
    assert output["highlights"][0]["name"] == "Best"
    if detail != "summary":
        assert output["harmonic"]["patterns"][0]["name"] == "Best"
    if detail == "full":
        assert output["harmonic"]["patterns"][-1]["relevance"] is None


def test_latest_fractal_context_compares_event_times_across_timeframes(all_modes):
    def observations(index, date):
        return [
            {"name": "Support", "level_state": "active", "direction": "bullish", "confidence": .7,
             "confirmation_index": index, "confirmation_date": date, "level_price": 1.},
            {"name": "Break", "level_state": "broken", "breakout_direction": "bearish", "confidence": .7,
             "breakout_index": index, "breakout_date": date, "level_price": 1.},
        ]

    all_modes.format_fractal_patterns.side_effect = [
        observations(140, "2026-03-01T10:00Z"), [], [], observations(2, "2026-03-02T10:00Z"), [],
    ]
    result = run_patterns_detect(_all(include_completed=True), all_modes)["fractal"]
    assert result["active_levels"]["bullish"]["timeframe"] == "D1"
    assert result["latest_breakouts"]["bearish"]["timeframe"] == "D1"


@pytest.mark.parametrize("point", [None, .01])
def test_hidden_breaks_and_bucket_width_cannot_supply_fractal_confluence(all_modes, point):
    all_modes.format_fractal_patterns.return_value = [
        {"name": "Break", "status": "broken", "level_price": 10., "confidence": .7},
        {"name": "Support", "status": "active", "level_price": 11., "confidence": .6},
    ]
    deps = replace(all_modes, compute_volume_profile_payload=lambda **_: {
        "success": True, "price_point": point, "bucket_size": 1., "levels": [{"price": 10., "level": "POC"}],
    })
    result = run_patterns_detect(PatternsDetectRequest(
        mode="fractal", symbol="TEST", config={"volume_profile": True}, detail="full",
    ), deps)
    assert result["n_patterns"] == 1
    if point is None:
        assert result["n_volume_profile_compared"] == 0 and "n_volume_profile_confluences" not in result
        assert "within_tolerance" not in result["patterns"][0]["volume_profile_confluence"]
    else:
        assert result["n_volume_profile_compared"] == 1 and result["n_volume_profile_confluences"] == 0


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
    {"native_multiscale": 2}, {"native_multiscale_overlap": float("nan")},
    {"native_scale_factors": [True, .8]}, {"native_scales": "1.0,bad"},
    {"stock_bars_left": 1.5}, {"stock_bars_right": False},
])
def test_invalid_engine_adapter_config_fails_before_fetch(detectors, config):
    output = run_patterns_detect(_classic(config=config), detectors)
    assert output["error_code"] == "invalid_parameter"
    detectors.fetch_pattern_data.assert_not_called()


def test_native_multiscale_respects_string_false_and_keeps_distinct_scales(monkeypatch):
    row = {"name": "Triangle", "start_index": 0, "end_index": 2, "confidence": .6}
    detect = Mock(side_effect=lambda *_: [dict(row)])
    monkeypatch.setattr(patterns, "_format_classic_native_patterns", detect)
    cfg = patterns._ClassicCfg()
    options = {"native_scale_factors": [1., 1.001], "native_multiscale": "false"}
    patterns._run_classic_engine_native("TEST", pd.DataFrame(), cfg, options)
    detect.assert_called_once()
    options["native_multiscale"] = "true"
    rows, _ = patterns._run_classic_engine_native("TEST", pd.DataFrame(), cfg, options)
    assert rows[0]["details"]["native_scale_factors"] == [1., 1.001]
