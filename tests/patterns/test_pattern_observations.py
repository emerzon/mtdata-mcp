from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from mtdata.core.patterns import _patterns_detect_deps
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.core.patterns_use_cases import run_patterns_detect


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
