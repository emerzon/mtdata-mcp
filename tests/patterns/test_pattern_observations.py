import pytest

from mtdata.core.patterns_requests import PatternsDetectRequest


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
