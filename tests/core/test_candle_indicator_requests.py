import pytest

from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.services.data_service.candles import _normalize_indicator_spec
from mtdata.utils.indicators import _parse_ti_specs


@pytest.mark.parametrize("spec", [
    "sma(length=2,length=30)",
    '[{"name":"sma","params":{"length":2,"length":30}}]',
    '[{"name":"sma","name":"rsi"}]',
    [{"name": "sma", "params": {"length": 2, " length ": 30}}],
    [{"name": "sma", "params": [2], "kwargs": {"length": 30}}],
    [{"name": "sma", "length": 2}],
    [{"name": "sma(30)", "params": [2]}],
    [{"name": "sma,rsi"}],
    [{"params": [2]}],
    [{"name": " "}],
    [{"name": "macd", "params": ["12,26,9"]}],
    [{"name": "sma", "params": {"length=5,offset": 10}}],
])
def test_ambiguous_indicator_requests_cannot_silently_change_the_calculation(spec):
    with pytest.raises(ValueError, match="[Ii]ndicator"):
        DataFetchCandlesRequest(symbol="TEST", indicators=spec)


@pytest.mark.parametrize("spec", [
    [{"name": "sma(14)"}], [{"name": "sma", "params": [14]}], "sma=14",
])
def test_compact_and_structured_indicator_requests_agree(spec):
    request = DataFetchCandlesRequest(symbol="TEST", indicators=spec)
    assert _parse_ti_specs(_normalize_indicator_spec(request.indicators)) == [("sma", [14], {})]
