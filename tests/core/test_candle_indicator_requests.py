import numpy as np
import pandas as pd
import pytest

from mtdata.core.data.requests import DataFetchCandlesRequest
from mtdata.services.data_service.candles import _normalize_indicator_spec
from mtdata.utils.indicators import _apply_ta_indicators, _parse_ti_specs, pta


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


@pytest.mark.parametrize("spec", [
    "atr(length=14,mamode=ema)", "atr(14,EMA)",
    [{"name": "atr", "params": {"length": 14, "mamode": "ema"}}],
])
def test_requested_moving_average_reaches_candle_calculation(spec):
    request = DataFetchCandlesRequest(symbol="TEST", indicators=spec)
    close = 100 + np.sin(np.arange(100))
    frame = pd.DataFrame({"close": close, "high": close + 0.1, "low": close - 0.1})
    expected = pta.atr(frame.high, frame.low, frame.close, length=14, mamode="ema")
    added = _apply_ta_indicators(frame, _normalize_indicator_spec(request.indicators))
    assert added == [expected.name]
    np.testing.assert_allclose(frame[added[0]], expected, equal_nan=True)


@pytest.mark.parametrize("spec", ["atr(mamode=typo)", "atr(mamode=1)", "atr(mamode=ema,talib=true)"])
def test_unsupported_moving_average_cannot_fall_back_to_another_mode(spec):
    with pytest.raises(ValueError, match="mamode"):
        _apply_ta_indicators(pd.DataFrame({"close": range(100)}), spec)
