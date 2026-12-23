"""Repeated forecasts may share bars that were loaded once."""

from functools import partial

import pytest

from mtdata.forecast import volatility as vol
from mtdata.services.data_service import fetch_history_frame
from tests.analytics.strategies._broker import Broker

from ._helpers import GARCH_METHODS, PriceHistory, waves

AS_OF = "2024-05-01T10:00Z"
FORTY_DAYS = {"days": 40}


def _needs(**request):
    return vol.volatility_bars_needed(**{"symbol": "BTCUSD", "timeframe": "H1", "horizon": 3, **request})


def _loaded(history, *timeframes):
    return vol.loaded_volatility_bars("BTCUSD", {timeframe: history.bars(timeframe) for timeframe in timeframes})


@pytest.mark.parametrize("method, params", [
    *((method, None) for method in (
        "adaptive", "ewma", "parkinson", "gk", "rs", "yang_zhang", "rolling_std", "realized_kernel", "garch", "egarch",
        "theta",
    )),
    ("har_rv", FORTY_DAYS),
    ("ensemble", {"methods": ["adaptive", "har_rv"], "method_params": {"har_rv": FORTY_DAYS}}),
])
def test_loaded_bars_give_the_same_forecast_without_another_request(method, params):
    if method in GARCH_METHODS:
        pytest.importorskip("arch")
    history = PriceHistory(130, size=waves)
    alone = history.forecast("H1", 3, method, params=params, as_of=AS_OF, detail="full")
    assert alone["success"] is True, alone
    history.calls.clear()
    with _loaded(history, *_needs(method=method, params=params)):
        shared = history.forecast("H1", 3, method, params=params, as_of=AS_OF, detail="full")
    assert history.calls == []
    assert shared == alone


@pytest.mark.parametrize("timeframe, as_of", [
    *(("H1", as_of) for as_of in ("2024-03-05T10:00Z", "2024-03-05", "2024-03-05T10:30Z", "2024-03-05T10:59:59Z")),
    *(("D1", as_of) for as_of in ("2024-03-05T00:00Z", "2024-03-05T23:59:59Z")),
])
def test_only_bars_that_the_loader_would_return_are_used(monkeypatch, timeframe, as_of):
    bars = PriceHistory(90, size=waves).bars(timeframe).assign(tick_volume=1, spread=0, real_volume=0)
    monkeypatch.setattr(vol, "fetch_history_frame", partial(fetch_history_frame, gateway=Broker(bars)))

    def forecast():
        return vol.forecast_volatility("TEST", timeframe, 1, "ewma", params={"lookback": 40}, as_of=as_of)

    alone = forecast()
    assert alone["success"] is True, alone
    with vol.loaded_volatility_bars("TEST", {timeframe: bars}):
        monkeypatch.setattr(vol, "fetch_history_frame", None)
        assert forecast() == alone


def test_too_few_loaded_bars_are_not_used():
    history = PriceHistory(130, size=waves)
    with vol.loaded_volatility_bars("BTCUSD", {"H1": history.bars("H1").iloc[-400:]}):
        assert history.forecast("H1", 1, "ewma", params={"lookback": 600}, as_of=AS_OF)["success"] is True
        # Another symbol, a forecast of now, and other timeframes load their own bars, too.
        assert history.forecast("H1", 1, "ewma", params={"lookback": 20}, symbol="ETHUSD", as_of=AS_OF)["success"] is True
        assert history.forecast("H1", 1, "ewma", params={"lookback": 20})["success"] is True
        assert history.forecast("D1", 1, "ewma", params={"lookback": 20}, as_of=AS_OF)["success"] is True
        assert [call["timeframe"] for call in history.calls] == ["H1", "H1", "H1", "D1"]
        assert history.forecast("H1", 1, "ewma", params={"lookback": 20}, as_of=AS_OF)["success"] is True
        assert len(history.calls) == 4


def test_bars_are_shared_only_inside_the_block():
    history = PriceHistory(60)
    with pytest.raises(KeyError), _loaded(history, "H1"):
        raise KeyError
    history.forecast("H1", 1, "ewma", params={"lookback": 20}, as_of="2024-02-20T10:00Z")
    assert len(history.calls) == 1


@pytest.mark.parametrize("method, params", [
    ("ewma", {"lookback": 150}), ("rolling_std", {"window": 2_500}), ("adaptive", None), ("har_rv", FORTY_DAYS),
])
def test_the_needed_bars_are_those_that_a_forecast_loads(method, params):
    history = PriceHistory(130)
    assert history.forecast("H1", 3, method, params=params, as_of=AS_OF)["success"] is True
    assert _needs(method=method, params=params) == {call["timeframe"]: call["need"] for call in history.calls}


def test_an_ensemble_needs_the_bars_of_all_its_parts():
    quarter_hours = {"rv_timeframe": "M15"}
    needed = _needs(method="ensemble", params={
        "methods": ["ewma", "har_rv"], "method_params": {"ewma": {"lookback": 3_000}, "har_rv": quarter_hours},
    })
    assert needed == {"H1": 3_000, "M15": _needs(method="har_rv", params=quarter_hours)["M15"]}


@pytest.mark.parametrize("method, params", [
    ("nonsense", None), ("ewma", {"lookback": -5}), ("ensemble", {"methods": ["x"]}),
])
def test_a_forecast_that_would_be_refused_needs_nothing(method, params):
    assert _needs(method=method, params=params) == {}
