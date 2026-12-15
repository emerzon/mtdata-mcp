from types import SimpleNamespace

import pytest

from mtdata.analytics.execution_quality import analyze_execution_quality
from mtdata.analytics.requests import TradeExecutionQualityRequest

START = 1704110400


def _fill(ticket, **changes):
    return {
        "ticket": ticket, "order": 10, "type": 0, "symbol": "EURUSD",
        "price": 101, "volume": 0.25, "time": START + 3, **changes,
    }


def _analyze(deals, *, order=None, ticks=(), profit=1.0, **request):
    gateway = SimpleNamespace(
        history_deals_get=lambda *args: deals,
        history_orders_get=lambda *args: [{
            "ticket": 10, "type": 0, "price_open": 100, "volume_initial": 1, **(order or {}),
        }],
        symbol_info=lambda _: SimpleNamespace(point=0.01, digits=2),
        copy_ticks_range=lambda *args: ticks,
        order_calc_profit=lambda *args: profit,
        COPY_TICKS_ALL=0,
    )
    return analyze_execution_quality(TradeExecutionQualityRequest(**{
        "start": "2024-01-01T12:00:00Z", "end": "2024-01-01T12:00:10Z",
        "detail": "full", "benchmark": "order_price", "markout_seconds": [1], **request,
    }), gateway)


@pytest.mark.parametrize("millis", [None, 0, float("nan")])
def test_latest_fill_uses_seconds_when_milliseconds_are_unavailable(millis):
    result = _analyze([
        _fill(1, time_msc=millis),
        _fill(2, time_msc=START * 1000 + 2999),
    ], limit=1)
    assert [item["deal_ticket"] for item in result["items"]] == [1]
    assert result["sample"]["total_eligible"] == 2


def test_deal_window_applies_before_selection_and_order_completion():
    result = _analyze([
        _fill(1, time=START - 1), _fill(2, time=None),
        _fill(3, time_msc=START * 1000 + 9999), _fill(4, time_msc=START * 1000 + 10001),
    ], limit=1)
    assert result["items"][0]["deal_ticket"] == 3
    assert result["sample"]["sample_end"] == "2024-01-01T12:00:09.999000Z"
    assert not result["sample"]["truncated"]
    assert result["summary"]["partial_orders"] == 1
    assert result["summary"]["partial_fill_deals_evaluated"] == 1
    assert result["data_quality"]["skipped"]["invalid_timestamp"] == 1
    assert result["data_quality"]["skipped"]["outside_window"] == 2
