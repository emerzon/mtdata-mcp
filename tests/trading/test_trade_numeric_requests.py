import pytest
from pydantic import ValidationError

from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradeModifyRequest,
    TradePlaceRequest,
    TradeRiskAnalyzeRequest,
)


@pytest.mark.parametrize("model, fields, numeric_fields", [
    (TradePlaceRequest, {"symbol": "EURUSD", "order_type": "BUY_LIMIT", "volume": 0.1},
     ["volume", "price", "stop_limit_price", "stop_loss", "take_profit", "deviation"]),
    (TradeModifyRequest, {"ticket": 42}, ["price", "stop_limit_price", "stop_loss", "take_profit"]),
    (TradeCloseRequest, {"ticket": 42}, ["volume", "deviation"]),
    (TradeRiskAnalyzeRequest, {"symbol": "EURUSD"}, ["entry", "stop_loss", "take_profit"]),
])
def test_boolean_cannot_specify_trade_numbers(model, fields, numeric_fields):
    for field in numeric_fields:
        with pytest.raises(ValidationError, match=field):
            model(**{**fields, field: True})


@pytest.mark.parametrize("sizing", [
    {"risk_pct": True},
    {"method": "kelly", "win_rate": True, "avg_win": 1.2, "avg_loss": 1.0},
])
def test_sizing_rejects_boolean_risk_or_odds(sizing):
    with pytest.raises(ValidationError, match="boolean"):
        TradeRiskAnalyzeRequest(sizing=sizing)


def test_partial_close_rejects_unbounded_volume():
    with pytest.raises(ValidationError, match="volume"):
        TradeCloseRequest(ticket=42, volume=float("inf"))


@pytest.mark.parametrize("model", [TradeCloseRequest, TradeModifyRequest])
def test_a_fractional_ticket_never_selects_an_existing_trade(model):
    with pytest.raises(ValidationError, match="ticket"):
        model(ticket=7.1)
