import pytest
from pydantic import ValidationError

from mtdata.core.trading.requests import (
    TradeCloseRequest,
    TradeModifyRequest,
    TradePlaceRequest,
    TradeRiskAnalyzeRequest,
)
from mtdata.shared.validators import validation_problems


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


@pytest.mark.parametrize("value", ["1%", "0,0533", "50 pips", "market", "", True, [1.1]])
@pytest.mark.parametrize("model, fields, name", [
    (TradePlaceRequest, {"symbol": "EURUSD", "order_type": "BUY", "volume": 0.1}, "stop_loss"),
    (TradeModifyRequest, {"ticket": 42}, "price"),
])
def test_what_is_no_price_is_answered_with_one_sentence_that_shows_one(model, fields, name, value):
    """'Input should be a valid integer. Input should be a valid number', and nothing about the comma."""
    with pytest.raises(ValidationError) as refused:
        model(**fields, **{name: value})
    assert validation_problems(refused.value) == f"{name}: must be a price such as 1.085, with a point, not {value!r}."
    assert getattr(model(**fields, **{name: " 1.0850 "}), name) == 1.085


@pytest.mark.parametrize("model, fields", [
    (TradePlaceRequest, {"symbol": "EURUSD", "order_type": "BUY", "volume": 0.1}), (TradeCloseRequest, {"ticket": 42}),
])
def test_an_allowed_slippage_that_metatrader_cannot_take_is_refused(model, fields):
    """With 2**64, the package failed during the send, and the answer was that nobody knows the outcome."""
    assert model(**fields, deviation=2**31 - 1).deviation == 2**31 - 1
    with pytest.raises(ValidationError, match="less than or equal to 2147483647"):
        model(**fields, deviation=2**31)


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
