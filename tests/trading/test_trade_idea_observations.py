import pytest
from pydantic import ValidationError

from mtdata.core.trading.ideas_requests import TradeIdeaComposeRequest


@pytest.mark.parametrize("params", [
    {"risk_pct": True}, {"horizon": True}, {"horizon": "2.0000000000000001"},
    {"commission_bps_per_side": False}, {"slippage_bps": True},
    {"commission_bps_per_side": float("inf")}, {"slippage_bps": 1e308},
])
def test_trade_idea_rejects_ambiguous_or_unrepresentable_controls(params):
    with pytest.raises(ValidationError):
        TradeIdeaComposeRequest(symbol="EURUSD", **params)
