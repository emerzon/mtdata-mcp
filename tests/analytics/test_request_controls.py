import pytest
from pydantic import ValidationError

from mtdata.analytics.requests import (
    MarketMicrostructureRequest,
    MarketRelativeStrengthRequest,
    PortfolioRiskDecomposeRequest,
    StrategyValidateRequest,
    TradeExecutionQualityRequest,
)


@pytest.mark.parametrize("model, fields", [
    (MarketMicrostructureRequest, {"symbol": "TEST", "bucket_seconds": True}),
    (MarketMicrostructureRequest, {"symbol": "TEST", "max_ticks": "20.00000000000000001"}),
    (TradeExecutionQualityRequest, {"minutes_back": True}),
    (TradeExecutionQualityRequest, {"markout_seconds": [True, 5]}),
    (TradeExecutionQualityRequest, {"limit": True}),
    (TradeExecutionQualityRequest, {"quote_window_seconds": True}),
    (TradeExecutionQualityRequest, {"min_sample": True}),
    (MarketRelativeStrengthRequest, {"horizons": [True, 5, 20]}),
    (MarketRelativeStrengthRequest, {"weights": [True, 1, 1]}),
    (MarketRelativeStrengthRequest, {"max_spread_pct": float("inf")}),
    (PortfolioRiskDecomposeRequest, {"horizon_bars": [True]}),
    (PortfolioRiskDecomposeRequest, {"ewma_half_life": float("inf")}),
    (PortfolioRiskDecomposeRequest, {"seed": False}),
    (PortfolioRiskDecomposeRequest, {"proposed_trade": {"symbol": "TEST", "side": "buy", "volume": True}}),
    (PortfolioRiskDecomposeRequest, {"proposed_trade": {"symbol": "TEST", "side": "buy", "volume": 1, "stop_loss": 1}}),
])
def test_numeric_controls_reject_flags_nonfinite_values_and_inexact_counts(model, fields):
    with pytest.raises(ValidationError):
        model(**fields)


@pytest.mark.parametrize("fields", [
    {"slippage_bps": True},
    {"spread_bps": float("inf")},
    {"barrier": {"tp_pct": float("inf")}},
    {"barrier": {"horizon": True}},
    {"n_splits": True},
    {"min_positive_fold_share": True},
])
def test_strategy_controls_require_observed_numbers(fields):
    with pytest.raises(ValidationError):
        StrategyValidateRequest(symbol="TEST", strategy="rsi_reversion", **fields)


@pytest.mark.parametrize("magic", [True, "", "1.0", 1.0, float(2**63)])
def test_a_magic_number_must_be_exact(magic):
    with pytest.raises(ValidationError):
        TradeExecutionQualityRequest(magic=magic)


def test_exact_cli_counts_and_numeric_strings_remain_supported():
    assert TradeExecutionQualityRequest(markout_seconds=["5.0", "1", "5"]).markout_seconds == [1, 5]
    assert MarketRelativeStrengthRequest(max_spread_pct="0.02").max_spread_pct == 0.02


def test_invalid_real_control_reports_the_supplied_value_instead_of_null():
    with pytest.raises(ValidationError, match="finite real number") as error:
        MarketRelativeStrengthRequest(max_spread_pct="inf")
    assert error.value.errors()[0]["input"] == "inf"


@pytest.mark.parametrize("unit", [1.6e308, 1e-310])
def test_relative_strength_weights_preserve_horizon_proportions_at_extreme_scales(unit):
    request = MarketRelativeStrengthRequest(horizons=[20, 5, 10], weights=[unit, 0, unit / 2])
    assert request.horizons == [5, 10, 20]
    assert request.weights == pytest.approx([0, 1 / 3, 2 / 3])
