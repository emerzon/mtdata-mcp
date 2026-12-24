import pytest
from pydantic import ValidationError

from mtdata.core.forecast_tasks import ForecastTrainRequest
from mtdata.forecast.requests import (
    ForecastBacktestRequest,
    ForecastBarrierOptimizeRequest,
    ForecastBarrierProbRequest,
    ForecastConformalIntervalsRequest,
    ForecastGenerateRequest,
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
    ForecastTuneOptunaRequest,
    ForecastVolatilityEstimateRequest,
    StrategyBacktestRequest,
)


@pytest.mark.parametrize(
    "model",
    [
        ForecastGenerateRequest,
        ForecastBacktestRequest,
        ForecastConformalIntervalsRequest,
        ForecastTuneGeneticRequest,
        ForecastTuneOptunaRequest,
        ForecastBarrierProbRequest,
        ForecastOptimizeHintsRequest,
        ForecastBarrierOptimizeRequest,
        ForecastVolatilityEstimateRequest,
    ],
)
def test_forecast_requests_reject_extreme_horizons(model) -> None:
    with pytest.raises(ValidationError):
        model(symbol="EURUSD", horizon=501)


@pytest.mark.parametrize("model", [ForecastGenerateRequest, ForecastTrainRequest])
def test_history_that_would_block_the_shared_terminal_is_refused(model) -> None:
    assert model(symbol="EURUSD", method="mlf_rf", lookback=100_000).lookback == 100_000
    with pytest.raises(ValidationError, match="less than or equal to 100000"):
        model(symbol="EURUSD", method="mlf_rf", lookback=100_001)


@pytest.mark.parametrize(
    "model",
    [
        ForecastBacktestRequest,
        ForecastConformalIntervalsRequest,
        ForecastTuneGeneticRequest,
        ForecastTuneOptunaRequest,
        ForecastOptimizeHintsRequest,
    ],
)
def test_forecast_requests_reject_extreme_backtest_windows(model) -> None:
    with pytest.raises(ValidationError):
        model(symbol="EURUSD", steps=201)
    with pytest.raises(ValidationError):
        model(symbol="EURUSD", spacing=10_001)


@pytest.mark.parametrize(
    "model",
    [
        ForecastBacktestRequest,
        ForecastConformalIntervalsRequest,
        ForecastTuneGeneticRequest,
        ForecastTuneOptunaRequest,
        ForecastOptimizeHintsRequest,
    ],
)
def test_forecast_requests_reject_overlapping_rolling_windows(model) -> None:
    with pytest.raises(
        ValidationError,
        match=r"got spacing=1, horizon=3.*spacing=3 or steps=1",
    ):
        model(symbol="EURUSD", horizon=3, steps=2, spacing=1)
    assert model(symbol="EURUSD", horizon=3, steps=2, spacing=3).spacing == 3


@pytest.mark.parametrize("model", [ForecastBacktestRequest, ForecastConformalIntervalsRequest])
def test_a_single_test_point_needs_no_spacing(model) -> None:
    assert model(symbol="EURUSD", horizon=3, steps=1, spacing=1).spacing == 1


@pytest.mark.parametrize("model", [ForecastTuneGeneticRequest, ForecastTuneOptunaRequest, ForecastOptimizeHintsRequest])
def test_tuning_needs_a_second_test_point_to_check_the_settings(model) -> None:
    with pytest.raises(ValidationError, match="steps"):
        model(symbol="EURUSD", steps=1)


@pytest.mark.parametrize("grid_style", ["auto", "fixed", "volatility", "ratio"])
def test_barrier_optimize_request_rejects_preset_with_other_grid_styles(
    grid_style,
) -> None:
    with pytest.raises(ValidationError, match="preset is only valid"):
        ForecastBarrierOptimizeRequest(
            symbol="EURUSD",
            grid_style=grid_style,
            preset="scalp",
        )


def test_barrier_optimize_request_requires_named_preset() -> None:
    with pytest.raises(ValidationError, match="preset is required"):
        ForecastBarrierOptimizeRequest(symbol="EURUSD", grid_style="preset")

    request = ForecastBarrierOptimizeRequest(
        symbol="EURUSD",
        grid_style="preset",
        preset="intraday",
    )
    assert request.preset == "intraday"


def test_barrier_optimize_request_promotes_omitted_grid_style_when_preset_set() -> None:
    request = ForecastBarrierOptimizeRequest(symbol="EURUSD", preset="intraday")
    assert request.grid_style == "preset"
    assert request.preset == "intraday"


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_backtest_requests_reject_invalid_slippage(value) -> None:
    with pytest.raises(ValidationError, match="slippage_bps"):
        ForecastBacktestRequest(symbol="EURUSD", slippage_bps=value)
    with pytest.raises(ValidationError, match="slippage_bps"):
        StrategyBacktestRequest(symbol="EURUSD", slippage_bps=value)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_strategy_backtest_rejects_invalid_commission(value) -> None:
    with pytest.raises(ValidationError, match="commission_bps_per_side"):
        StrategyBacktestRequest(symbol="EURUSD", commission_bps_per_side=value)


def test_forecast_backtest_accepts_explicit_spread_and_commission() -> None:
    backtest = ForecastBacktestRequest(
        symbol="EURUSD",
        spread_bps=1.0,
        commission_bps_per_side=0.0,
    )
    assert backtest.spread_bps == 1.0
    assert backtest.commission_bps_per_side == 0.0


def test_tune_requests_accept_positive_lookback() -> None:
    for factory in (
        ForecastTuneGeneticRequest,
        ForecastTuneOptunaRequest,
        ForecastOptimizeHintsRequest,
    ):
        req = factory(symbol="EURUSD", lookback=50)
        assert req.lookback == 50


@pytest.mark.parametrize(
    "model",
    [
        ForecastGenerateRequest, ForecastBacktestRequest, ForecastVolatilityEstimateRequest,
        ForecastTuneGeneticRequest, ForecastTuneOptunaRequest, ForecastOptimizeHintsRequest,
    ],
)
def test_forecast_requests_reject_future_end(model) -> None:
    with pytest.raises(ValidationError, match="end datetime.*is in the future"):
        model(symbol="EURUSD", end="2030-01-01")


@pytest.mark.parametrize(
    "factory",
    [
        lambda **kwargs: ForecastConformalIntervalsRequest(symbol="EURUSD", **kwargs),
        lambda **kwargs: ForecastBarrierProbRequest(
            symbol="EURUSD",
            barrier={
                "kind": "tp_sl",
                "unit": "pct",
                "take_profit": 0.5,
                "stop_loss": 0.5,
            },
            **kwargs,
        ),
        lambda **kwargs: ForecastBarrierOptimizeRequest(symbol="EURUSD", **kwargs),
    ],
)
def test_replayable_analytics_reject_mixed_point_and_range_windows(factory) -> None:
    with pytest.raises(ValidationError, match="as_of cannot be combined"):
        factory(as_of="2026-01-01", start="2025-01-01")
