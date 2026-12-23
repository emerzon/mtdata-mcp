"""What the forecast requests accept."""

import pytest
from pydantic import ValidationError

from mtdata.forecast.requests import (
    ForecastBacktestRequest,
    ForecastConformalIntervalsRequest,
    ForecastGenerateRequest,
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
    ForecastTuneOptunaRequest,
    StrategyBacktestRequest,
)


@pytest.mark.parametrize("model", [
    ForecastBacktestRequest, ForecastConformalIntervalsRequest, ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest, ForecastTuneOptunaRequest,
])
def test_rolling_windows_require_exact_counts_before_coercion(model):
    args = dict(symbol="EURUSD", horizon=1, steps="3.0", spacing="2.0")
    parsed = model(**args)
    assert (parsed.steps, parsed.spacing) == (3, 2)
    for field in ("steps", "spacing"):
        for value in (True, "2.0000000000000001"):
            with pytest.raises(ValidationError, match=field):
                model(**{**args, field: value})


@pytest.mark.parametrize("model, field", [
    (StrategyBacktestRequest, "fast_period"), (StrategyBacktestRequest, "max_hold_bars"),
    (ForecastTuneGeneticRequest, "generations"), (ForecastTuneGeneticRequest, "seed"),
    (ForecastTuneOptunaRequest, "n_trials"), (ForecastOptimizeHintsRequest, "n_trials"),
    (ForecastOptimizeHintsRequest, "top_n"),
])
def test_strategy_and_search_counts_do_not_accept_flags(model, field):
    with pytest.raises(ValidationError, match=field):
        model(symbol="EURUSD", **{field: True})


@pytest.mark.parametrize("model, field", [
    (StrategyBacktestRequest, "commission_bps_per_side"), (StrategyBacktestRequest, "oversold"),
    (ForecastTuneGeneticRequest, "mutation_rate"), (ForecastTuneGeneticRequest, "max_search_time_seconds"),
    (ForecastTuneOptunaRequest, "max_search_time_seconds"), (ForecastTuneGeneticRequest, "crossover_rate"),
    (ForecastBacktestRequest, "spread_bps"), (ForecastBacktestRequest, "trade_threshold"),
])
def test_backtest_costs_and_search_parameters_require_finite_numbers(model, field):
    for value in (True, float("inf"), "nan"):
        with pytest.raises(ValidationError, match=field):
            model(symbol="EURUSD", **{field: value})


def test_live_forecasts_and_backtests_share_their_defaults():
    live, past = ForecastGenerateRequest(symbol=" eurusd "), ForecastBacktestRequest(symbol=" eurusd ")
    assert live.symbol == past.symbol == "EURUSD"
    assert live.horizon == past.horizon == 12
    assert live.quantity == past.quantity == "price"
    assert ForecastGenerateRequest(symbol="EURUSD", detail="standard").detail == "standard"
    assert ForecastBacktestRequest(symbol="EURUSD", detail="standard").detail == "standard"


def test_an_interval_is_switched_off_with_zero():
    assert ForecastGenerateRequest(symbol="EURUSD").ci_alpha == 0.0
    assert ForecastGenerateRequest(symbol="EURUSD", ci_alpha=0.0).effective_ci_alpha is None
    with pytest.raises(ValidationError):
        ForecastGenerateRequest(symbol="EURUSD", ci_alpha=None)
