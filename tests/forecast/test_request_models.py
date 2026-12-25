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


@pytest.mark.parametrize("name, value", [
    ("target_spec", {"base": "tick_volume"}), ("features", {"indicators": "rsi(14)"}), ("async_mode", True),
    ("model_id", "theta/a/b"), ("model_cache", "reuse"),
])
def test_a_volatility_forecast_refuses_what_it_would_not_use(name, value):
    """It once answered as if they had not been given."""
    with pytest.raises(ValidationError, match=f"leave out {name}"):
        ForecastGenerateRequest(symbol="EURUSD", quantity="volatility", **{name: value})


def test_a_volatility_forecast_accepts_the_defaults_of_all_settings():
    """Some clients send them with every call."""
    defaults = {name: field.get_default() for name, field in ForecastGenerateRequest.model_fields.items()}
    defaults.update(symbol="EURUSD", quantity="volatility", features={}, target_spec={}, model_id="")
    assert ForecastGenerateRequest(**defaults).quantity == "volatility"


@pytest.mark.parametrize("quantity", ["price", "return"])
def test_a_measure_of_volatility_is_refused_for_other_quantities(quantity):
    with pytest.raises(ValidationError, match="proxy .* needs quantity=volatility"):
        ForecastGenerateRequest(symbol="EURUSD", quantity=quantity, proxy="log_r2")


@pytest.mark.parametrize("settings, alpha", [
    ({}, 0.1), ({"ci_alpha": None}, 0.1), ({"quantity": "return"}, 0.1), ({"ci_alpha": 0}, None), ({"ci_alpha": 0.05}, 0.05),
    # Not every method can give a range for these, so there is none without a request.
    ({"quantity": "volatility"}, None), ({"target_spec": {"base": "tick_volume"}}, None),
    ({"target_spec": {"base": "tick_volume"}, "ci_alpha": 0.2}, 0.2),
])
def test_prices_and_returns_get_a_90_percent_range_by_default(settings, alpha):
    assert ForecastGenerateRequest(symbol="EURUSD", **settings).effective_ci_alpha == alpha
