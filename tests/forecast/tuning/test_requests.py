"""What the tuning tools accept, and how they explain parameters that are gone."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mtdata.forecast.requests import (
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
    ForecastTuneOptunaRequest,
)

ALL = pytest.mark.parametrize("request_type", [ForecastTuneOptunaRequest, ForecastTuneGeneticRequest, ForecastOptimizeHintsRequest])


@ALL
def test_only_the_symbol_is_required(request_type):
    request = request_type(symbol=" eurusd ")
    assert (request.symbol, request.horizon, request.quantity) == ("EURUSD", 12, "price")
    # The answer names what was chosen for these.
    assert request.methods is request.steps is request.spacing is request.lookback is request.metric is request.search_space is None


@ALL
@pytest.mark.parametrize(("old", "value", "new"), [
    ("method", "theta", "methods"),
    ("as_of", "2026-01-01", "end"),
    ("timeout", 30, "max_search_time_seconds"),
    ("fitness_metric", "avg_rmse", "metric"),
])
def test_renamed_parameters_name_their_replacement(request_type, old, value, new):
    with pytest.raises(ValidationError, match=f"{old} was removed.*{new}"):
        request_type(symbol="EURUSD", **{old: value})


@ALL
@pytest.mark.parametrize("settings", [
    {"metric": "sharpe_ratio"}, {"metric": "avg_directional_accuracy"}, {"spread_bps": 1.0}, {"trade_threshold": 0.0},
    {"mode": "max"}, {"fitness_weights": {"avg_rmse": 1}}, {"storage": "sqlite:///x.db"}, {"n_jobs": 2},
])
def test_trading_results_cannot_be_tuned(request_type, settings):
    # The best result of a search over past trades is luck: it did not last in tests.
    with pytest.raises(ValidationError, match=next(iter(settings))):
        request_type(symbol="EURUSD", **settings)


@ALL
@pytest.mark.parametrize("methods", ["ses, holt", "ses holt", "ses\nholt", ["ses", " holt "]])
def test_methods_can_be_written_as_text(request_type, methods):
    assert request_type(symbol="EURUSD", methods=methods).methods == ["ses", "holt"]


@pytest.mark.parametrize("settings", [{"population": 1}, {"generations": 0}, {"crossover_rate": 1.1}, {"mutation_rate": -0.1}])
def test_the_genetic_search_has_limits(settings):
    with pytest.raises(ValidationError, match=next(iter(settings))):
        ForecastTuneGeneticRequest(symbol="EURUSD", **settings)


def test_the_guided_search_has_no_genetic_settings():
    with pytest.raises(ValidationError, match="population"):
        ForecastTuneOptunaRequest(symbol="EURUSD", population=10)
    with pytest.raises(ValidationError, match="sampler"):
        ForecastTuneOptunaRequest(symbol="EURUSD", sampler="cmaes")
