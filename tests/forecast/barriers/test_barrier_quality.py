from mtdata.forecast.barrier_quality import with_quality
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import forecast_barrier_hit_probabilities
from mtdata.forecast.requests import ForecastBarrierProbRequest
from mtdata.forecast.use_cases.compact import _apply_barrier_prob_detail
from mtdata.utils.minimal_output import _normalize_barrier_prob_payload

from ._helpers import _BarrierTestBase


def test_window_risk_distinct_from_sampling_precision_and_execution():
    result = with_quality({
        "prob_tp_first_ci95": {"low": 0.49, "high": 0.51},
        "stability": {"classification": "unstable", "direction_consistent": False},
        "execution_blockers": ["live_reference_quote_not_used"],
    })
    assert result["assessment"]["flags"] == ["direction_reversal", "window_sensitive"]
    assert result["assessment"]["execution_blockers"] == ["live_reference_quote_not_used"]
    assert result["quality"]["direction_consistent"] is False


class TestCompactEvidence(_BarrierTestBase):
    def test_no_fill_survives_minimal_output(self):
        self._set_flat_history()
        request = ForecastBarrierProbRequest(
            symbol="BTCUSD", barrier={"unit": "pct", "take_profit": 1, "stop_loss": 1},
            entry={"type": "buy_stop", "price": 2, "expiry_bars": 5},
        )
        result = forecast_barrier_hit_probabilities(
            request.symbol, entry=request.entry.model_dump(), **request.barrier_kwargs(),
        )
        compact = _apply_barrier_prob_detail(result, request)
        minimal = _normalize_barrier_prob_payload(compact, tool_name="forecast_barrier_prob", verbose=False)
        assert minimal["assessment"]["status"] == "unavailable"
        assert minimal["quality"]["paths_scored"] == 0
        assert minimal["prob_expired"] == 1

    def test_concise_grid_explains_missing_costs_and_interval(self):
        out = forecast_barrier_optimize(
            "BTCUSD", viable_only=False, concise=True, search_profile="fast", as_of="2025-01-01",
        )
        assert out["quality"]["paths_scored"] == 1200
        assert "max_probability_ci95_width" in out["quality"]
        assert "costs_incomplete" in out["assessment"]["flags"]
