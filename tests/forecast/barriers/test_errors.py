"""Failures of a model are explained, mistakes in the code are not hidden."""

from unittest.mock import patch

import numpy as np
import pytest

from mtdata.forecast.barriers_optimization import forecast_barrier_optimize
from mtdata.forecast.barriers_probabilities import (
    forecast_barrier_closed_form,
    forecast_barrier_hit_probabilities,
)

from ._helpers import SIMULATORS, walk


def _pair(**request):
    return forecast_barrier_hit_probabilities("EURUSD", method="mc_gbm", tp_pct=0.5, sl_pct=0.5, **request)


def _search(**request):
    return forecast_barrier_optimize("EURUSD", method="mc_gbm", **request)


@pytest.fixture(params=[_pair, _search])
def tool(request, market):
    market(walk())
    return request.param


@pytest.mark.parametrize("error", [ValueError("negative drift"), RuntimeError("singular matrix"), np.linalg.LinAlgError("SVD")])
def test_a_model_that_cannot_be_fitted_says_so(tool, error):
    with patch(f"{SIMULATORS}.simulate_gbm_mc", side_effect=error):
        result = tool()
    assert result["error"] == f"mc_gbm failed: {error}"
    assert result["error_type"] == "simulation_failure"


def test_a_programming_error_is_not_hidden(tool):
    with patch(f"{SIMULATORS}.simulate_gbm_mc", side_effect=KeyError("missing_key")), pytest.raises(KeyError):
        tool()


def test_other_failures_are_reported_without_a_trace(tool):
    with patch(f"{SIMULATORS}.simulate_gbm_mc", side_effect=OSError("disk full")):
        result = tool()
    assert "disk full" in result["error"] and not {"error_type", "traceback_summary"} & result.keys()


def test_a_seed_that_is_no_number_is_refused(tool):
    assert "error" in tool(params={"seed": [1]})


def test_a_trend_that_is_no_number_is_refused(market):
    market(walk())
    result = forecast_barrier_closed_form("EURUSD", barrier=101, params={"mu": []})
    assert "error" in result and "traceback_summary" not in result
