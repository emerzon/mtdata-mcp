"""What a validation request accepts, fills in and refuses."""

import pytest
from pydantic import ValidationError

from mtdata.analytics.requests import StrategyCandidate, StrategyValidateRequest


def _candidate(name, strategy="sma_cross", **fields):
    return {"id": name, "type": "builtin_strategy", "strategy": strategy, **fields}


def _forecast(name, **fields):
    return {"id": name, "type": "forecast_threshold", "method": "drift", **fields}


def test_defaults_suit_a_first_run():
    request = StrategyValidateRequest(symbol="TEST", strategy="ema_cross")
    assert (request.lookback, request.n_splits, request.slippage_bps) == (3_000, 5, 0.2)
    assert request.spread_bps is None
    assert request.commission_bps_per_side is None
    assert request.include_financing is True
    assert (request.barrier.horizon, request.barrier.tp_pct, request.barrier.sl_pct) == (12, None, None)
    assert request.significance_alpha == 0.025


def test_the_single_strategy_shortcut_builds_a_candidate():
    request = StrategyValidateRequest(symbol="TEST", strategy="ema_cross")
    assert request.candidates == [StrategyCandidate(id="ema_cross", type="builtin_strategy", strategy="ema_cross")]


def test_exactly_one_way_to_name_candidates():
    with pytest.raises(ValidationError, match="Example: --strategy ema_cross"):
        StrategyValidateRequest(symbol="TEST")
    with pytest.raises(ValidationError, match="strategy and candidates cannot be combined"):
        StrategyValidateRequest(symbol="TEST", strategy="ema_cross", candidates=[_candidate("cross")])


def test_candidate_ids_are_trimmed_and_unique():
    request = StrategyValidateRequest(symbol="TEST", candidates=[_candidate(" first "), _candidate("SECOND", "ema_cross")])
    assert [candidate.id for candidate in request.candidates] == ["first", "SECOND"]
    with pytest.raises(ValidationError, match="candidate id must not be blank"):
        StrategyCandidate(**_candidate("   "))
    with pytest.raises(ValidationError, match=r"'Alpha' at positions \[0, 1\]"):
        StrategyValidateRequest(symbol="TEST", candidates=[_candidate("Alpha"), _candidate(" alpha ", "ema_cross")])


def test_forecasts_look_as_far_ahead_as_the_barrier_unless_told_otherwise():
    request = StrategyValidateRequest(
        symbol="TEST", barrier={"horizon": 24}, candidates=[_forecast("auto"), _forecast("own", horizon=6), _candidate("cross")]
    )
    assert [candidate.horizon for candidate in request.candidates] == [24, 6, None]


@pytest.mark.parametrize("fields, match", [
    ({"cost_model": "fixed"}, "cost_model was removed.*spread_bps"),
    ({"commission_bps": 0.25}, "commission_bps_per_side"),
    ({"purge_bars": 5}, "purge_bars was removed: .*nothing is trained"),
    ({"embargo_bars": 5}, "embargo_bars was removed"),
    ({"bootstrap_samples": 500}, "bootstrap_samples was removed: .*instead of drawn at random"),
    ({"seed": 7}, "seed was removed"),
    ({"barrier": {"horizn": 48}}, "horizn"),
    ({"barrier": {"take_profit": 0.5, "stop_loss": 0.3}}, "take_profit as tp_pct and stop_loss as sl_pct"),
])
def test_removed_settings_explain_themselves(fields, match):
    with pytest.raises(ValidationError, match=match):
        StrategyValidateRequest(symbol="TEST", strategy="sma_cross", **fields)


@pytest.mark.parametrize("name", ["spread_bps", "slippage_bps", "commission_bps_per_side"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True])
def test_costs_must_be_real_amounts(name, value):
    with pytest.raises(ValidationError, match=name):
        StrategyValidateRequest(symbol="TEST", strategy="sma_cross", **{name: value})


def test_a_range_may_be_open_but_not_reversed():
    assert StrategyValidateRequest(symbol="TEST", strategy="sma_cross", start="2026-01-01").end is None
    assert StrategyValidateRequest(symbol="TEST", strategy="sma_cross", end="2026-01-01").start is None
    with pytest.raises(ValidationError, match="start must be before or equal to end"):
        StrategyValidateRequest(symbol="TEST", strategy="sma_cross", start="2026-02-01", end="2026-01-01")


@pytest.mark.parametrize("period, match", [
    ({"start": "soon"}, "Could not parse historical datetime bound.*start='soon'"),
    ({"end": "soon"}, "Could not parse historical datetime bound.*end='soon'"),
    ({"start": "2099-01-01"}, "in the future"),
])
def test_one_wrong_bound_is_refused_before_prices_are_loaded(period, match):
    """Without the other one, these requests ended as an internal error."""
    with pytest.raises(ValidationError, match=match):
        StrategyValidateRequest(symbol="TEST", strategy="sma_cross", **period)
