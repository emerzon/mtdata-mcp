import inspect
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.core.regime import api, detect
from mtdata.core.regime.ensemble import (
    _aggregate_precomputed_ensemble,
    _align_states_to_return_centroids,
)
from mtdata.core.regime.payload import _consolidate_payload
from mtdata.core.regime.smoothing import _confirm_state_changes_causally


def _aggregate(*series, voting="soft", minimum=1, values=(-1., -1., 1., 1.)):
    methods = ["hmm", "gmm", "clustering"][:len(series)]
    return _aggregate_precomputed_ensemble(
        symbol="S", timeframe="H1", target="return", x=np.array(values),
        t_fmt=["a", "b", "c", "d"],
        sub_results=[
            {"method": method, "result": {"success": True, "series": data}}
            for method, data in zip(methods, series, strict=True)
        ],
        sub_errors=[], requested_methods=methods, voting=voting, n_states_ens=2,
        n_states_source="n_states", ens_auto_n_states=False, ens_auto_metrics={},
        state_count_warnings=[], min_regime_bars_val=minimum, output="full",
        lookback=4, include_series=True, max_regimes=10, aggregation_source="test",
    )


@pytest.mark.parametrize("bad", [
    [float("nan"), 0.9], [float("inf"), 1], [-0.2, 1.2], [0.1, 0.2], [0, 0],
])
def test_invalid_probabilities_neither_vote_nor_distort_state_mapping(bad):
    states, probs, valid, mapping = _align_states_to_return_centroids(
        np.array([0, 0, 1]), np.array([[1, 0], bad, [0, 0.9999999]]),
        np.array([-1., 100., 1.]), np.array([-1., 1.]),
    )
    assert mapping == {0: 0, 1: 1}
    assert states.tolist() == [0, -1, 1]
    assert valid.tolist() == [True, False, True]
    assert probs.tolist() == [[1, 0], [0, 0], [0, 1]]


@pytest.mark.parametrize("broken", [
    {"state": [1, 0, 0.5, 1]}, {"state": [1, 1, 0, 0], "state_probabilities": [[0, 1]]},
    {"state": [1, 1, 0, 0], "state_probabilities": [[0, 1], [0], [1], [0]]}, None,
])
def test_malformed_voter_is_excluded_without_losing_valid_peers(broken):
    result = _aggregate(broken, {"state": [0, 0, 1, 1]})
    assert result["ensemble_health"]["used_voters"] == ["gmm"]
    assert result["ensemble_health"]["excluded_voters"] == ["hmm"]
    assert result["series"]["state"] == [0, 0, 1, 1]


@pytest.mark.parametrize("clocks", [["a", "b", "c"], ["a", "c", "d"], ["a", "b", "d", "c"]])
def test_only_leading_warmup_can_be_padded_when_voters_supply_times(clocks):
    result = _aggregate(
        {"times": clocks, "state": [0, 0, 1, 1][-len(clocks):]},
        {"times": ["b", "c", "d"], "state": [0, 1, 1]},
    )
    assert result["ensemble_health"]["used_voters"] == ["gmm"]
    assert "timestamps" in result["ensemble_health"]["voter_errors"]["hmm"]
    assert result["series"]["state"] == [-1, 0, 1, 1]


def test_unobserved_bars_break_pending_confirmation_and_are_not_transitions():
    path, info = _confirm_state_changes_causally(np.array([-1, 0, 1, -1, 1, 1, -1]), 2)
    assert path.tolist() == [-1, 0, 0, -1, 0, 1, -1]
    assert info["transitions_after"] == 1
    assert info["pending_bars"] == 0


def test_ensemble_does_not_join_votes_across_an_unobserved_bar():
    result = _aggregate({"state": [0, 1, -1, 1]}, minimum=2, values=(-1, 1, -1, 1))
    assert result["series"]["state"] == [0, 0, -1, 0]


@pytest.mark.parametrize("latest", [0, 1, -1])
def test_missing_states_split_regimes_and_cannot_supply_a_current_label(latest):
    result = _consolidate_payload(
        {"times": ["a", "b", "c", "d"], "state": [0, 0, -1, latest]},
        "ensemble", "compact",
    )
    assert "last_transition" not in result
    if latest == -1:
        assert "current_regime" not in result
        assert result["regimes"][-1]["end"] == "b"
    else:
        assert result["current_regime"]["since"] == "d"
        assert [row["bars"] for row in result["regimes"]] == [2, 1]


@pytest.mark.parametrize("probability", [0.0, 1.01, -0.1, True, float("nan")])
def test_segment_confidence_preserves_observed_zero_and_omits_invalid_values(probability):
    result = _consolidate_payload({
        "times": ["a"], "state": [0], "state_probabilities": [[probability, 1.0]],
    }, "hmm", "full")
    expected = 0.0 if probability == 0 else None
    assert result["current_regime"].get("regime_confidence") == expected
    assert result["regimes"][0].get("regime_confidence") == expected


def _mixture(monkeypatch, probs, weights=(0.5, 0.5)):
    fit = (weights, [-1, 1], [0.1, 0.1], probs, None)
    monkeypatch.setattr(detect, "fit_gaussian_mixture_1d", lambda *a, **kw: fit, raising=False)
    return detect._detect_hmm_or_gmm(
        symbol="S", timeframe="H1", method="gmm", target="return", x=np.array([-1., 1.]),
        t_fmt=["a", "b"], p={}, lookback=2, output="full",
        include_series=True, max_regimes=10, min_regime_bars_val=1,
    )


@pytest.mark.parametrize("bad", [
    [1, 0], [[0, 1]], [[1, 0], [0, 0]], [[1, 0], [0.5, 0.6]],
    [[-0.1, 1.1], [1, 0]], [[float("nan"), 1], [0, 1]],
])
def test_invalid_mixture_posterior_cannot_produce_a_regime(monkeypatch, bad):
    assert _mixture(monkeypatch, bad)["error_code"] == "regime_invalid_fit"


def test_mixture_checks_weights_and_normalizes_small_drift(monkeypatch):
    probs = [[0.9, 0.09999999], [0, 1]]
    assert _mixture(monkeypatch, probs, (0.5, 0.4))["error_code"] == "regime_invalid_fit"
    result = _mixture(monkeypatch, probs)
    assert result["series"]["state"] == [0, 1]
    assert sum(result["series"]["state_probabilities"][0]) == pytest.approx(1.0, abs=1e-15)


def test_unselected_components_keep_their_probability_mass_after_relabeling(monkeypatch):
    result = _mixture(monkeypatch, [[0.4, 0.6], [0.3, 0.7]])
    assert result["regime_params"]["mu"] == [1.0, -1.0]
    assert result["series"]["state_probabilities"] == [[0.6, 0.4], [0.7, 0.3]]
    assert result["current_regime"]["regime_confidence"] == 0.65
    assert result["reliability"]["confidence"] < 0.1


def test_single_voter_does_not_imply_unanimous_agreement():
    result = _aggregate({"state": [0, 0, 1, 1]})
    assert result["ensemble_health"]["agreement_bars"] == 0
    assert result["ensemble_health"]["latest_voter_count"] == 1
    assert result["ensemble_info"]["mean_agreement"] is None
    assert result["reliability"]["confidence"] is None
    assert result["reliability"]["reliability_label"] == "unknown"


def test_mean_agreement_uses_only_overlapping_votes():
    result = _aggregate({"state": [0, 0, 1, 1]}, {"state": [-1, 0, 1, 0]})
    assert result["ensemble_health"]["agreement_bars"] == 3
    assert result["ensemble_info"]["mean_agreement"] == 0.8333


def test_ensemble_preserves_dissent_when_confirmation_eliminates_a_state():
    result = _aggregate(
        {"state": [1, 1, 0, 1], "state_probabilities": [[0.1, 0.9]] * 2 + [[0.8, 0.2], [0.1, 0.9]]},
        minimum=2, values=(1, 1, -1, 1),
    )
    assert result["series"]["state"] == [0, 0, 0, 0]
    assert result["ensemble_info"]["centroid_index_by_state"] == [1, 0]
    assert result["historical_labels_are_retrospective"] is True
    assert result["params_used"]["state_probability_alignment"] == "pre_confirmation_vote_shares"
    assert result["series"]["state_probabilities"][2] == [0.2, 0.8]
    assert result["current_regime"]["regime_confidence"] == 0.725


@pytest.mark.parametrize("voting", ["soft", "hard"])
def test_tied_vote_keeps_evidence_but_no_current_state_in_either_order(voting):
    first = {"state": [0, 0, 1, 1]}
    second = {"state": [0, 0, 1, 0]}
    for voters in ((first, second), (second, first)):
        result = _aggregate(*voters, voting=voting)
        assert result["series"]["state"] == [0, 0, 1, -1]
        assert result["series"]["state_probabilities"][-1] == [0.5, 0.5]
        assert result["ensemble_health"]["tied_bars"] == 1
        assert result["ensemble_health"]["latest_vote_tied"] is True
        assert "current_regime" not in result


def test_soft_ties_are_not_broken_by_the_order_of_posterior_columns():
    result = _aggregate({"state": [0, 0, 1, 1], "state_probabilities": [[0.5, 0.5]] * 4})
    assert result["series"]["state"] == [-1] * 4
    assert result["regimes"] == []
    assert result["ensemble_health"]["tied_bars"] == 4
    assert result["regime_params"]["volatility"] == []


def test_unoccupied_ensemble_bins_do_not_change_relative_volatility():
    result = _aggregate({"state": [0, 0, 0, 0]})
    assert result["regime_params"]["volatility"] == [1.0]
    assert list(result["regime_info"]) == [0]
    assert result["current_regime"]["label"].endswith("mod_vol")


def test_garch_missing_low_tier_preserves_high_tier_index():
    result = _consolidate_payload({
        "times": ["a", "b"], "state": [1, 1],
        "regime_params": {"mean_return": [None, 0.0], "volatility": [None, 0.01]},
    }, "garch", "full")
    assert list(result["regime_info"]) == [1]
    assert result["current_regime"]["label"] == "high_vol"


def _garch(monkeypatch, volatility, output="full", **params):
    fit = SimpleNamespace(conditional_volatility=volatility, aic=float("nan"), bic=0.0)
    model = SimpleNamespace(fit=lambda **kwargs: fit)
    monkeypatch.setitem(sys.modules, "arch", SimpleNamespace(arch_model=lambda *a, **kw: model))
    return detect._detect_garch(
        symbol="S", timeframe="H1", method="garch", target="return", x=np.linspace(-0.01, 0.01, 24),
        t_fmt=list(range(24)), p={"n_states": 2, **params}, lookback=4, output=output,
        include_series=True, max_regimes=10, min_regime_bars_val=2,
    )


def test_garch_only_reports_aligned_nonnegative_volatility(monkeypatch):
    assert "error" in _garch(monkeypatch, np.ones(23))
    volatility = [1.] * 20 + [2., -1., float("inf"), float("nan")]
    result = _garch(monkeypatch, volatility)
    json.dumps(result, allow_nan=False)
    assert "current_regime" not in result
    assert result["series"]["conditional_volatility"][-4:] == [0.02, None, None, None]
    assert result["series"]["state"][-3:] == [-1] * 3
    summary = _garch(monkeypatch, volatility, output="summary")["summary"]
    assert summary["avg_conditional_vol"] == 0.02
    assert summary["current_conditional_vol"] is None
    assert summary["last_state"] is None


@pytest.mark.parametrize("params", [
    {"vol_threshold": float("nan")}, {"vol_threshold": -1}, {"vol_threshold": True},
    {"n_states": 3, "vol_threshold": 0.01}, {"p_order": 0}, {"q_order": -1},
])
def test_garch_rejects_ignored_or_invalid_controls(monkeypatch, params):
    assert "error" in _garch(monkeypatch, [1.] * 24, **params)


def test_absolute_garch_threshold_selects_two_tiers_without_auto_detection(monkeypatch):
    result = _garch(monkeypatch, [1.] * 12 + [2.] * 12, n_states=None, vol_threshold=0.015)
    assert result["params_used"]["n_states_auto"] is False
    assert result["params_used"]["volatility_thresholds"] == [0.015]
    assert result["series"]["state"] == [0] * 13 + [1] * 11


@pytest.mark.parametrize("method, params", [
    ("hmm", {"n_states": 2.7}), ("garch", {"q_order": True}),
    ("rule_based", {"window_bars": 20.5}), ("ensemble", {"min_regime_bars": 1.5}),
    ("ms_ar", {"order": float("inf")}), ("bocpd", {"lookback": -1}),
])
def test_regime_does_not_truncate_numeric_controls(monkeypatch, method, params):
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: pytest.fail("unexpected connection"))
    result = inspect.unwrap(api.regime_detect)("S", method=method, params=params)
    assert result["error_code"] == "cli_invalid_arguments"
    assert next(iter(params)) in result["error"]


def test_nested_lookback_is_applied_to_explicit_ranges_before_validating_states(monkeypatch):
    frame = pd.DataFrame({"time": np.arange(30), "close": np.arange(30) + 1.})
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: None)
    monkeypatch.setattr(api, "resolve_public_symbol", lambda symbol, **kw: (symbol, None))
    monkeypatch.setattr(api, "_fetch_history", lambda *a, **kw: frame)
    result = inspect.unwrap(api.regime_detect)(
        "S", method="ensemble", end="2024-01-01", params={"lookback": "10", "n_states": 11},
    )
    assert result["details"] == {"n_states": 11, "observations": 10}


def _regime_history(monkeypatch, frame, **kwargs):
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: None)
    monkeypatch.setattr(api, "resolve_public_symbol", lambda symbol, **kw: (symbol, None))
    monkeypatch.setattr(api, "_fetch_history", lambda *a, **kw: frame)
    monkeypatch.setattr(api, "_format_time_minimal", lambda t: int(t))
    monkeypatch.setattr(api, "_run_regime_method", lambda **kw: {"success": True, "inputs": kw})
    return inspect.unwrap(api.regime_detect)("S", **kwargs)


def test_regime_history_orders_revisions_before_clipping_and_differencing(monkeypatch):
    times = pd.date_range("2024-01-01", periods=14, freq="h", tz="UTC")
    prices = np.arange(100., 114.)
    frame = pd.DataFrame({"time": times, "close": prices}).iloc[::-1]
    frame = pd.concat([frame, pd.DataFrame({"time": [times[-2]], "close": [150.]})])
    result = _regime_history(monkeypatch, frame, method="bocpd", fetch_limit=10, end="2024-02-01")
    assert result["analysis_window"]["range_bars_fetched"] == 14
    assert result["inputs"]["t_fmt"] == [int(t.timestamp()) for t in times[-9:]]
    prices[-2] = 150.
    np.testing.assert_allclose(result["inputs"]["x"], np.diff(np.log(prices[-10:])))


def test_invalid_regime_timestamp_cannot_become_a_state_observation(monkeypatch):
    frame = pd.DataFrame({"time": [*range(11), np.nan], "close": np.arange(100., 112.)})
    result = _regime_history(monkeypatch, frame, method="bocpd", fetch_limit=12)
    assert result["error_code"] == "regime_invalid_history"


def test_rejected_candle_breaks_returns_but_session_closure_does_not(monkeypatch):
    frame = pd.DataFrame({"time": [*range(10), *range(20, 32)], "close": np.arange(100., 122.)})
    frame.attrs["invalid_candle_epochs"] = (24.5,)
    result = _regime_history(monkeypatch, frame, method="bocpd", fetch_limit=22)
    inputs = result["inputs"]
    assert inputs["t_fmt"] == [*range(1, 10), *range(20, 25), *range(26, 32)]
    expected = np.delete(np.diff(np.log(frame["close"])), 14)
    np.testing.assert_allclose(inputs["x"], expected)
    np.testing.assert_allclose(inputs["calibration_returns"], expected)


@pytest.mark.parametrize("rejected", [False, True])
def test_price_path_restarts_after_invalid_candle(monkeypatch, rejected):
    frame = pd.DataFrame({"time": np.arange(35), "close": np.arange(100., 135.)})
    if rejected:
        frame = frame.drop(11)
        frame.attrs["invalid_candle_epochs"] = (11.,)
    else:
        frame.loc[11, "close"] = np.nan
    result = _regime_history(monkeypatch, frame, method="rule_based", fetch_limit=35)
    assert result["analysis_window"]["bars_analyzed"] == 23
    np.testing.assert_array_equal(result["inputs"]["price_times"], np.arange(12, 35))


@pytest.mark.parametrize("rejected", [False, True])
def test_missing_latest_observation_cannot_refresh_current_regime(monkeypatch, rejected):
    frame = pd.DataFrame({"time": np.arange(20), "close": np.arange(100., 120.)})
    if rejected:
        frame.attrs["invalid_candle_epochs"] = (20.,)
    else:
        frame.loc[18, "close"] = np.nan
    result = _regime_history(monkeypatch, frame, method="bocpd", fetch_limit=20)
    assert result["error_code"] == "regime_invalid_history"
