import inspect
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.core.regime import api, detect
from mtdata.core.regime.payload import _consolidate_payload
from mtdata.core.regime.smoothing import _confirm_state_changes_causally


def test_unobserved_bars_break_pending_confirmation_and_are_not_transitions():
    path, info = _confirm_state_changes_causally(np.array([-1, 0, 1, -1, 1, 1, -1]), 2)
    assert path.tolist() == [-1, 0, 0, -1, 0, 1, -1]
    assert info["transitions_after"] == 1
    assert info["pending_bars"] == 0


@pytest.mark.parametrize("latest", [0, 1, -1])
def test_missing_states_split_regimes_and_cannot_supply_a_current_label(latest):
    result = _consolidate_payload(
        {"times": ["a", "b", "c", "d"], "state": [0, 0, -1, latest]},
        "clustering", "compact",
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
    ("rule_based", {"window_bars": 20.5}), ("all", {"min_regime_bars": 1.5}),
    ("ms_ar", {"order": float("inf")}), ("bocpd", {"lookback": -1}),
])
def test_regime_does_not_truncate_numeric_controls(monkeypatch, method, params):
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: pytest.fail("unexpected connection"))
    result = inspect.unwrap(api.regime_detect)("S", method=method, params=params)
    assert result["error_code"] == "invalid_input"
    assert next(iter(params)) in result["error"]


def test_nested_lookback_is_applied_to_explicit_ranges_before_validating_states(monkeypatch):
    frame = pd.DataFrame({"time": np.arange(30), "close": np.arange(30) + 1.})
    monkeypatch.setattr(api, "mt5_connection_error", lambda *_: None)
    monkeypatch.setattr(api, "resolve_public_symbol", lambda symbol, **kw: (symbol, None))
    monkeypatch.setattr(api, "_fetch_history", lambda *a, **kw: frame)
    result = inspect.unwrap(api.regime_detect)(
        "S", method="hmm", end="2024-01-01", params={"lookback": "10", "n_states": 11},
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
