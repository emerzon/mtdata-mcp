import json

import numpy as np
import pytest

from mtdata.forecast import volatility as vol


def _ensemble(monkeypatch, components, **params):
    run = vol.forecast_volatility
    called = []

    def component(*, method, **kwargs):
        called.append(method)
        if isinstance(components[method], Exception):
            raise components[method]
        return components[method]

    monkeypatch.setattr(vol, "forecast_volatility", component)
    result = run("TEST", horizon=2, method="ensemble", params={"methods": list(components), **params})
    return result, called


def _estimate(value):
    return {"success": True, "horizon": 2, "volatility_per_bar": value, "volatility_horizon": value * 1.5}


@pytest.mark.parametrize("weights", [[True, 1], [0, 1], [-1, 1], [1, float("inf")], [2], None])
def test_invalid_weights_rejected_before_component_reads(monkeypatch, weights):
    result, calls = _ensemble(monkeypatch, {"ewma": {}, "parkinson": {}}, aggregator="weighted", weights=weights)
    assert "positive weight" in result["error"]
    assert calls == []


def test_mean_cannot_report_unused_weights(monkeypatch):
    result, calls = _ensemble(monkeypatch, {"ewma": {}, "parkinson": {}}, weights=[2, 1])
    assert "aggregator=weighted" in result["error"]
    assert calls == []


def test_overflowing_weight_total_preserves_relative_influence(monkeypatch):
    result, _ = _ensemble(
        monkeypatch, {"ewma": _estimate(0.01), "parkinson": _estimate(0.04)},
        aggregator="weighted", weights=[1.6e308, 8e307],
    )
    assert result["volatility_per_bar"] == pytest.approx(0.02)
    assert result["volatility_horizon"] == pytest.approx(0.03)
    assert result["params_used"]["weights"] == pytest.approx([2 / 3, 1 / 3])


def test_reweight_survivors_from_original_scale(monkeypatch):
    result, _ = _ensemble(
        monkeypatch, {"ewma": {"error": "unavailable"}, "parkinson": _estimate(0.01), "gk": _estimate(0.04)},
        aggregator="weighted", weights=[1e308, 2e-300, 1e-300],
    )
    assert result["volatility_per_bar"] == pytest.approx(0.02)
    assert result["params_used"]["effective_component_weights"] == pytest.approx([2 / 3, 1 / 3])
    assert result["component_errors"][0]["method"] == "ewma"


@pytest.mark.parametrize("override", [
    {"volatility_horizon": True}, {"volatility_per_bar": np.bool_(True)}, {"volatility_horizon": -1},
    {"volatility_per_bar": np.array(0.2)}, {"volatility_horizon": np.inf}, {"horizon": 2.5},
    {"status": "partial"}, {"success": "false"}, {"error": "bad forecast"}, {"truncated": True},
    {"volatility_unit": "percent"}, {"timeframe": "M1"}, {"symbol": "OTHER"}, {"method": "gk"},
])
def test_invalid_component_cannot_move_blend_or_poison_annualization(monkeypatch, override):
    result, _ = _ensemble(monkeypatch, {
        "ewma": {**_estimate(0.04), **override},
        "parkinson": {**_estimate(0.0), "bars_per_year": float("nan"), "volatility_annualized": "unknown"},
    })
    assert result["volatility_horizon"] == 0.0
    assert result["component_errors"][0]["method"] == "ewma"
    assert "volatility_horizon_annualized" not in result["components"][0]
    assert "volatility_annualized" not in result["components"][0]
    json.dumps(result, allow_nan=False)


def test_component_exception_is_isolated_and_disclosed(monkeypatch):
    result, _ = _ensemble(monkeypatch, {"ewma": RuntimeError("unavailable"), "parkinson": _estimate(0.02)})
    assert result["volatility_per_bar"] == 0.02
    assert result["component_errors"][0]["error"] == "unavailable"
