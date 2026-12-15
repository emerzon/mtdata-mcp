import pytest

from mtdata.forecast import volatility as vol


def _ensemble(monkeypatch, components, **params):
    run = vol.forecast_volatility
    called = []

    def component(*, method, **kwargs):
        called.append(method)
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
