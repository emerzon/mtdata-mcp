from mtdata.core.forecast import _attach_forecast_compute_hint


def test_conformal_compute_cost_counts_calibration_anchors() -> None:
    def cost(payload):
        answer = _attach_forecast_compute_hint({"success": True}, operation="forecast_conformal_intervals", payload=payload)
        assert answer["compute_intensity"] == "high"
        return answer["compute_cost"]

    assert cost({"steps": 30}) == {
        "unit": "rolling_backtest_anchors",
        "estimated": 30,
        "drivers": "steps (one forecast fit per calibration anchor)",
    }
    assert cost({})["estimated"] == 50


def test_only_successful_intervals_name_their_cost() -> None:
    for operation, answer in (("forecast_generate", {"success": True}), ("forecast_conformal_intervals", {"error": "no data"})):
        assert _attach_forecast_compute_hint(answer, operation=operation, payload={}) == answer
