"""What forecast_generate answers: short by default, with all details on request."""

import pytest

from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases import compact
from mtdata.forecast.use_cases.generate import run_forecast_generate

ENGINE = {
    "success": True,
    "last_observation_time": "2026-06-02 19:00", "data_as_of": "2026-06-02 19:00", "last_bar_open": "2026-06-02 18:00",
    "timezone": "UTC",
    "last_price": 1.05, "last_price_source": "candle_close", "price_basis": "bid", "digits": 5,
    "last_price_age_seconds": 3600, "last_price_age": "1h 0m", "last_price_stale": False, "stale_after_seconds": 10800,
    "forecast_time": ["2026-06-02 20:00", "2026-06-02 21:00", "2026-06-02 22:00"],
    "forecast_epoch": [1780430400.0, 1780434000.0, 1780437600.0],
    "forecast_bar_states": ["forming", "future", "future"],
    "forecast_price": [1.0500049, 1.0501, 1.0502], "lower_price": [1.0490049, 1.049, 1.0485], "upper_price": [1.0510051, 1.0512, 1.0519],
    "ci_status": "available", "ci_available": True, "ci_alpha": 0.1, "interval_method": "recent_volatility",
    "forecast_step_seconds": 3600, "forecast_anchor": "next_timeframe_bar_after_last_observation",
    "forecast_start_time": "2026-06-02 20:00", "denoise_applied": False,
    "history_sample_ok": True, "forecast_reliability": "adequate", "recommended_history_bars": 300,
    "params_used": {"alpha": 0.2},
    "diagnostics": {
        "history_start_time": "2026-01-01 00:00", "history_end_time": "2026-06-02 18:00", "history_bars_used": 1000,
    },
}


def _answer(monkeypatch=None, *, detail="compact", quantity="price", **changes):
    payload = {key: value for key, value in {**ENGINE, **changes}.items() if value is not None}
    request = ForecastGenerateRequest(
        symbol="EURUSD", method="theta", horizon=len(payload.get("forecast_time", [1])), detail=detail,
        quantity="price" if quantity == "custom" else quantity,
    )
    return run_forecast_generate(
        request, forecast_impl=lambda **kwargs: {"method": kwargs["method"], "horizon": kwargs["horizon"], "quantity": quantity, **payload},
        log_events=False,
    )


@pytest.fixture(autouse=True)
def _dollars(monkeypatch):
    monkeypatch.setattr(compact, "_symbol_price_currency", lambda symbol: "USD")


def test_the_short_answer_starts_with_the_forecast_and_has_no_fixed_texts():
    answer = _answer()
    assert answer == {
        "success": True, "symbol": "EURUSD", "timeframe": "H1", "method": "theta", "horizon": 3, "quantity": "price",
        "last_observation_time": "2026-06-02T19:00Z", "last_price": 1.05,
        "forecast": [
            {"time": "2026-06-02T20:00Z", "bar_state": "forming", "value": 1.05, "lower_price": 1.049, "upper_price": 1.05101},
            {"time": "2026-06-02T21:00Z", "bar_state": "future", "value": 1.0501, "lower_price": 1.049, "upper_price": 1.0512},
            {"time": "2026-06-02T22:00Z", "bar_state": "future", "value": 1.0502, "lower_price": 1.0485, "upper_price": 1.0519},
        ],
        "forecast_vs_last_price": {"direction": "neutral", "direction_actionable": False, "horizon_delta_pct": 0.019},
        "ci_status": "available", "ci_alpha": 0.1, "interval_method": "recent_volatility",
        "freshness": "fresh, anchor 1h 0m ago", "digits": 5, "history_bars_used": 1000,
    }
    assert list(answer)[7:10] == ["last_price", "forecast", "forecast_vs_last_price"]


def test_standard_detail_says_how_the_forecast_was_made():
    answer = _answer(detail="standard")
    assert answer["detail"] == "standard"
    assert answer["forecast"] == _answer()["forecast"]
    assert answer["params_used"] == {"alpha": 0.2}
    assert (answer["library"], answer["trust_level"], answer["price_currency"]) == ("native", "adequate", "USD")
    window = answer["data_window"]
    assert (window["history_start"], window["history_end"], window["history_bars_used"]) == ("2026-01-01T00:00Z", "2026-06-02T18:00Z", 1000)
    assert (window["last_bar_complete"], window["last_observation_stale"]) == (True, False)
    assert answer["forecast_vs_last_price"]["direction_threshold_pct"] == 0.05
    assert not {"forecast_price", "forecast_epoch", "diagnostics", "series"} & set(answer)


@pytest.mark.parametrize("found", [
    {}, {"range_check": {"inside_pct": 91.2, "width_factor": 0.97}}, {"best_matches": [{"similarity": 0.8}]},
    {"ensemble": {"weights": {"naive": 1.0}}}, {"warnings": ["Something is odd."]},
])
def test_full_detail_has_every_field_of_the_short_answer_and_repeats_no_row(found):
    short, full = _answer(**found), _answer(detail="full", **found)
    assert full["data_window"]["history_bars_used"] == short.pop("history_bars_used")
    assert short.pop("forecast_vs_last_price").items() <= full["forecast_vs_last_price"].items()
    assert short.items() <= full.items()
    assert full["row_key"] == "forecast"
    # The engine has one list per column of the rows.
    lists = {"forecast_time", "forecast_epoch", "forecast_bar_states", "forecast_price", "lower_price", "upper_price", "series"}
    assert not lists & set(full)


def test_the_summary_has_the_two_ends_instead_of_all_bars():
    answer = _answer(detail="summary")
    assert "forecast" not in answer
    assert answer["forecast_endpoints"] == {
        "start_time": "2026-06-02T20:00Z", "start_value": 1.05, "start_lower_price": 1.049, "start_upper_price": 1.05101,
        "end_time": "2026-06-02T22:00Z", "end_value": 1.0502, "end_lower_price": 1.0485, "end_upper_price": 1.0519,
    }
    assert answer["forecast_vs_last_price"]["direction"] == "neutral"


def test_the_summary_keeps_the_range_of_returns_and_custom_targets():
    """It said ci_status: available, and no bounds."""
    bounds = {"lower": [1600.0, 1650.0, 1700.0], "upper": [1800.0, 1900.0, 2000.0]}
    no_price = dict.fromkeys(("forecast_price", "lower_price", "upper_price"))
    custom = _answer(
        detail="summary", quantity="custom", target={"mode": "custom", "base": "tick_volume"},
        forecast_target=[1700.0, 1750.0, 1800.0], lower_target=bounds["lower"], upper_target=bounds["upper"], **bounds, **no_price,
    )
    assert custom["forecast_endpoints"] == {
        "start_time": "2026-06-02T20:00Z", "start_value": 1700.0, "start_lower": 1600.0, "start_upper": 1800.0,
        "end_time": "2026-06-02T22:00Z", "end_value": 1800.0, "end_lower": 1700.0, "end_upper": 2000.0,
    }
    returns = _answer(
        detail="summary", quantity="return", forecast_return=[0.0, -0.001, 0.002],
        lower_return=[-0.001, -0.002, -0.001], upper_return=[0.001, 0.0005, 0.004],
    )["forecast_endpoints"]
    assert (returns["end_return"], returns["end_lower_return"], returns["end_upper_return"]) == (0.002, -0.001, 0.004)
    assert (returns["end_price"], returns["end_lower_price"], returns["end_upper_price"]) == (1.0502, 1.0485, 1.0519)


@pytest.mark.parametrize("direction, prices, lower, upper, change", [
    ("bullish", [1.0505, 1.052, 1.0535], [1.0501, 1.0515, 1.052], [1.052, 1.054, 1.056], 0.3333),
    ("bearish", [1.0495, 1.048, 1.0465], [1.048, 1.046, 1.044], [1.0499, 1.0485, 1.048], -0.3333),
])
def test_a_forecast_has_a_direction_only_if_its_range_leaves_the_last_price(direction, prices, lower, upper, change):
    beyond = {"forecast_price": prices, "lower_price": lower, "upper_price": upper}
    assert _answer(**beyond)["forecast_vs_last_price"] == {
        "direction": direction, "direction_actionable": True, "horizon_delta_pct": change,
    }
    no_range = {"ci_status": None, "ci_available": None, "lower_price": None, "upper_price": None}
    for doubt, reason in (
        ({"lower_price": [1.04] * 3, "upper_price": [1.06] * 3}, "horizon_interval_contains_last_price"),
        (no_range, "forecast_uncertainty_not_available"),
        ({"last_price_stale": True}, "forecast_history_policy_not_met"),
    ):
        assert _answer(**{**beyond, **doubt})["forecast_vs_last_price"] == {
            "point_estimate_direction": direction, "direction_actionable": False, "direction_suppressed_reason": reason,
            "horizon_delta_pct": change,
        }


@pytest.mark.parametrize("assumed", [{"mu": 0.001}, {"sigma": 0.0003}, {"mu": 0.001, "sigma": 0.0003}])
def test_a_direction_that_the_request_put_in_is_no_finding(assumed):
    rising = {"forecast_price": [1.0505, 1.052, 1.0535], "lower_price": [1.0501, 1.0515, 1.052], "upper_price": [1.052, 1.054, 1.056]}
    answer = _answer(method="mc_gbm", params_used={"mu": 0.0, **assumed}, **rising)
    assert answer["params_used"] == assumed
    assert answer["forecast_vs_last_price"] == {
        "point_estimate_direction": "bullish", "direction_actionable": False,
        "direction_suppressed_reason": "assumed_by_request", "horizon_delta_pct": 0.3333,
    }
    # Without an assumption, there is nothing to tell.
    assert "params_used" not in _answer(method="mc_gbm", params_used={"mu": 0.0})


@pytest.mark.parametrize("path", [[1.05] * 3, [1.05001, 1.05002, 1.05003]])
def test_repeating_the_last_price_is_a_forecast_like_any_other(path):
    # No method beats it reliably on prices, and its range is as good as that of any other.
    answer = _answer(forecast_price=path)
    assert answer["forecast_vs_last_price"]["direction"] == "neutral"
    assert "warnings" not in answer and "trust_level" not in answer
    assert "suggested_methods" not in answer


def test_doubts_about_the_history_are_shown_once():
    doubts = {
        "forecast_reliability": "low", "forecast_reliability_reason": "below_recommended_history",
        "history_sample_ok": False, "history_shortfall_bars": 33,
        "history_sample_issues": [{"code": "history_below_method_minimum", "shortfall_bars": 33}],
        "warnings": ["Low-history forecast."],
    }
    answer = _answer(**doubts)
    assert set(answer) - set(_answer()) == {"trust_level", "warnings"}
    assert (answer["trust_level"], answer["warnings"]) == ("low", ["Low-history forecast."])
    more = _answer(detail="standard", **doubts)
    assert more["trust_blockers"] == ["insufficient_history_sample"]
    assert doubts.items() <= more.items()


def test_a_lookback_is_mentioned_only_if_there_were_too_few_bars():
    assert _answer(lookback_satisfied=True, lookback_shortfall_bars=0) == _answer()
    short = _answer(lookback_satisfied=False, lookback_shortfall_bars=134)
    assert (short["lookback_satisfied"], short["lookback_shortfall_bars"]) == (False, 134)


@pytest.mark.parametrize("state, reason", [
    ({"last_price_stale": True}, "history_freshness_policy_not_met"),
    ({"history_policy_ok": False, "market_status": "closed", "note": "Market is closed.", "assumed_closure_seconds": 172800},
     "market_closed"),
    ({"history_policy_ok": False, "history_policy_reason": "zero_phase_denoise_uses_future_observations"},
     "zero_phase_denoise_uses_future_observations"),
])
def test_a_history_that_cannot_be_used_live_says_why(state, reason):
    answer = _answer(**state)
    assert (answer["trust_level"], answer["trust_blockers"]) == ("degraded", [reason])
    # A warning of the output layer says that the market is closed.
    assert not {"note", "assumed_closure_seconds"} & set(answer)


def test_an_old_last_price_is_shown():
    answer = _answer(last_price_age_seconds=101884, last_price_age="1d 4h", last_price_stale=True)
    assert answer["freshness"] == "stale, anchor 1d 4h ago (policy: 3h 0m)"
    assert (answer["trust_level"], answer["trust_blockers"]) == ("degraded", ["history_freshness_policy_not_met"])


def test_a_missing_range_is_explained_once():
    reason = "A range needs at least 20 bars of history; there are 19."
    answer = _answer(
        ci_status="unavailable", ci_available=False, interval_method=None, lower_price=None, upper_price=None,
        ci_unavailable_reason=reason, warnings=[reason],
    )
    assert (answer["ci_status"], answer["warnings"]) == ("unavailable", [reason])
    assert answer["trust_blockers"] == ["forecast_uncertainty_not_available"]
    assert "lower_price" not in answer["forecast"][0]


@pytest.mark.parametrize("detail, components", [
    ("compact", {}), ("summary", {}),
    ("standard", {"components": {"naive": [1.05, 1.05, 1.05]}}), ("full", {"components": {"naive": [1.05, 1.05, 1.05]}}),
])
def test_what_a_method_found_out_stays_in_the_answer(detail, components):
    phases = [{"volatility_pct_per_bar": 0.04, "probability_now": 0.9, "average_bars": 6.6}]
    ensemble = {"weights": {"naive": 0.5}, "components": {"naive": [1.0500012, 1.0500012, 1.0500012]}}
    answer = _answer(detail=detail, market_phases=phases, ensemble=ensemble)
    assert answer["market_phases"] == phases
    # What each member forecast is a detail.
    assert answer["ensemble"] == {"weights": {"naive": 0.5}, **components}


def test_returns_come_with_their_prices():
    answer = _answer(
        quantity="return", forecast_return=[0.0000123456789, -0.001, 0.002],
        lower_return=[-0.001, -0.002, -0.001], upper_return=[0.001, 0.0005, 0.004],
    )
    assert answer["forecast"][0] == {
        "time": "2026-06-02T20:00Z", "bar_state": "forming", "return": 0.000012345679, "price": 1.05,
        "lower_price": 1.049, "upper_price": 1.05101, "lower_return": -0.001, "upper_return": 0.001,
    }
    assert answer["return_unit"] == "log_return"


def test_one_volatility_estimate_covers_the_whole_horizon():
    keep = {"last_observation_time": "2026-06-02 19:00", "forecast_time": ["t1", "t2", "t3"], "success": True}
    answer = _answer(**{
        **dict.fromkeys(ENGINE), **keep, "volatility_per_bar": 0.012345, "volatility_annualized": 0.194444,
        "volatility_horizon": 0.021234, "input_evidence": {"row_sha256": "a" * 64}, "fit_diagnostics": {"shape": [99, 2]},
    }, quantity="volatility")
    assert answer["forecast"] == [{
        "start_time": "t1", "end_time": "t3",
        "volatility_horizon_pct": 2.1234, "volatility_per_bar_pct": 1.2345, "volatility_annualized_pct": 19.4444,
    }]
    assert answer["quantity_note"] == "One estimate for the whole horizon, not a value for each bar."
    assert not {"input_evidence", "fit_diagnostics", "forecast_time"} & set(answer)
