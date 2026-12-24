from inspect import unwrap

import pytest

from mtdata.core import options as options_mod


def test_heston_compact_keeps_provider_and_american_limitation():
    payload = {
        "success": True,
        "symbol": "AAPL",
        "provider": "yahoo",
        "providers_used": ["yahoo"],
        "cached": False,
        "retrieved_at": "2026-08-25T20:00:00Z",
        "market_state": "POSTPOST",
        "american_surface_approximated_as_european": True,
        "selected_exercise_styles": ["american"],
        "usable_for_pricing": True,
        "params": {"v0": 0.04},
    }

    result = options_mod._apply_options_detail(
        payload,
        detail="compact",
        kind="heston_calibrate",
    )

    assert result["provider"] == "yahoo"
    assert result["providers_used"] == ["yahoo"]
    assert result["cached"] is False
    assert result["retrieved_at"] == "2026-08-25T20:00:00Z"
    assert result["market_state"] == "POSTPOST"
    assert result["american_surface_approximated_as_european"] is True
    assert result["selected_exercise_styles"] == ["american"]


def test_compact_options_chain_keeps_unusable_priced_rows_with_safety_flags() -> None:
    payload = {
        "success": True,
        "symbol": "AAPL",
        "option_chain_quality": "unusable",
        "option_chain_live_usable": False,
        "option_contract_quote_usable_count": 0,
        "option_contract_count": 20,
        "options": [
            {
                "strike": 300.0,
                "bid": 3.05,
                "ask": 3.25,
                "last": 3.17,
                "quote_freshness": "unknown",
                "quote_usable_for_live_analysis": False,
                "last_trade_recent_and_market_two_sided": False,
            },
        ],
        "warnings": [],
    }

    compact = options_mod._apply_options_detail(
        payload,
        detail="compact",
        kind="chain",
    )
    full = options_mod._apply_options_detail(
        payload,
        detail="full",
        kind="chain",
    )

    assert compact["success"] is True
    assert compact["option_chain_quality"] == "unusable"
    assert compact["options"] == [
        {
            "strike": 300.0,
            "last": 3.17,
            "bid": 3.05,
            "ask": 3.25,
            "quote_freshness": "unknown",
            "last_trade_recent_and_market_two_sided": False,
            "quote_usable_for_live_analysis": False,
        }
    ]
    assert "options_omitted" not in compact
    assert len(full["options"]) == 1


def test_options_chain_rejects_quote_usable_only_before_provider_query(monkeypatch):
    monkeypatch.setattr(options_mod, "_options_chain_provider_gate", lambda _: None)
    queried = {"called": False}

    def fail_query(**_kwargs):
        queried["called"] = True
        raise AssertionError("quote filters must not query the provider")

    monkeypatch.setattr(
        "mtdata.services.options_service._run_options_provider_query",
        fail_query,
    )
    raw = options_mod.options_chain
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__

    result = raw("AAPL", quote_usable_only=True)

    assert result["success"] is False
    assert result["error_code"] == "capability_unavailable"
    assert result["capability"] == "option_quote_timestamps"
    assert queried["called"] is False


def test_options_chain_rejects_reversed_strike_bounds():
    raw = options_mod.options_chain
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__
    result = raw("AAPL", min_strike=320, max_strike=300, limit=1)
    assert result["success"] is False
    assert result["error_code"] == "invalid_parameter_range"
    assert result["details"]["min_strike"] == 320
    assert result["details"]["max_strike"] == 300


def test_options_chain_rejects_reversed_moneyness_bounds():
    raw = options_mod.options_chain
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__
    result = raw("AAPL", min_moneyness_pct=5, max_moneyness_pct=-5, limit=1)
    assert result["success"] is False
    assert result["error_code"] == "invalid_parameter_range"


def test_options_ordered_bounds_allow_equal_values():
    assert (
        options_mod._validate_options_ordered_bounds(
            "min_strike", 100, "max_strike", 100
        )
        is None
    )


def test_provider_no_data_error_uses_stable_code():
    payload = options_mod._options_provider_no_data_error(
        "NOTAREAL",
        ValueError("No options data found for NOTAREAL"),
    )
    assert payload["error_code"] == "options_data_not_found"
    assert payload["classification"] == "unknown_symbol_or_no_listed_options"
    assert payload["retryable"] is False


def test_options_venue_error_interpolates_rejected_suffix():
    symbol, error = options_mod._normalize_options_symbol("VOD.L")

    assert symbol is None
    assert error is not None
    assert ".L" in error["error"]
    assert "{suffix}" not in error["error"]


def test_options_expirations_maps_provider_no_data_to_stable_error(monkeypatch):
    monkeypatch.setattr(
        "mtdata.services.options_service.get_options_expirations",
        lambda **kwargs: (_ for _ in ()).throw(ValueError("No options data found")),
    )
    monkeypatch.setattr(options_mod, "_options_chain_provider_gate", lambda _: None)
    raw = options_mod.options_expirations
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__

    result = raw("NOTAREAL")

    assert result["success"] is False
    assert result["error_code"] == "options_data_not_found"
    assert result["classification"] == "unknown_symbol_or_no_listed_options"


def test_options_expirations_compact_paginates_provider_calendar(monkeypatch):
    monkeypatch.setattr(
        "mtdata.services.options_service.get_options_expirations",
        lambda **kwargs: {
            "success": True,
            "symbol": kwargs["symbol"],
            "expirations": [f"2026-{month:02d}-19" for month in range(1, 13)],
            "expiration_count": 12,
        },
    )
    monkeypatch.setattr(options_mod, "_options_chain_provider_gate", lambda _: None)
    raw = options_mod.options_expirations
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__

    result = raw("AAPL", limit=3, offset=2)

    assert result["expirations"] == ["2026-03-19", "2026-04-19", "2026-05-19"]
    assert result["available_count"] == 12
    assert result["pagination"] == {
        "total": 12,
        "returned": 3,
        "offset": 2,
        "limit": 3,
        "has_more": True,
        "more_available": 7,
        "next_offset": 5,
    }


def test_options_expirations_limit_help_discloses_compact_default() -> None:
    from mtdata.core.param_help import COMMAND_PARAM_HELP_OVERRIDES

    help_text = COMMAND_PARAM_HELP_OVERRIDES[("options_expirations", "limit")]
    assert "defaults to the nearest 12" in help_text
    assert "has_more" in help_text


def test_options_barrier_price_help_discloses_bsm_rate_convention() -> None:
    from mtdata.core.param_help import COMMAND_PARAM_HELP_OVERRIDES

    rate_help = COMMAND_PARAM_HELP_OVERRIDES[("options_barrier_price", "risk_free_rate")]
    yield_help = COMMAND_PARAM_HELP_OVERRIDES[("options_barrier_price", "dividend_yield")]
    assert "risk-free rate r" in rate_help
    assert "foreign/base" in yield_help


@pytest.mark.parametrize("tool, parameter, value", [
    ("options_expirations", "offset", -1),
    ("options_expirations", "limit", 0),
    ("options_chain", "limit", True),
    ("options_chain", "offset", 1.5),
    ("options_chain", "min_volume", float("inf")),
    ("options_chain", "max_strike", float("inf")),
    ("options_chain", "min_moneyness_pct", float("-inf")),
    ("options_chain", "max_quote_age_seconds", float("nan")),
    ("options_heston_calibrate", "max_contracts", 5.2),
])
def test_invalid_options_controls_rejected_before_provider_access(monkeypatch, tool, parameter, value):
    monkeypatch.setattr(options_mod, "_options_chain_provider_gate", lambda *_: pytest.fail("provider gate"))
    result = unwrap(getattr(options_mod, tool))("AAPL", **{parameter: value})
    assert result["error_code"] == "invalid_input"
    assert result["parameter"] == parameter


@pytest.mark.parametrize("days", [True, float("inf")])
def test_barrier_maturity_must_be_a_number_of_days(days):
    result = unwrap(options_mod.options_barrier_price)(
        spot=100, strike=100, barrier=120, maturity_days=days, volatility=0.2,
    )
    assert result["error_code"] == "invalid_input"
    assert result["parameter"] == "maturity_days"


def test_barrier_maturity_cannot_be_truncated():
    pytest.importorskip("QuantLib")
    price = unwrap(options_mod.options_barrier_price)
    two, more, three = (
        price(spot=100, strike=100, barrier=120, maturity_days=days, volatility=0.2)["price"] for days in (2, 2.5, 3)
    )
    assert two < more < three


@pytest.mark.parametrize("parameter", ["risk_free_rate", "dividend_yield"])
@pytest.mark.parametrize("value", [float("inf"), float("nan"), True])
def test_options_rates_must_be_finite_before_pricing_or_calibration(monkeypatch, parameter, value):
    monkeypatch.setattr(options_mod, "_options_chain_provider_gate", lambda *_: pytest.fail("provider gate"))
    args = {parameter: value}
    price = unwrap(options_mod.options_barrier_price)(
        spot=120, strike=100, barrier=110, maturity_days=10, **args,
    )
    calibration = unwrap(options_mod.options_heston_calibrate)("AAPL", **args)
    for result in (price, calibration):
        assert result["error_code"] == "invalid_input"
        assert result["parameter"] == parameter
