"""What options_provider_status says about the settings, and what the settings mean."""

from inspect import unwrap

import pytest

from mtdata.bootstrap.settings import options_data_config
from mtdata.core.options import options_chain, options_provider_status


@pytest.fixture
def set_up(monkeypatch):
    for name in ("provider", "api_key", "base_url"):
        monkeypatch.setattr(options_data_config, name, getattr(options_data_config, name))
    for name in ("MTDATA_OPTIONS_PROVIDER", "MTDATA_OPTIONS_API_KEY", "TRADIER_TOKEN", "TRADIER_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def load(**environment):
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        options_data_config.reload_from_env()

    return load


def _status(detail="compact"):
    return unwrap(options_provider_status)(detail=detail)


@pytest.mark.parametrize("provider, key, effective, status, action", [
    (None, None, "yahoo", "ready_degraded", "configure_tradier_credentials"),
    (None, "secret", "tradier", "ready", None),
    ("", "secret", "tradier", "ready", None),
    ("tradier", "secret", "tradier", "ready", None),
    ("tradier", None, "yahoo", "misconfigured_using_fallback", "configure_tradier_credentials"),
    ("yahoo", None, "yahoo", "ready_degraded", "configure_tradier_credentials"),
    ("yahoo", "secret", "yahoo", "ready_degraded", "use_the_tradier_key"),
])
def test_the_settings_and_what_they_lead_to(set_up, provider, key, effective, status, action):
    environment = {"MTDATA_OPTIONS_PROVIDER": provider, "TRADIER_TOKEN": key}
    set_up(**{name: value for name, value in environment.items() if value is not None})

    result = _status()

    assert result["success"] is True
    assert result["configured_provider"] == (provider or "auto")
    assert result["effective_provider"] == effective
    assert result["configuration_status"] == status
    assert result.get("recommended_action") == action
    assert ("warnings" in result) is (effective == "yahoo")
    assert "secret" not in str(_status("full"))


def test_a_key_alone_is_enough_for_tradier(set_up, market):
    set_up(MTDATA_OPTIONS_API_KEY="secret")
    assert unwrap(options_chain)("AAPL")["provider"] == "tradier"


def test_the_status_claims_nothing_about_an_answer(set_up, market):
    set_up()

    result = _status()

    assert result["health_status"] == "unknown_not_checked"
    assert None not in result.values()
    assert not market.requests


def test_a_misspelled_provider_is_an_error(set_up):
    set_up(MTDATA_OPTIONS_PROVIDER="yahho", MTDATA_OPTIONS_API_KEY="secret")

    result = _status()

    assert result["success"] is False
    assert result["error_code"] == "options_provider_invalid"
    assert result["value"] == result["configured_provider"] == "yahho"
    assert result["effective_provider"] == "yahoo"
    assert result["valid_values"] == {"MTDATA_OPTIONS_PROVIDER": ["auto", "tradier", "yahoo"]}


def test_details_name_the_tools_and_the_address(set_up):
    set_up()
    full = _status("full")

    assert full["local_tools"] == ["options_barrier_price"]
    assert full["base_url"] == "https://api.tradier.com/v1"
