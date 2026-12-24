"""What options_provider_status says about the settings."""

import pytest

from mtdata.bootstrap.settings import options_data_config
from mtdata.core.options import options_provider_status


@pytest.fixture(autouse=True)
def _keep_settings(monkeypatch):
    for name in ("provider", "api_key", "base_url"):
        monkeypatch.setattr(options_data_config, name, getattr(options_data_config, name))


def _call(detail):
    fn = getattr(options_provider_status, "__wrapped__", options_provider_status)
    return fn(detail=detail)


def test_compact_provider_status_is_an_operational_summary():
    out = _call("compact")

    assert out["detail"] == "compact"
    assert "effective_provider" in out
    assert "provider_mode" in out
    assert "configuration_status" in out
    assert "health_status" in out
    assert "degraded" in out
    assert "chain_health_checked" not in out
    assert "usable_now" not in out
    assert "allowed_provider_values" not in out
    assert "chain_dependent_tools" not in out
    assert "tradier_docs" not in out


def test_full_provider_status_keeps_remediation_when_unconfigured():
    out = _call("full")
    if out.get("action_required"):
        assert out.get("remediation")


def test_provider_status_marks_tradier_without_key_as_yahoo_fallback(monkeypatch):
    monkeypatch.setattr(options_data_config, "provider", "tradier")
    monkeypatch.setattr(options_data_config, "api_key", None)

    out = _call("full")

    assert out["configured_provider"] == "tradier"
    assert out["effective_provider"] == "yahoo"
    assert out["configured_provider_ready"] is False
    assert out["configured_provider_status"] == "misconfigured_using_fallback"
    assert out["local_tools_ready"] is True
    assert out["provider_configured"] is False
    assert out["chain_request_supported"] is True
    assert out["chain_health_checked"] is False
    assert out["chain_provider_reachable"] is None
    assert out["chain_data_ready"] is None
    assert out["usable_now"] is None
    assert out["live_chain_requests_expected_to_work"] is None
    assert out["chain_health_status"] == "unknown_not_checked"
    assert out["degraded"] is True
    assert out["provider_mode"] == "anonymous_fallback"
    assert out["action_required"] is None
    assert out["recommended_action"] == "configure_tradier_credentials"
    assert "retry anonymous Yahoo cookie/crumb access" in out["recommendation"]
    assert out["warnings"] == [
        "Options chain access is using anonymous Yahoo cookie/crumb fallback; "
        "it is best-effort and may return 401/429."
    ]


def test_provider_status_marks_anonymous_yahoo_as_degraded_but_usable(monkeypatch):
    monkeypatch.setattr(options_data_config, "provider", "yahoo")
    monkeypatch.setattr(options_data_config, "api_key", None)

    out = _call("full")

    assert out["configured_provider_ready"] is True
    assert out["provider_configured"] is True
    assert out["chain_request_supported"] is True
    assert out["chain_health_checked"] is False
    assert out["chain_provider_reachable"] is None
    assert out["chain_data_ready"] is None
    assert out["usable_now"] is None
    assert out["live_chain_requests_expected_to_work"] is None
    assert out["chain_health_status"] == "unknown_not_checked"
    assert out["action_required"] is None
    assert out["degraded"] is True
    assert out["provider_mode"] == "anonymous_fallback"
    assert out["configured_provider_status"] == "ready_degraded"
    assert out["configuration_status"] == "ready_degraded"


def test_a_misspelled_provider_is_an_error(monkeypatch):
    monkeypatch.setenv("MTDATA_OPTIONS_PROVIDER", "yahho")
    options_data_config.reload_from_env()

    out = _call("full")

    assert out["success"] is False
    assert out["error_code"] == "options_provider_invalid"
    assert out["configured_provider"] == "yahho"
    assert out["effective_provider"] == "yahoo"
    assert out["valid_values"] == {"MTDATA_OPTIONS_PROVIDER": ["auto", "tradier", "yahoo"]}
    assert "Invalid MTDATA_OPTIONS_PROVIDER value 'yahho'" in out["warnings"][0]
