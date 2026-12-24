"""What a preview says about an order that would be refused."""

from __future__ import annotations

import pytest

from mtdata.bootstrap.settings import trade_guardrails_config
from tests.core._terminal import Terminal, connect, json_answer

_mt5_stub = Terminal()

ORDER = {"symbol": "XRPUSD", "order_type": "BUY", "volume": 0.1, "stop_loss": 1.065, "take_profit": 1.08}
CANDIDATE = {"symbol": "XRPUSD", "direction": "long", "sizing": {"method": "fixed_fraction", "risk_pct": 1.0}}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


def limit_trading(monkeypatch, **settings):
    monkeypatch.setenv("MTDATA_TRADE_GUARDRAILS_ENABLED", "1")
    for name, value in settings.items():
        monkeypatch.setenv(f"MTDATA_TRADE_{name}", value)
    trade_guardrails_config.reload_from_env()


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_a_preview_names_every_violated_limit(monkeypatch, terminal, detail):
    limit_trading(monkeypatch, ALLOWED_SYMBOLS="BTCUSD,ETHUSD", MAX_VOLUME="0.05")

    answer = json_answer("trade_place", **ORDER, detail=detail)

    assert answer["preview_ok"] is False
    assert answer["validation_passed"] is False
    assert answer["guardrail_blocked"] is True
    assert answer["guardrails_preview"]["blocked"] is True
    assert ["allowlist" in answer["violations"][0], "max volume" in answer["violations"][1]] == [True, True]
    assert answer["allowed_symbols_sample"] == ["BTCUSD", "ETHUSD"]
    assert answer["error_code"] == "symbol_not_in_allowlist"
    assert terminal.sent == []


@pytest.mark.parametrize("limit", [{"MAX_VOLUME": "0.05"}, {"MAX_RISK_PCT_OF_EQUITY": "0.01"}])
def test_a_limit_without_a_code_of_its_own_blocks_the_preview(monkeypatch, limit):
    limit_trading(monkeypatch, **limit)

    answer = json_answer("trade_place", **ORDER)

    assert answer["error_code"] == "preview_blocked"
    assert {} not in answer.values()


@pytest.mark.parametrize("name, arguments", [
    ("trade_place", {**ORDER, "stop_loss": None}),
    ("trade_place", {**ORDER, "stop_loss": 1.075}),
    ("trade_place", {**ORDER, "volume": 1_000.0}),
    ("trade_place", {**ORDER, "symbol": "NOPE"}),
    ("trade_modify", {"ticket": 1, "stop_loss": 1.06}),
    ("trade_close", {"ticket": 1}),
])
def test_every_failed_preview_says_so_and_can_be_found_in_the_log(name, arguments):
    answer = json_answer(name, **arguments)

    assert (answer["success"], answer["preview_ok"]) == (False, False)
    assert answer["request_id"] == answer["correlation_id"]


def test_a_refused_candidate_can_be_found_in_the_log():
    answer = json_answer("trade_risk_analyze", **CANDIDATE, entry=1.07, stop_loss=1.075)

    assert answer["candidate_valid"] is False
    assert answer["request_id"]
    assert "positions" not in answer


def test_a_candidate_without_a_stop_says_only_what_is_missing():
    answer = json_answer("trade_risk_analyze", **CANDIDATE, entry=1.07)

    assert answer["missing_fields"] == ["stop_loss"]
    assert "position_sizing" not in answer


def test_a_candidate_with_an_old_quote_gives_the_reason_once(terminal):
    terminal.quote_age = 700

    answer = json_answer("trade_risk_analyze", **CANDIDATE, stop_loss=1.065, take_profit=1.08)

    assert answer["error_code"] == "quote_not_live_ready"
    assert answer["quote_context"]["freshness_state"] == "stale"
    assert answer["error"] not in answer["quote_context"].values()
    assert answer["trade_evaluation"].keys() == {
        "status", "symbol", "direction", "direction_source", "entry", "sl", "tp",
    }


def test_a_preview_with_an_old_quote_gives_the_reason_once(terminal):
    terminal.quote_age = 700

    answer = json_answer("trade_place", **ORDER)

    said = [warning["message"] for warning in answer["warnings"]]
    assert any("stale" in message for message in said)
    assert not set(said) & set(answer["quote_context"].values())


def test_a_new_field_of_a_blocked_preview_reaches_the_reader():
    from mtdata.core.output_profiles import apply_public_output_profile

    failed = {"success": False, "error": "No.", "dry_run": True, "preview_ok": False, "account_state": {"equity": 1.0}}

    shown = apply_public_output_profile({**failed, "new_reason": "spread"}, tool_name="trade_place", detail="compact")

    assert shown["new_reason"] == "spread"
    assert "account_state" not in shown
