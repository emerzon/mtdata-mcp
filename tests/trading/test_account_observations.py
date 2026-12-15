import json
from datetime import datetime, timezone
from inspect import unwrap
from types import SimpleNamespace

import pytest

from mtdata.core.trading import account, safety


@pytest.mark.parametrize("key,value", [
    ("equity", True), ("equity", float("inf")), ("margin_free", None),
    ("margin_free", False), ("margin_free", float("nan")), ("margin", -1.),
    ("margin", None), ("margin", False),
])
def test_unobserved_account_margin_cannot_allow_new_exposure(monkeypatch, key, value):
    fields = dict(equity=1000., balance=1000., margin=0., margin_free=1000., trade_allowed=True)
    fields[key] = value
    gateway = SimpleNamespace(
        ensure_connection=lambda: None, account_info=lambda: SimpleNamespace(**fields),
        terminal_info=lambda: None, build_trade_preflight=lambda **kwargs: {"execution_ready_strict": True},
    )
    monkeypatch.setattr(account, "create_trading_gateway", lambda **kw: gateway)
    result = unwrap(account.trade_account_info)(detail="full")
    assert result[key] is None
    assert result["account_risk_status"] == "unknown"
    assert result["execution_ready"] is True
    assert result["new_exposure_allowed"] is result["trade_allowed"] is False
    assert result["broker_trade_allowed"] is True
    json.dumps(result, allow_nan=False)


def test_known_critical_pressure_takes_priority_over_missing_fields_and_flat_margin():
    assert safety.assess_margin_stress({"margin": 0., "margin_free": -1.})["status"] == "critical"
    assert safety.assess_margin_stress({"equity": 100., "margin": 95.})["status"] == "critical"
    assert safety.assess_margin_stress({"margin_level": 115.})["status"] == "critical"


@pytest.mark.parametrize("field,value", [
    ("server_time_msc", 1700000000750), ("server_time", 1700000000.75), ("time", 1700000000750),
])
def test_account_skew_uses_untruncated_retrieval_and_terminal_clocks(monkeypatch, field, value):
    terminal = SimpleNamespace(server_time_msc=True, time_msc=float("nan"), server_time=1e30)
    setattr(terminal, field, value)
    gateway = SimpleNamespace(
        ensure_connection=lambda: None, account_info=SimpleNamespace,
        terminal_info=lambda: terminal, build_trade_preflight=lambda **kw: {},
    )
    monkeypatch.setattr(account, "create_trading_gateway", lambda **kw: gateway)
    now = datetime.fromtimestamp(1700000000.875, timezone.utc)
    monkeypatch.setattr(account, "datetime", SimpleNamespace(now=lambda tz: now))
    result = unwrap(account.trade_account_info)()
    assert result["retrieved_at"] == "2023-11-14T22:13:20.875Z"
    assert result["server_time"] == "2023-11-14T22:13:20.750Z"
    assert result["server_time_source"] == f"mt5_terminal_info.{field}"
    assert result["clock_skew_seconds"] == .125
