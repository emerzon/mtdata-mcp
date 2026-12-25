"""Reading the limits for orders from the environment."""

import pytest
from pydantic import ValidationError

from mtdata.bootstrap.settings import TradeGuardrailsRuntimeConfig
from mtdata.shared.trade_limits import TRADE_SETTINGS, TradeLimits, read_trade_limits


@pytest.fixture
def settings(monkeypatch):
    def _set(**values):
        for name, value in values.items():
            monkeypatch.setenv(name if name.startswith("MTDATA") else f"MTDATA_TRADE_{name}", value)

    return _set


def test_every_setting_reaches_its_limit(settings):
    settings(
        MTDATA_TRADING_ENABLED="no", GUARDRAILS_ENABLED="On", GUARDRAILS_IGNORE_ON_DEMO="1", ALLOWED_SYMBOLS="EURUSD, btcusd,",
        BLOCKED_SYMBOLS="US500.cash", MAX_VOLUME=" 1.5 ", MAX_VOLUME_BY_SYMBOL="EURUSD:0.5, btcusd=0.03", SAFETY_MAX_VOLUME="2",
        SAFETY_REQUIRE_STOP_LOSS="TRUE", SAFETY_MAX_DEVIATION="20", SAFETY_REDUCE_ONLY="y", MIN_MARGIN_LEVEL_PCT="200",
        MAX_FLOATING_LOSS="1e3", MAX_TOTAL_EXPOSURE_LOTS="3", MAX_RISK_PCT_OF_EQUITY="1.25", MAX_RISK_PCT_OF_BALANCE="2",
        MAX_RISK_PCT_OF_FREE_MARGIN="3",
    )
    assert read_trade_limits().model_dump() == {
        "trading_enabled": False, "guardrails_enabled": True, "guardrails_ignore_on_demo": True,
        "allowed_symbols": ["EURUSD", "BTCUSD"], "blocked_symbols": ["US500.CASH"], "max_volume": 1.5,
        "max_volume_by_symbol": {"EURUSD": 0.5, "BTCUSD": 0.03}, "safety_max_volume": 2.0, "safety_require_stop_loss": True,
        "safety_max_deviation": 20, "safety_reduce_only": True, "min_margin_level_pct": 200.0, "max_floating_loss": 1000.0,
        "max_total_exposure_lots": 3.0, "max_risk_pct_of_equity": 1.25, "max_risk_pct_of_balance": 2.0,
        "max_risk_pct_of_free_margin": 3.0, "problem": None, "unknown_settings": [],
    }
    assert len(TRADE_SETTINGS) == 19


@pytest.mark.parametrize("name, value, reason", [
    ("GUARDRAILS_ENABLED", "ture", "valid boolean"), ("MAX_RISK_PCT_OF_EQUITY", "1.5%", "valid number"),
    ("MAX_VOLUME", "nan", "finite"), ("MAX_FLOATING_LOSS", "inf", "finite"), ("MAX_RISK_PCT_OF_EQUITY", "-inf", "finite|greater"),
    ("MAX_VOLUME", "-1", "greater than or equal to 0"), ("SAFETY_MAX_DEVIATION", "1.5", "valid integer"),
    ("SAFETY_MAX_DEVIATION", "-1", "greater than or equal to 0"), ("MAX_VOLUME_BY_SYMBOL", "EURUSD:inf", "finite"),
    ("MAX_VOLUME_BY_SYMBOL", "EURUSD:-1", "greater"), ("MAX_VOLUME_BY_SYMBOL", "EURUSD 0.5", "write it like EURUSD:0.5"),
    ("MAX_VOLUME_BY_SYMBOL", ":0.5", "write it like"), ("MTDATA_TRADING_ENABLED", "", "is blank"),
    ("MTDATA_TRADING_ENABLED", "maybe", "valid boolean"),
])
def test_a_value_that_cannot_be_read_is_named(settings, name, value, reason):
    settings(**{name: value})
    full = name if name.startswith("MTDATA") else f"MTDATA_TRADE_{name}"
    with pytest.raises(ValueError, match=f"{full}.*({reason})"):
        read_trade_limits()


def test_a_failed_reload_keeps_all_limits(settings):
    settings(ALLOWED_SYMBOLS="EURUSD", MAX_RISK_PCT_OF_EQUITY="1")
    config = TradeGuardrailsRuntimeConfig()
    before = config.snapshot()
    settings(ALLOWED_SYMBOLS="BTCUSD", MAX_RISK_PCT_OF_EQUITY="1%")
    with pytest.raises(ValueError, match="MAX_RISK_PCT_OF_EQUITY"):
        config.reload_from_env()
    assert config.snapshot() is before and config.allowed_symbols == ["EURUSD"]
    # A program that starts with such a setting blocks all orders.
    started = TradeGuardrailsRuntimeConfig()
    assert (started.trading_enabled, started.is_enabled()) == (False, True)
    assert "MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY='1%'" in started.problem


def test_only_limits_count_as_limits(settings):
    settings(
        GUARDRAILS_ENABLED="1", GUARDRAILS_IGNORE_ON_DEMO="1", MTDATA_TRADING_ENABLED="1", MAX_VOLUME="", ALLOWED_SYMBOLS=" ",
        SAFETY_REDUCE_ONLY=" ", MAX_LOTS="1",
    )
    limits = read_trade_limits()
    assert (limits.is_enabled(), limits.rules) == (False, [])
    assert limits.unknown_settings[0].startswith("MTDATA_TRADE_MAX_LOTS is no setting of mtdata")


@pytest.mark.parametrize("name", ["max_volume", "safety_max_volume", "safety_max_deviation", "max_floating_loss", "max_risk_pct_of_equity"])
def test_zero_is_a_limit(name):
    limits = TradeLimits(**{name: 0})
    assert (limits.rules, limits.is_enabled()) == ([name], True)


def test_limits_do_not_change_while_an_order_is_checked():
    with pytest.raises(ValidationError):
        TradeLimits(max_volume=1).max_volume = 2
    with pytest.raises(AttributeError):
        TradeGuardrailsRuntimeConfig().max_volume = 2
