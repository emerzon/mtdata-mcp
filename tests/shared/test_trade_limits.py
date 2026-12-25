"""Reading the limits for orders from the environment."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from mtdata.bootstrap.settings import TradeGuardrailsRuntimeConfig
from mtdata.shared.trade_limits import ORDER_SETTINGS, TradeLimits, read_trade_limits


@pytest.fixture
def settings(monkeypatch):
    def _set(**values):
        for name, value in values.items():
            monkeypatch.setenv(name if name.startswith("MTDATA") else f"MTDATA_TRADE_{name}", value)

    return _set


def test_every_setting_reaches_its_limit(settings):
    settings(
        MTDATA_TRADING_ENABLED="no", GUARDRAILS_IGNORE_ON_DEMO="1", ALLOWED_SYMBOLS="EURUSD, btcusd,",
        BLOCKED_SYMBOLS="US500.cash", MAX_VOLUME=" 1.5 ", MAX_VOLUME_BY_SYMBOL="EURUSD:0.5, btcusd=0.03",
        SAFETY_REQUIRE_STOP_LOSS="TRUE", SAFETY_MAX_DEVIATION="20", SAFETY_REDUCE_ONLY="y", MIN_MARGIN_LEVEL_PCT="200",
        MAX_FLOATING_LOSS="1e3", MAX_TOTAL_EXPOSURE_LOTS="3", MAX_RISK_PCT_OF_EQUITY="1.25", MAX_RISK_PCT_OF_BALANCE="2",
        MAX_RISK_PCT_OF_FREE_MARGIN="3", MTDATA_ORDER_MAGIC="18446744073709551615",
    )
    assert read_trade_limits().model_dump() == {
        "trading_enabled": False, "guardrails_ignore_on_demo": True,
        "allowed_symbols": ["EURUSD", "BTCUSD"], "blocked_symbols": ["US500.CASH"], "max_volume": 1.5,
        "max_volume_by_symbol": {"EURUSD": 0.5, "BTCUSD": 0.03}, "safety_max_volume": None, "safety_require_stop_loss": True,
        "safety_max_deviation": 20, "safety_reduce_only": True, "min_margin_level_pct": 200.0, "max_floating_loss": 1000.0,
        "max_total_exposure_lots": 3.0, "max_risk_pct_of_equity": 1.25, "max_risk_pct_of_balance": 2.0,
        "max_risk_pct_of_free_margin": 3.0, "order_magic": 2**64 - 1, "problem": None, "wrong_names": [],
    }
    assert len(ORDER_SETTINGS) == 19


@pytest.mark.parametrize("name, value, reason", [
    ("SAFETY_REDUCE_ONLY", "ture", "valid boolean"), ("MAX_RISK_PCT_OF_EQUITY", "1.5%", "valid number"),
    ("MAX_VOLUME", "nan", "finite"), ("MAX_FLOATING_LOSS", "inf", "finite"), ("MAX_RISK_PCT_OF_EQUITY", "-inf", "finite|greater"),
    ("MAX_VOLUME", "-1", "greater than or equal to 0"), ("SAFETY_MAX_DEVIATION", "1.5", "valid integer"),
    ("SAFETY_MAX_DEVIATION", "-1", "greater than or equal to 0"), ("MAX_VOLUME_BY_SYMBOL", "EURUSD:inf", "finite"),
    ("MAX_VOLUME_BY_SYMBOL", "EURUSD:-1", "greater"), ("MAX_VOLUME_BY_SYMBOL", "EURUSD 0.5", "write it like EURUSD:0.5"),
    ("MAX_VOLUME_BY_SYMBOL", ":0.5", "write it like"), ("MTDATA_TRADING_ENABLED", "", "is blank"),
    ("MTDATA_TRADING_ENABLED", "maybe", "valid boolean"), ("MTDATA_ORDER_MAGIC", "abc", "valid integer"),
    ("MTDATA_ORDER_MAGIC", "-5", "greater than or equal to 0"), ("MTDATA_ORDER_MAGIC", "18446744073709551616", "less than"),
])
def test_a_value_that_cannot_be_read_is_named(settings, name, value, reason):
    settings(**{name: value})
    full = name if name.startswith("MTDATA") else f"MTDATA_TRADE_{name}"
    with pytest.raises(ValueError, match=f"{full}.*({reason})"):
        read_trade_limits()


def test_a_value_of_several_lines_is_not_shown(settings):
    """If its quote is not closed, a limit holds the next lines of the settings file, perhaps the one with the password."""
    settings(ALLOWED_SYMBOLS="EURUSD\nMT5_PASSWORD=my-secret\nMT5_SERVER=Demo")
    with pytest.raises(ValueError, match="^MTDATA_TRADE_ALLOWED_SYMBOLS has more than one line. Close its quote.$"):
        read_trade_limits()


@pytest.mark.parametrize("name, value, field, read", [
    ("MTDATA_TRADING_ENABLED", "1 ", "trading_enabled", True), ("MTDATA_TRADING_ENABLED", " off ", "trading_enabled", False),
    ("SAFETY_REDUCE_ONLY", "true ", "safety_reduce_only", True), ("SAFETY_MAX_DEVIATION", " 10 ", "safety_max_deviation", 10),
    ("MTDATA_ORDER_MAGIC", "77 ", "order_magic", 77), ("MTDATA_ORDER_MAGIC", " ", "order_magic", 234000),
])
def test_spaces_around_a_value_mean_nothing(settings, name, value, field, read):
    """In a Windows prompt, 'set MTDATA_TRADING_ENABLED=1 && mtdata-cli ...' sets '1 ', which blocked all orders."""
    settings(**{name: value})
    assert getattr(read_trade_limits(), field) == read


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
        GUARDRAILS_IGNORE_ON_DEMO="1", MTDATA_TRADING_ENABLED="1", MAX_VOLUME="", ALLOWED_SYMBOLS=" ", SAFETY_REDUCE_ONLY=" ",
        MAX_LOTS="1", LOTS="",
    )
    limits = read_trade_limits()
    assert (limits.is_enabled(), limits.rules) == (False, [])
    assert limits.wrong_names == ["MTDATA_TRADE_MAX_LOTS is no setting of mtdata, so it has no effect. docs/ENV_VARS.md lists the limits."]


@pytest.mark.parametrize("name, known", [
    ("MTDATA_TRADE_MAX_RISK_PCT", "MAX_RISK_PCT_OF_EQUITY"), ("MTDATA_TRADE_REQUIRE_STOP_LOSS", "SAFETY_REQUIRE_STOP_LOSS"),
    ("MTDATA_TRADE_MAX-VOLUME", "MAX_VOLUME"), ("MTDATA_TRADING_MAX_VOLUME", "MAX_VOLUME"), ("MTDATA_TRADING_ENABLE", "MTDATA_TRADING_ENABLED"),
    ("MTDATA_ORDER_MAGC", "MTDATA_ORDER_MAGIC"),
])
def test_a_name_with_a_typing_error_is_told_the_right_one(settings, name, known):
    settings(**{name: "0"})
    (said,) = read_trade_limits().wrong_names
    assert said.endswith(f"Did you mean {known if known.startswith('MTDATA') else f'MTDATA_TRADE_{known}'}?")


def test_a_wrong_name_has_no_effect(settings):
    """Both counted, while the warning said that they do not."""
    settings(ORDER_MAGIC="77", TRADING_ENABLED="0")
    limits = read_trade_limits()
    assert (limits.order_magic, limits.trading_enabled) == (234000, True)
    assert [said.split()[0] for said in limits.wrong_names] == ["MTDATA_TRADE_ORDER_MAGIC", "MTDATA_TRADE_TRADING_ENABLED"]


@pytest.mark.parametrize("old, new, counts", [("2", None, 2.0), ("2", "0.5", 0.5), ("0.5", "2", 0.5), ("0", "2", 0.0), ("", "2", 2.0)])
def test_the_old_name_of_the_volume_limit_still_counts(settings, old, new, counts):
    """MTDATA_TRADE_SAFETY_MAX_VOLUME was a second limit for the same thing. Dropping it must not lift anybody's limit."""
    settings(SAFETY_MAX_VOLUME=old, **({} if new is None else {"MAX_VOLUME": new}))
    limits = read_trade_limits()
    assert (limits.max_volume, limits.rules) == (counts, ["max_volume"])
    assert limits.wrong_names == [
        "MTDATA_TRADE_SAFETY_MAX_VOLUME is now called MTDATA_TRADE_MAX_VOLUME. It still counts, but please rename it.",
    ][:bool(old)]


@pytest.mark.parametrize("value", ["1", "0", "maybe"])
def test_the_switch_that_changed_nothing_is_gone(settings, value):
    settings(GUARDRAILS_ENABLED=value)
    assert not read_trade_limits().is_enabled()
    settings(MAX_VOLUME="1")
    limits = read_trade_limits()
    assert limits.rules == ["max_volume"]
    assert "MTDATA_TRADE_GUARDRAILS_ENABLED has no effect: each limit counts as soon as it is set." in limits.wrong_names[0]


def test_the_files_to_copy_from_offer_only_settings_that_count():
    """server.json still recommended MTDATA_TRADE_GUARDRAILS_ENABLED. The guide has to list all, because warnings name it."""
    def names(file, pattern):
        text = (Path(__file__).parents[2] / file).read_text(encoding="utf-8")
        return set(re.findall(pattern.replace("NAME", r"(MTDATA_(?:TRAD|ORDER)\w*)"), text, re.M))

    current = ORDER_SETTINGS - {"MTDATA_TRADE_SAFETY_MAX_VOLUME"}
    assert names("docs/ENV_VARS.md", r"^\| `NAME`") == current
    for file, pattern in [
        ("server.json", '"name": "NAME"'), (".env.example", "^# NAME="), ("docs/ENV_VARS.md", "^NAME="), ("docs/SETUP.md", "^NAME="),
    ]:
        assert names(file, pattern) and names(file, pattern) <= current


@pytest.mark.parametrize("name", ["max_volume", "safety_max_deviation", "max_floating_loss", "max_risk_pct_of_equity"])
def test_zero_is_a_limit(name):
    limits = TradeLimits(**{name: 0})
    assert (limits.rules, limits.is_enabled()) == ([name], True)


def test_limits_do_not_change_while_an_order_is_checked():
    with pytest.raises(ValidationError):
        TradeLimits(max_volume=1).max_volume = 2
    with pytest.raises(AttributeError):
        TradeGuardrailsRuntimeConfig().max_volume = 2
