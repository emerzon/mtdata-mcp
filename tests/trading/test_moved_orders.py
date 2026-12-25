"""A waiting order that gets another price, limit or end counts like a new one: it can be filled with the next quote."""

from types import SimpleNamespace

import pytest

from tests.trading._broker import close, modify, place, preview

ORDER = {"order_type": "BUY_LIMIT", "price": 1.05, "stop_loss": 1.045, "volume": 1.0}
TO_THE_MARKET = {"price": 1.1001, "stop_loss": 1.0951}  # The distance to the stop stays.


@pytest.fixture
def beyond(broker, limits, monkeypatch):
    """Set limits while an order waits. LOSS is an open loss of the account, and SWITCH the one for trading."""
    def _set(LOSS="0", SWITCH="1", **settings):
        monkeypatch.setenv("MTDATA_TRADING_ENABLED", SWITCH)
        monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: SimpleNamespace(
            **{**vars(info()), "profit": -float(LOSS)},
        ))
        limits(**settings)
    return _set


BEYOND = [
    ({"SWITCH": "0"}, "trading_disabled"), ({"BLOCKED_SYMBOLS": "EURUSD"}, "symbol_policy"),
    ({"ALLOWED_SYMBOLS": "GBPUSD"}, "symbol_policy"), ({"SAFETY_REDUCE_ONLY": "1"}, "safety_policy"),
    ({"MAX_FLOATING_LOSS": "50", "LOSS": "100"}, "account_risk"), ({"MIN_MARGIN_LEVEL_PCT": "1000"}, "account_risk"),
    ({"MAX_TOTAL_EXPOSURE_LOTS": "0.5"}, "account_risk"), ({"MAX_RISK_PCT_OF_EQUITY": "1"}, "wallet_risk"),
]


@pytest.mark.parametrize("setting, rule", BEYOND)
def test_an_order_is_not_brought_to_the_market_if_a_new_one_would_be_refused(broker, beyond, setting, rule):
    """With trading switched off, a waiting order got the present price, and the next quote opened a position."""
    ticket = place(**ORDER)["ticket"]
    beyond(**setting)
    broker.sent.clear()
    assert preview(volume=1.0, stop_loss=1.0951)["guardrail_rule"] == rule
    for dry_run in (True, False):
        answer = modify(ticket, **TO_THE_MARKET, dry_run=dry_run)
        assert (answer["success"], answer["guardrail_rule"]) == (False, rule), answer
        assert f"trade_close --ticket {ticket} --target pending" in answer["remediation"]
    assert not broker.sent


@pytest.mark.parametrize("setting, _rule", BEYOND)
def test_a_closer_stop_a_target_and_a_cancel_always_work(broker, beyond, setting, _rule):
    ticket = place(**ORDER)["ticket"]
    beyond(**setting)
    assert modify(ticket, stop_loss=1.047)["success"] is modify(ticket, take_profit=1.12)["success"] is True
    assert (broker.orders[0].sl, broker.orders[0].tp) == (1.047, 1.12)
    assert close(ticket=ticket, target="pending")["success"] is True and not broker.orders


@pytest.mark.parametrize("change", [{"price": 1.112}, {"stop_limit_price": 1.104}, {"expiration": "2026-12-24 12:00"}])
def test_the_trigger_the_limit_and_the_end_count_as_well(beyond, change):
    ticket = place(order_type="BUY_STOP_LIMIT", price=1.11, stop_limit_price=1.105, stop_loss=1.1, expiration="1 day")["ticket"]
    beyond(SWITCH="0")
    assert modify(ticket, **change)["guardrail_rule"] == "trading_disabled"


@pytest.mark.parametrize("setting", [
    {"SAFETY_REQUIRE_STOP_LOSS": "1"}, {"MAX_RISK_PCT_OF_EQUITY": "50"}, {"MAX_TOTAL_EXPOSURE_LOTS": "0.5"},
])
def test_an_order_without_a_stop_is_not_moved_where_a_new_one_would_be_refused(broker, beyond, setting):
    ticket = place(**{**ORDER, "stop_loss": None}, require_stop_loss=False)["ticket"]
    beyond(**setting)
    assert modify(ticket, price=1.1001)["guardrail_blocked"] is True
    assert modify(ticket, take_profit=1.12)["success"] is True  # That brings no fill closer.


@pytest.mark.parametrize("setting, accepted", [
    ({"MAX_RISK_PCT_OF_EQUITY": "1"}, True), ({"MAX_TOTAL_EXPOSURE_LOTS": "0.5"}, True),
    ({"MAX_FLOATING_LOSS": "50", "LOSS": "100"}, False),
])
def test_a_change_that_lowers_the_risk_is_not_held_to_the_limits_on_risk_and_lots(beyond, setting, accepted):
    """An account that is beyond a limit gets closer to it that way."""
    ticket = place(**ORDER)["ticket"]
    beyond(**setting)
    answer = modify(ticket, price=1.047)
    assert (answer["success"], answer.get("stop_change")) == (accepted, "tightened" if accepted else None)
