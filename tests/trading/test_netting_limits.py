"""Limits on netting accounts, where all orders for a symbol go into one position."""

from types import SimpleNamespace

import pytest

from tests.trading._broker import BUY, SELL, Broker, codes, modify, place, preview


@pytest.fixture
def netting(monkeypatch):
    return Broker(netting=True).add().install(monkeypatch)


@pytest.fixture
def losing(monkeypatch):
    """The account has an open loss of 900."""
    def _set(broker):
        monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: SimpleNamespace(
            **{**vars(info()), "profit": -900.0},
        ))
    return _set


BEYOND = [
    {"MAX_TOTAL_EXPOSURE_LOTS": "1.0"}, {"MIN_MARGIN_LEVEL_PCT": "1000"}, {"MAX_FLOATING_LOSS": "500"},
    {"MAX_RISK_PCT_OF_EQUITY": "10"}, {"SAFETY_REQUIRE_STOP_LOSS": "1"},
]


@pytest.mark.parametrize("setting", BEYOND)
@pytest.mark.parametrize("stop", [1.085, 0.0])
def test_an_order_that_only_reduces_is_never_stopped_by_the_risk_of_the_account(netting, limits, losing, setting, stop):
    """With the account beyond a limit, trade_place also refused the orders that bring it back."""
    netting.open(BUY, 2.0, sl=stop)
    losing(netting)
    limits(**setting)
    for answer in (preview(order_type="SELL", volume=0.5), place(order_type="SELL", volume=0.5)):
        assert answer["success"] is True and answer["position_effect"] == "reduces", answer
    assert netting.book[0][:2] == ("BUY", 1.5)


@pytest.mark.parametrize("setting", BEYOND[:4])
@pytest.mark.parametrize("order", [
    {"volume": 0.5}, {"order_type": "SELL", "volume": 4.5, "stop_loss": 1.13},
    {"order_type": "SELL_LIMIT", "price": 1.101, "volume": 2.0, "stop_loss": 1.13},
])
def test_all_other_orders_are_checked(netting, limits, losing, setting, order):
    netting.open(BUY, 2.0, sl=1.085)
    losing(netting)
    limits(**setting)
    for answer in (preview(**order), place(**order)):
        assert answer["success"] is False and answer["guardrail_rule"] in ("account_risk", "wallet_risk"), answer
    assert not netting.sent


@pytest.mark.parametrize("setting, rule", [
    ({"MAX_VOLUME": "0.1"}, "symbol_policy"), ({"BLOCKED_SYMBOLS": "EURUSD"}, "symbol_policy"),
    ({"SAFETY_MAX_VOLUME": "0.1"}, "symbol_policy"),
])
def test_rules_for_symbols_and_volumes_count_for_every_order(netting, limits, setting, rule):
    netting.open(BUY, 2.0, sl=1.085)
    limits(**setting)
    assert preview(order_type="SELL", volume=0.5)["guardrail_rule"] == rule


def test_on_a_hedging_account_an_opposite_order_opens_a_position(broker, limits):
    broker.open(BUY, 2.0, sl=1.085)
    limits(MAX_RISK_PCT_OF_EQUITY="33")  # The position can lose 30%, and the order 5%.
    assert preview(order_type="SELL", volume=0.5, stop_loss=1.11)["guardrail_rule"] == "wallet_risk"


@pytest.mark.parametrize("limit, accepted", [("54", False), ("56", True)])
def test_a_pending_order_that_adds_moves_the_stop_of_the_whole_position(netting, limits, limit, accepted):
    """0.1 lots with a stop 500 pips away passed a limit of 10%, although 1.1 lots lose 5,500 at that stop."""
    netting.open(BUY, 1.0, sl=1.099)
    limits(MAX_RISK_PCT_OF_EQUITY=limit)
    order = {"order_type": "BUY_LIMIT", "price": 1.0999, "volume": 0.1, "stop_loss": 1.05}
    for answer in (preview(**order), place(**order)):
        assert answer["success"] is accepted, answer
        assert accepted or "would lose 54.99% of the equity" in answer["error"]


def test_a_pending_order_with_a_closer_stop_does_not_lower_the_risk_before_it_is_filled(netting, limits):
    """Its own risk comes on top, as for the order after it."""
    netting.open(BUY, 1.0, sl=1.05)  # 50% at risk
    limits(MAX_RISK_PCT_OF_EQUITY="49")
    order = {"order_type": "BUY_LIMIT", "price": 1.0999, "volume": 0.1, "stop_loss": 1.0989}
    assert "would lose 50.10% of the equity" in preview(**order)["error"]


@pytest.mark.parametrize("waits_first", [True, False])
def test_a_waiting_order_goes_on_counting_with_all_lots_that_get_its_stop(netting, limits, waits_first):
    """Once it waited, it counted only with its own lots. So 17.9% were at risk with a limit of 12%, or the last order was
    refused, depending on which one came first."""
    netting.add("GBPUSD", price=1.3)
    netting.open(BUY, 1.0, 1.1, sl=1.099)
    limits(MAX_RISK_PCT_OF_EQUITY="12")
    calls = [
        lambda: place(order_type="BUY_LIMIT", price=1.0995, volume=0.1, stop_loss=1.09),  # 1.1 lots at this stop
        lambda: place("GBPUSD", 1.0, "BUY_LIMIT", price=1.295, stop_loss=1.288),  # 7%
    ]
    first, last = calls if waits_first else calls[::-1]
    assert first()["success"] is True
    assert "would lose 17.95% of the equity" in last()["error"]


def test_everything_on_one_side_counts_at_the_stop_that_a_waiting_order_brings(netting, limits):
    """It is the stop of what is added to the position, too, and of the orders that are filled before it."""
    held = netting.open(BUY, 0.1, 1.1, sl=1.099)
    assert place(order_type="BUY_LIMIT", price=1.09, volume=0.1, stop_loss=1.05)["success"] is True  # 0.2 lots: 9%
    limits(MAX_RISK_PCT_OF_EQUITY="10")
    assert "would lose 59.10% of the equity" in place(volume=1.0)["error"]  # not 10.01%, with the stop of the position
    nearer = {"order_type": "BUY_LIMIT", "price": 1.0995, "volume": 1.0, "stop_loss": 1.0985}
    assert "would lose 58.50% of the equity" in place(**nearer)["error"]
    assert modify(held, stop_loss=1.098)["success"] is True  # That makes no difference as long as the order waits.
    assert place(volume=0.01)["success"] is True


@pytest.mark.parametrize("setting, words", [
    ({"MAX_RISK_PCT_OF_EQUITY": "35"}, "would lose 40.00% of the equity"), ({"MAX_TOTAL_EXPOSURE_LOTS": "2.0"}, None),
])
def test_a_pending_order_against_a_position_counts_as_if_the_position_were_gone(netting, limits, setting, words):
    """If the position is closed first, for example at its stop, the order opens a new one."""
    netting.open(BUY, 2.0, sl=1.095)
    limits(**setting)
    order = {"order_type": "SELL_LIMIT", "price": 1.11, "volume": 2.0, "stop_loss": 1.13}
    for answer in (preview(**order), place(**order)):
        assert answer["success"] is (words is None), answer
        assert words is None or words in answer["error"]


def test_the_lots_of_a_pending_order_that_is_larger_than_the_position_count(netting, limits):
    netting.open(BUY, 2.0, sl=1.095)
    limits(MAX_TOTAL_EXPOSURE_LOTS="2.4")
    order = {"order_type": "SELL_LIMIT", "price": 1.11, "volume": 2.5, "stop_loss": 1.12}
    assert "would have 2.5 lots together" in preview(**order)["error"]


def test_the_margin_of_a_pending_order_that_is_larger_than_the_position_counts(netting, limits):
    netting.open(BUY, 2.0, sl=1.095)
    limits(MIN_MARGIN_LEVEL_PCT="200")
    order = {"order_type": "SELL_LIMIT", "price": 1.11, "stop_loss": 1.12}
    assert preview(volume=4.4, **order)["preview_ok"] is True
    assert preview(volume=2.0, **order)["preview_ok"] is True
    assert "the margin level is 180.2%" in preview(volume=5.0, **order)["error"]


def test_a_pending_order_that_turns_the_position_round_needs_margin_for_the_rest_only(monkeypatch, limits):
    """It was refused as if the position were gone, 'needs 3,315.00 of margin'. The broker takes it, and if the position
    is really gone by then, the broker refuses the fill. Only the user's own limit counts that case."""
    broker = Broker(netting=True, equity=3_000.0).add().install(monkeypatch)
    broker.open(BUY, 1.0, sl=1.095)
    order = {"order_type": "SELL_LIMIT", "price": 1.105, "volume": 3.0, "stop_loss": 1.107}
    answer = preview(**order)
    assert (answer["preview_ok"], answer["margin_required"]) == (True, 2210.0)
    assert place(**order)["success"] is True
    assert "At most 3.71 lots fit the free margin" in place(**{**order, "volume": 4.0})["remediation"]
    limits(MIN_MARGIN_LEVEL_PCT="100")  # Without the position, 3 lots need more than there is.
    assert "the margin level is 90.5%" in place(**order)["error"]


@pytest.mark.parametrize("side, away", [("SELL", 1), ("BUY", -1)])
def test_reduce_only_counts_the_orders_that_wait_already(netting, limits, side, away):
    """Any number of them passed, each as large as the position. Filled together, they turn it round."""
    netting.open(SELL if side == "BUY" else BUY, 1.0)
    limits(SAFETY_REDUCE_ONLY="1")
    order = {"order_type": f"{side}_LIMIT", "require_stop_loss": False}
    first = place(price=1.1 + away * 0.01, volume=0.6, **order)
    assert first["success"] is True, first
    for answer in (preview(price=1.1 + away * 0.02, volume=0.5, **order), place(price=1.1 + away * 0.02, volume=0.5, **order)):
        assert answer["guardrail_rule"] == "safety_policy"
        assert "The position has 1 lot, and orders for 0.6 lots are waiting to reduce it already." in answer["error"]
    assert place(price=1.1 + away * 0.02, volume=0.4, **order)["success"] is True
    assert modify(first["order"], price=1.1 + away * 0.015)["success"] is True


def test_reduce_only_lets_the_position_be_closed_at_once_and_warns_of_waiting_orders(netting, limits):
    netting.open(BUY, 1.0)
    limits(SAFETY_REDUCE_ONLY="1")
    place(order_type="SELL_LIMIT", price=1.11, volume=0.6, require_stop_loss=False)
    assert "waiting_orders_exceed_position" not in codes(place(order_type="SELL", volume=0.4))
    for answer in (preview(order_type="SELL", volume=0.5), place(order_type="SELL", volume=0.5)):
        assert answer["success"] is True
        (said,) = [row["message"] for row in answer["warnings"] if row["code"] == "waiting_orders_exceed_position"]
        assert "0.6 lots" in said and "0.1 lots" in said


def test_reduce_only_needs_the_waiting_orders(netting, limits, monkeypatch):
    netting.open(BUY, 1.0)
    limits(SAFETY_REDUCE_ONLY="1")
    monkeypatch.setattr(netting, "orders_get", lambda **_filters: None)
    answer = place(order_type="SELL_LIMIT", price=1.11, volume=0.6, require_stop_loss=False)
    assert answer["error_code"] == "orders_snapshot_unavailable" and not netting.sent
