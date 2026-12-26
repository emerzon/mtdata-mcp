"""Orders on netting accounts, where a symbol has one position with one stop and one target.

MetaTrader gives such a position the levels of the latest order, and takes them away if that order has none.
"""

import pytest

from tests.trading._broker import BUY, SELL, Broker, codes, place, preview

HELD = ("BUY", 0.5, 1.095, 1.11)


@pytest.fixture
def broker(monkeypatch):
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 0.5, sl=1.095, tp=1.11)
    return broker


def test_an_order_that_adds_to_a_position_keeps_its_levels(broker):
    """The order went out without levels, so the whole position lost its stop, and nobody was told."""
    shown = preview()
    assert (shown["preview_ok"], shown["position_effect"]) == (True, "increases")
    assert (shown["stop_loss"], shown["take_profit"]) == (1.095, 1.11)
    answer = place()
    assert (broker.sent[0]["sl"], broker.sent[0]["tp"]) == (1.095, 1.11)
    assert broker.book == [("BUY", 0.6, 1.095, 1.11)]
    assert (answer["success"], answer["protection_status"], answer["position_volume"]) == (True, "protected", 0.6)
    for told in (shown, answer):
        assert "position_levels_kept" in codes(told)


def test_own_levels_for_a_part_of_a_position_are_refused(broker):
    """The preview said yes and the live order no."""
    for answer in (preview(stop_loss=1.09, take_profit=1.12), place(stop_loss=1.09, take_profit=1.12)):
        assert answer["error_code"] == "netting_position_protection_conflict"
        assert "Leave stop_loss and take_profit out" in answer["remediation"]
        assert "trade_modify --ticket 1001" in answer["remediation"]
    assert broker.book == [HELD]


def test_a_position_without_a_stop_gets_one_before_it_grows(broker):
    broker._change(1001, sl=0.0)
    for answer in (preview(), place()):
        assert answer["error_code"] == "position_without_stop_loss"
        assert "trade_modify --ticket 1001 --stop-loss" in answer["remediation"]
    for answer in (preview(require_stop_loss=False), place(require_stop_loss=False)):
        assert answer["success"] is True and "no_stop_loss" in codes(answer)
    assert broker.book == [("BUY", 0.6, 0.0, 1.11)]


@pytest.mark.parametrize("levels, code, nearest", [
    ({"sl": 1.0995, "tp": 1.11}, "invalid_stop_loss", "1.099"), ({"sl": 1.09, "tp": 1.1005}, "invalid_take_profit", "1.101"),
])
def test_levels_of_the_position_that_are_too_close_by_now_stop_the_order(monkeypatch, levels, code, nearest):
    """The order takes them over, so the broker refused it, although the preview had said yes."""
    broker = Broker(netting=True).add(trade_stops_level=100).install(monkeypatch)
    broker.open(BUY, 0.5, **levels)
    for answer in (preview(), place()):
        assert (answer["success"], answer["error_code"]) == (False, code)
        assert f"The nearest price is {nearest}." in answer["error"] and "Move it first with trade_modify" in answer["remediation"]
    assert not broker.sent


@pytest.mark.parametrize("volume, left", [(0.2, [("BUY", 0.3, 1.095, 1.11)]), (0.5, [])])
def test_an_order_that_only_reduces_needs_no_stop(broker, volume, left):
    shown, answer = preview(order_type="SELL", volume=volume), place(order_type="SELL", volume=volume)
    assert (shown["preview_ok"], answer["success"], answer["position_effect"]) == (True, True, "reduces")
    assert broker.book == left and "margin_required" not in shown


def test_a_used_up_margin_does_not_stop_an_order_that_reduces(monkeypatch):
    broker = Broker(netting=True, equity=600.0).add().install(monkeypatch)
    broker.open(BUY, 0.5, sl=1.095)
    for answer in (preview(order_type="SELL", volume=0.5), place(order_type="SELL", volume=0.5)):
        assert answer["success"] is True, answer
    assert not broker.book
    broker.open(BUY, 0.5, sl=1.095)
    assert place()["error_code"] == "trade_blocked_account_state"


def test_a_position_that_turns_round_needs_levels_of_its_own(broker):
    turn = {"order_type": "SELL", "volume": 0.8}
    assert place(**turn)["error_code"] == preview(**turn)["error_code"] == "missing_stop_loss"
    answer = place(**turn, stop_loss=1.105, take_profit=1.09)
    assert (answer["success"], answer["protection_status"], answer["position_volume"]) == (True, "protected", 0.3)
    assert broker.book == [("SELL", 0.3, 1.105, 1.09)] and len(broker.sent) == 1


@pytest.mark.parametrize("volume, level", [(8, 303.0), (10, 181.8), (14.5, None)])
def test_the_margin_of_the_old_position_counts_for_the_new_one(monkeypatch, volume, level):
    """5 lots long into 5 lots short was refused, and 3 lots short were called a danger for the account."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 5.0, sl=1.09)
    order = {"order_type": "SELL", "volume": volume, "stop_loss": 1.101, "take_profit": 1.09}
    shown, answer = preview(**order), place(**order)
    assert shown["preview_ok"] is answer["success"] is (level is not None), answer
    if level:
        assert shown["margin_level_after_pct"] == round(broker.account_info().margin_level, 1) == level
        assert not any(code.startswith("margin_") for code in codes(shown))
    else:
        assert "only 10,000.00 is free once the old position is closed" in answer["error"]
        assert "At most 14.09 lots fit the free margin" in answer["remediation"]


def test_a_position_can_turn_round_without_a_stop_if_that_is_wanted(broker):
    answer = place(order_type="SELL", volume=0.8, require_stop_loss=False)
    assert answer["success"] is True and "no_stop_loss" in codes(answer)
    assert broker.book == [("SELL", 0.3, 0.0, 0.0)]


@pytest.mark.parametrize("levels, words", [
    ({"stop_loss": 1.1, "take_profit": 1.13}, "the whole position gets the stop loss 1.1 and target 1.13 of this order"),
    ({"require_stop_loss": False}, "the position loses them, because this order has none"),
])
def test_a_pending_order_says_what_its_fill_does_to_the_position(broker, levels, words):
    order = {"order_type": "BUY_STOP", "price": 1.12, **levels}
    for answer in (preview(**order), place(**order)):
        (warning,) = [row["message"] for row in answer["warnings"] if row["code"] == "position_levels_replaced"]
        assert "stop loss 1.095 and target 1.11" in warning and words in warning


def test_a_pending_order_that_reduces_leaves_the_levels_alone(broker):
    answer = preview(order_type="SELL_LIMIT", price=1.105, volume=0.2, stop_loss=1.12)
    assert "position_levels_replaced" not in codes(answer)


def test_levels_that_get_lost_are_set_again(broker):
    broker.takes_levels = False
    assert place()["protection_status"] == "protected"
    assert broker.book == [("BUY", 0.6, 1.095, 1.11)] and len(broker.sent) == 2


def test_a_position_is_not_closed_because_an_addition_cost_its_stop(broker):
    broker.takes_levels = False
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS]
    answer = place()
    assert (answer["success"], answer["error_code"]) == (False, "position_levels_lost")
    assert "trade_modify --ticket 1001 --stop-loss 1.095 --take-profit 1.11" in answer["remediation"]
    assert broker.book == [("BUY", 0.6, 0.0, 0.0)]


def test_a_position_that_turned_round_without_its_stop_is_closed_as_a_whole(broker):
    broker.takes_levels = False
    broker.replies = [broker.execute, broker.TRADE_RETCODE_INVALID_STOPS]
    answer = place(order_type="SELL", volume=0.8, stop_loss=1.105)
    assert answer["protection_status"] == "auto_closed_after_sl_tp_fail" and not broker.book


def test_what_others_add_to_a_position_without_its_stop_stays_open(monkeypatch):
    """mtdata closed its own lots, but said that it could not, and advised to close the position, so also those of others."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.takes_levels = False

    def refuse_after_another_order(request):
        broker.execute({**broker.sent[0], "volume": 0.2, "magic": 5, "comment": "other"})
        return broker.reply(broker.TRADE_RETCODE_INVALID_STOPS, request)

    broker.replies = [broker.execute, refuse_after_another_order]
    answer = place(stop_loss=1.095)
    assert broker.book == [("BUY", 0.2, 0.0, 0.0)] and "remediation" not in answer
    assert (answer["success"], answer["protection_status"]) == (False, "auto_closed_after_sl_tp_fail")
    assert "so mtdata closed the 0.1 lots of the order again at 1.1" in answer["error"]
    assert answer["error"].endswith("The 0.2 lots that somebody else has added stay open.")


def meanwhile(broker, volume, **changes):
    """Another program trades the symbol at the same moment."""
    def reply(request):
        done = broker.execute(request)
        broker.positions = [row._replace(volume=volume, **changes) for row in broker.positions]
        return done
    return reply


def test_another_program_that_trades_the_symbol_too_raises_no_false_alarm(broker):
    """The answer said that the position had lost its stop, only because its volume was not the expected one."""
    broker.replies = [meanwhile(broker, 0.8)]
    answer = place()
    assert (answer["success"], answer["protection_status"], answer["position_volume"]) == (True, "protected", 0.8), answer
    assert "position_volume_differs" in codes(answer) and len(broker.sent) == 1


def test_a_position_that_others_have_changed_gets_its_stop_but_is_never_closed(monkeypatch):
    for second, sent, stop in ((None, 2, 1.095), ("INVALID_STOPS", 2, 0.0)):
        broker = Broker(netting=True).add().install(monkeypatch)
        broker.replies = [meanwhile(broker, 0.3, sl=0.0, tp=0.0)]
        if second:
            broker.replies.append(getattr(broker, f"TRADE_RETCODE_{second}"))
        answer = place(stop_loss=1.095)
        assert broker.book == [("BUY", 0.3, stop, 0.0)] and len(broker.sent) == sent
        assert answer["success"] is (second is None)
    assert "trade_modify --ticket 1001 --stop-loss 1.095" in answer["remediation"]
    assert "not certain which volume belongs to this order" in answer["error"]


def requoted_while(broker, change):
    def reply(_request):
        change()
        return broker.TRADE_RETCODE_REQUOTE
    return reply


def test_after_a_requote_the_order_takes_over_the_stop_as_it_is_now(broker):
    """Another program had moved the stop in the meantime, and the second request set it back."""
    broker.replies = [requoted_while(broker, lambda: broker._change(1001, sl=1.098))]
    assert place()["protection_status"] == "protected"
    assert [request["sl"] for request in broker.sent] == [1.095, 1.098] and broker.book == [("BUY", 0.6, 1.098, 1.11)]


@pytest.mark.parametrize("requoted", [False, True])
@pytest.mark.parametrize("change, book", [
    ({"sl": 1.098}, ("BUY", 0.6, 1.098, 1.11)), ({"tp": 0.0}, ("BUY", 0.6, 1.095, 0.0)),
    ({"volume": 0.3}, ("BUY", 0.4, 1.095, 1.11)),
])
def test_what_others_change_while_an_addition_is_checked_stays(broker, monkeypatch, change, book, requoted):
    """The order put the old stop back, for the larger position. The answer said protected, and named the old one."""
    others_change_it_during_the_check(broker, monkeypatch, [change])
    broker.replies = [broker.TRADE_RETCODE_REQUOTE] if requoted else []
    answer = place()
    assert answer["protection_status"] == "protected" and broker.book == [book], answer
    assert (answer["stop_loss"], answer["position_volume"]) == (book[2], book[1]) and len(broker.sent) == 1 + requoted


def test_a_position_that_keeps_changing_is_not_enlarged(broker, monkeypatch):
    others_change_it_during_the_check(broker, monkeypatch, [{"sl": 1.09 + step / 1000} for step in range(1, 9)])
    answer = place()
    assert (answer["error_code"], answer["retryable"]) == ("position_changed", True) and not broker.sent


def test_a_stop_that_is_removed_while_an_addition_is_checked_stops_the_order(broker, monkeypatch):
    """The order brought it back."""
    others_change_it_during_the_check(broker, monkeypatch, [{"sl": 0.0}])
    assert place()["error_code"] == "position_without_stop_loss" and not broker.sent


def others_change_it_during_the_check(broker, monkeypatch, changes):
    """Another program changes the position between mtdata's first look at it and the request."""
    changes, check = iter(changes), broker.order_check

    def order_check(request):
        broker._change(1001, **next(changes, {}))
        return check(request)

    monkeypatch.setattr(broker, "order_check", order_check)


def test_an_order_that_closes_a_position_opens_none_if_it_is_gone_after_a_requote(broker):
    broker.replies = [requoted_while(broker, lambda: broker.hit_stop(1001))]
    answer = place(order_type="SELL", volume=0.5, require_stop_loss=False)
    assert (answer["success"], answer["error_code"], answer["order_accepted"]) == (False, "position_changed", False)
    assert not broker.book and len(broker.sent) == 1


@pytest.mark.parametrize("lag", [0.0, 0.5])
@pytest.mark.parametrize("waiting, left", [(0.1, 0.0), (0.3, 0.2)])
def test_an_order_that_closes_what_another_one_has_just_opened_is_no_alarm(monkeypatch, waiting, left, lag):
    """The answer said that a position without its stop may be open, 4.6 s after the order had closed the other one."""
    broker = Broker(netting=True).add().install(monkeypatch)
    ticket, broker.lag = place(order_type="BUY_LIMIT", volume=waiting, price=1.09, stop_loss=1.08)["order"], lag
    broker.meanwhile(lambda: broker.fill(ticket))
    start, answer = broker.now, place(order_type="SELL", stop_loss=1.105, take_profit=1.07)
    assert (answer["success"], answer["position_effect"], answer["position_volume"]) == (True, "reduces", left)
    assert [row[:2] for row in broker.book] == ([("BUY", left)] if left else []) and lag <= broker.now - start <= 1.5 * lag
    (warning,) = [row["message"] for row in answer["warnings"] if row["code"] == "reduced_instead_of_opened"]
    assert "took 0.1 lots from it" in warning and ("0.2 lots are left of it" if left else "Nothing is open now") in warning


@pytest.mark.parametrize("lag", [0.0, 0.5])
@pytest.mark.parametrize("others, volume", [(0.5, 0.2), (0.4, 0.1)])
def test_an_order_that_finds_too_little_to_reduce_names_the_position_that_it_has_opened(broker, others, volume, lag):
    """The answer was success with 0.3 lots left, while a new position without a stop was open.

    If the terminal showed that a moment later, the answer was still success, and that nothing is open.
    """
    broker.lag = lag
    broker.meanwhile(lambda: broker.execute({
        "action": broker.TRADE_ACTION_DEAL, "symbol": "EURUSD", "volume": others, "type": SELL, "type_filling": 1, "position": 1001,
    }))
    answer = place(order_type="SELL", volume=0.2)
    ((ticket, held),) = [(row.ticket, row.volume) for row in broker.positions]
    assert held == volume and (answer["success"], answer["error_code"]) == (False, "opened_instead_of_reduced")
    assert (answer["position_ticket"], answer["position_volume"], answer["position_effect"]) == (ticket, volume, "opens")
    assert f"SELL {volume} lots (ticket {ticket}), without a stop loss" in answer["error"]
    assert f"trade_close --ticket {ticket}" in answer["remediation"]


def test_a_position_that_is_stopped_out_right_after_an_addition_has_not_lost_its_stop(broker):
    """The answer said so after 4.6 s, and advised to set the stop of a position that was gone."""
    broker.on_send = lambda _request: broker.hit_stop(1001)
    answer = place()
    assert (answer["success"], answer["protection_status"]) == (True, "position_closed_already")
    assert (answer["exit"]["reason"], answer["position_volume"]) == ("its stop loss", 0.0) and not broker.book


def test_a_partial_fill_names_the_position_as_it_is_now(broker):
    broker.replies = [lambda request: broker.execute(request, volume=0.04, retcode=broker.TRADE_RETCODE_DONE_PARTIAL)]
    answer = place()
    assert answer["protection_status"] == "protected" and "The position now has 0.54 lots" in answer["error"]


def test_a_short_position_works_the_same_way(monkeypatch):
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(SELL, 0.5, sl=1.105, tp=1.09)
    assert place(order_type="SELL")["position_volume"] == 0.6
    assert place(order_type="BUY", volume=0.6)["position_effect"] == "reduces" and not broker.book
