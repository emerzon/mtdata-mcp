from time import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import (
    comments,
    common,
    execution,
    orders,
    prepare,
    safety,
    validation,
)
from mtdata.core.trading.idempotency import SQLiteIdempotencyStore
from mtdata.core.trading.requests import TradeCloseRequest, TradePlaceRequest
from mtdata.core.trading.use_cases.close import _run_trade_close_once, run_trade_close
from mtdata.core.trading.use_cases.place import run_trade_place


@pytest.mark.parametrize("code", [10009.1, "10009.000000000000000001", float("inf"), True, None])
def test_malformed_broker_response_cannot_confirm_execution(code):
    broker = SimpleNamespace(TRADE_RETCODE_DONE=10009)
    assert not validation._retcode_is_accepted(broker, code)
    assert validation._trade_execution_status(broker, code) == "rejected"
    assert common._retcode_name(broker, code) is None
    assert validation._safe_int_attr(SimpleNamespace(retcode=code), "retcode", -1) == -1


@pytest.mark.parametrize("code,expected", [("10008", "queued"), (10009, "complete"), (10010., "partial")])
def test_broker_response_classification_agrees_with_acceptance(code, expected):
    broker = SimpleNamespace()
    assert validation._retcode_is_accepted(broker, code)
    assert validation._trade_execution_status(broker, code) == expected


@pytest.mark.parametrize("code", [2.5, "2.000000000000000000001", float("inf"), True])
def test_invalid_pending_order_codes_do_not_establish_guardrail_direction(code):
    assert safety._resolve_pending_order_side(SimpleNamespace(type=code)) is None
    assert validation._pending_order_side(code) is None


@pytest.mark.parametrize("mask", [1.5, True, -1, float("inf"), 4, 2**32 + 1])
def test_invalid_or_passive_only_masks_do_not_promote_a_market_fill_policy(mask):
    broker = SimpleNamespace(SYMBOL_FILLING_RETURN=4, SYMBOL_FILLING_FOK=1)
    info = SimpleNamespace(filling_mode=mask)
    assert validation._candidate_fill_modes(broker, info) == [1, 0, 2]


def test_symbol_fok_flag_works_without_optional_adapter_constants():
    info = SimpleNamespace(filling_mode=1)
    assert validation._candidate_fill_modes(SimpleNamespace(), info) == [0, 1, 2]


@pytest.mark.parametrize("section,field", [
    ("account", "trade_allowed"), ("account", "trade_expert"), ("terminal", "connected"),
    ("terminal", "tradeapi_disabled"), ("terminal", "trade_allowed"),
])
@pytest.mark.parametrize("invalid", [None, 2, -1, .5, "true"])
def test_strict_preflight_requires_verified_binary_permissions(section, field, invalid):
    account = SimpleNamespace(trade_allowed=True, trade_expert=True)
    terminal = SimpleNamespace(connected=True, trade_allowed=True, tradeapi_disabled=False)
    setattr(account if section == "account" else terminal, field, invalid)
    result = common._build_trade_preflight(SimpleNamespace(), account, terminal)
    assert result["execution_ready_strict"] is False
    assert "could not be verified" in result["execution_blockers"][0]


@pytest.mark.parametrize("preflight,changes,reason", [
    ({}, {}, "execution_not_ready"),
    ({"execution_ready_strict": "false"}, {}, "execution_not_ready"),
    ({"execution_ready_strict": None, "execution_ready": True}, {}, "execution_not_ready"),
    ({"execution_ready_strict": True, "execution_blockers": ["offline"]}, {}, "execution_not_ready"),
    ({"execution_ready_strict": True}, {"trade_allowed": 2}, "account_trading_unverified"),
    ({"execution_ready_strict": True}, {"margin_free": True}, "margin_state_unverified"),
    ({"execution_ready_strict": True}, {"margin": None}, "margin_state_unverified"),
])
def test_an_account_that_may_not_trade_for_certain_blocks_an_order(preflight, changes, reason):
    account = SimpleNamespace(**{"trade_allowed": True, "equity": 100., "margin": 0., "margin_free": 100., **changes})
    broker = SimpleNamespace(
        account_info=Mock(return_value=account), build_trade_preflight=Mock(return_value=preflight),
    )
    _account, state, refusal = prepare._assess_order_account_state(broker)
    assert reason in refusal["blockers"] and state["new_exposure_allowed"] is False
    broker.build_trade_preflight.assert_called_once_with(account_info=account)
    broker.account_info.assert_called_once()


@pytest.mark.parametrize("code,message", [
    (10012, "Timeout"), (10012, "Invalid comment"), (10016, "Invalid stops"),
    (10013, "Invalid volume"), (10013, "Invalid price; comment accepted"),
    (10013.2, "Invalid comment"), (None, "Invalid comment"),
])
def test_sticky_comment_error_never_resubmits_an_unrelated_or_ambiguous_send(code, message):
    first = SimpleNamespace(retcode=code, comment=message)
    broker = SimpleNamespace(
        order_send=Mock(return_value=first), last_error=lambda: (1, 'Invalid "comment" argument'),
    )
    result, fallback, last_error = comments._send_order_with_comment_fallback(broker, {"comment": "close"})
    assert result is first
    assert fallback is None
    assert last_error[1] == 'Invalid "comment" argument'
    broker.order_send.assert_called_once()


def _broker(**reply):
    response = SimpleNamespace(**{
        "retcode": 10009, "order": 23, "deal": 41, "price": 100., "volume": .1,
        "profit": 5., "comment": "Done", **reply,
    })
    return SimpleNamespace(
        TRADE_ACTION_DEAL=1, ORDER_TIME_GTC=0, order_send=Mock(return_value=response),
        symbol_info_tick=Mock(return_value=SimpleNamespace(bid=100., ask=101.)),
        last_error=lambda: (1, 'Invalid "comment" argument'), retcode_name=str,
        history_deals_get=Mock(return_value=[]),
    )


def _close(broker):
    return execution._execute_single_close(
        broker, SimpleNamespace(ticket=7, type=0, volume=.2, symbol="EURUSD", price_open=95.),
        requested_volume=.1, position_volume_before=.2, remaining_volume_estimate=.1,
        deviation=20, comment="test", fill_modes=[0, 1], require_live_quote=False,
    )


@pytest.mark.parametrize("first_code", [None, "10030", 10004])
@pytest.mark.parametrize("bid,ask", [(True, 101.), (102., 101.), (100., float("nan"))])
def test_close_checks_spread_before_each_send_even_when_age_is_optional(monkeypatch, first_code, bid, ask):
    broker = _broker(retcode=first_code)
    monkeypatch.setattr(execution._stdlib_time, "sleep", lambda _: None)
    valid = [SimpleNamespace(bid=100., ask=101.)] if first_code else []
    broker.symbol_info_tick.side_effect = [*valid, SimpleNamespace(bid=bid, ask=ask)]
    result = _close(broker)
    assert result["error_code"] == "invalid_market_quote"
    assert result["order_sent"] is bool(first_code)
    assert broker.order_send.call_count == len(valid)


def test_close_requote_budget_covers_all_fill_modes(monkeypatch):
    broker = _broker()
    monkeypatch.setattr(execution._stdlib_time, "sleep", lambda _: None)
    broker.order_send.side_effect = [SimpleNamespace(retcode=code) for code in (10004, 10004, 10030, 10020, 10020)]
    result = _close(broker)
    assert not result.get("ambiguous")
    assert [attempt["type_filling"] for attempt in result["attempts"]] == [0, 0, 0, 1, 1]
    assert broker.order_send.call_count == 5


@pytest.mark.parametrize("volume", [0., .1])
def test_queued_close_has_no_realized_fill_or_pnl(volume):
    broker = _broker(retcode=10008, volume=volume, profit=None)
    result = _close(broker)
    assert result["execution_status"] == "queued" and result["success"] is False
    assert result["filled_volume"] == 0. and result["remaining_volume"] == .1
    assert result["position_volume_remaining_estimate"] == .2
    assert result["close_price"] is result["pnl"] is result["pnl_price_delta"] is None
    assert not result.get("partial_fill")
    broker.history_deals_get.assert_not_called()


@pytest.mark.parametrize("volume", [None, True, 0., -.1, .2, float("inf"), float("nan")])
def test_invalid_fill_cannot_confirm_close(volume):
    broker = _broker(volume=volume)
    close = _close(broker)
    broker.history_deals_get.assert_not_called()
    assert close["position_volume_remaining_estimate"] is close["pnl"] is close["close_price"] is None
    assert close["success"] is False and close["ambiguous"] is True
    assert close["error_code"] == "fill_volume_unverified"
    assert close["filled_volume"] is close["remaining_volume"] is None


@pytest.mark.parametrize("invalid", [False, float("inf"), float("nan")])
def test_close_excludes_invalid_execution_prices_and_profits(invalid):
    result = _close(_broker(price=invalid, profit=invalid))
    assert result["success"] and result["filled_volume"] == .1
    assert result["price"] is result["pnl"] is result["pnl_price_delta"] is None


@pytest.mark.parametrize("changes", [
    {"ticket": 40}, {"order": 22}, {"symbol": "USDJPY"}, {"entry": 0}, {"type": 0},
    {"entry": "timeout"}, {"position_id": 8, "position_by_id": 7}, {"volume": .05},
    {"profit": True}, {"profit": float("inf")},
])
def test_unrelated_or_incomplete_exit_cannot_supply_realized_profit(changes):
    broker = _broker(profit=None)
    broker.history_deals_get.return_value = [SimpleNamespace(**{
        "ticket": 41, "order": 23, "symbol": "EURUSD", "position_id": 7, "entry": 1, "type": 1,
        "profit": 15., "volume": .1, **changes,
    })]
    result = _close(broker)
    assert result["success"] is True and result["pnl"] is None


def test_profit_needs_current_execution_identity_and_unambiguous_quantity():
    broker = _broker(profit=None, deal=0, order=0)
    rows = [SimpleNamespace(ticket=41, order=23, position_id=7, entry="DEAL_ENTRY_OUT", profit=0., volume=.1)]
    broker.history_deals_get.return_value = rows
    assert _close(broker)["pnl"] is None
    broker.history_deals_get.assert_not_called()
    broker.order_send.return_value.order = 23
    assert _close(broker)["pnl"] == 0.
    rows.append(SimpleNamespace(ticket=42, order=23, position_id=7, entry=1, profit=4.5))
    assert _close(broker)["pnl"] is None
    broker.order_send.return_value.deal = 41
    assert _close(broker)["pnl"] == 0.


def _protection_recovery(close, **changes):
    return run_trade_place(
        TradePlaceRequest(
            symbol="EURUSD", volume=.1, order_type="BUY", stop_loss=95., take_profit=110., dry_run=False, magic=7,
        ),
        plan_order=Mock(), place_market_order=lambda **_: {
            "retcode": 10010, "execution_status": "partial", "filled_volume": .04,
            "order": 23, "deal": 41, "position_ticket_candidates": [23, 41],
            "position_ticket": 92, "position_ticket_resolution": {"matched": True, "magic_filter": 7},
            "sl_tp_result": {"status": "failed", "requested": {"sl": 95.}}, **changes,
        },
        place_pending_order=Mock(), close_positions=close,
    )


@pytest.mark.parametrize("changes", [
    {"position_ticket": None}, {"position_ticket_resolution": {"matched": False}},
    {"filled_volume": None}, {"filled_volume": True}, {"filled_volume": .2}, {"filled_volume": 0.},
    {"ambiguous": True}, {"execution_status": "unverified"},
])
def test_recovery_skips_unverified_fills_and_unmatched_ticket_candidates(changes):
    close = Mock()
    assert not _protection_recovery(close, **changes)["success"]
    close.assert_not_called()


def test_recovery_restricts_close_to_actual_fill_and_position_scope():
    close = Mock(return_value={"success": True})
    assert _protection_recovery(close)["protection_status"] == "auto_closed_after_sl_tp_fail"
    args = close.call_args.kwargs
    assert (args["ticket"], args["volume"], args["symbol"], args["side"], args["magic"]) == (
        92, .04, "EURUSD", "BUY", 7,
    )


@pytest.mark.parametrize("retcode", [10012, "10012", None, 10009.5])
def test_an_ambiguous_reply_to_a_close_requires_reconciliation(retcode):
    close_broker = _broker(retcode=retcode, comment="Timeout")
    close = _close(close_broker)
    close_broker.order_send.assert_called_once()
    assert close["error_code"] == "order_send_ambiguous"
    assert close["ambiguous"] is True


def test_transport_exception_during_send_retains_ambiguous_outcome(tmp_path):
    broker = _broker()
    broker.order_send.side_effect = [TimeoutError("response lost"), broker.order_send.return_value]
    request = TradeCloseRequest(ticket=7, dry_run=False, idempotency_key="timeout")
    kwargs = dict(
        close_positions=lambda **kw: _close(broker), cancel_pending=Mock(),
        idempotency_store=SQLiteIdempotencyStore(tmp_path / "outcomes.db"),
    )
    result = run_trade_close(request, **kwargs)
    assert result["ambiguous"] is True and result["last_error"]["exception"] == "TimeoutError"
    assert run_trade_close(request, **kwargs)["duplicate"] is True
    broker.order_send.assert_called_once()


@pytest.mark.parametrize("dry_run", [False, True])
def test_side_alone_does_not_authorize_account_wide_pending_cancellation(dry_run):
    close, cancel = Mock(), Mock()
    result = _run_trade_close_once(
        TradeCloseRequest(target="all_exposure", side="long", dry_run=dry_run, confirm_close_all=True),
        close_positions=close, cancel_pending=cancel,
    )
    assert result["error_code"] == "close_scope_required"
    close.assert_not_called()
    cancel.assert_not_called()
    with pytest.raises(ValueError, match="symbol"):
        TradeCloseRequest(target="all_exposure", side="BUY", symbol="  ")


@pytest.mark.parametrize("dry_run", [False, True])
def test_all_exposure_preserves_partial_leg_failure_and_counts_only_completed_actions(dry_run):
    result = _run_trade_close_once(
        TradeCloseRequest(
            magic=3, target="all_exposure", dry_run=dry_run, confirm_close_all=True, detail="full",
        ),
        close_positions=lambda **kw: {
            "matched_count": 3, "closed_count": 1, "success": False, "partial_failure": True,
        },
        cancel_pending=lambda **kw: {"success": True, "matched_pending_count": 1, "cancelled_count": 1},
    )
    assert result["success"] is False
    assert result["failed_legs"] == ["positions"]
    assert result["partial_failure"] is True
    assert result["closed_count"] == result["cancelled_count"] == (0 if dry_run else 1)
    if dry_run:
        assert result["matched_positions_count"] == 3
        assert result["preview_ok"] is False


@pytest.mark.parametrize("refresh", [None, Mock(return_value=False), Mock(side_effect=RuntimeError("offline"))])
def test_failed_price_refresh_cannot_retry_original_price_with_another_fill_mode(refresh):
    broker = _broker(retcode=10020)
    result, _, attempts, _ = orders._send_order_with_fill_mode_retry(
        broker, {"type_filling": 0, "price": 101.}, price_refresh=refresh,
    )
    assert result.retcode == 10020
    assert len(attempts) == 1
    broker.order_send.assert_called_once()


def test_requote_budget_is_not_reset_by_switching_fill_modes(monkeypatch):
    broker = _broker(retcode=10004)
    monkeypatch.setattr(orders._stdlib_time, "sleep", lambda _: None)

    def refresh(request):
        request["price"] += 1.
        return True

    orders._send_order_with_fill_mode_retry(
        broker, {"type_filling": 0, "price": 101.}, price_refresh=refresh, max_price_retries=2,
    )
    sent = [call.args[0] for call in broker.order_send.call_args_list]
    assert [request["price"] for request in sent] == [101., 102., 103.]
    assert {request["type_filling"] for request in sent} == {0}
