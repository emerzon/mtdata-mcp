from time import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import comments, common, execution, orders, safety, validation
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
def test_order_preflight_blocks_unverified_readiness_before_symbol_lookup(preflight, changes, reason):
    account = SimpleNamespace(**{"trade_allowed": True, "equity": 100., "margin": 0., "margin_free": 100., **changes})
    broker = SimpleNamespace(
        account_info=Mock(return_value=account), build_trade_preflight=Mock(return_value=preflight),
        symbol_info=Mock(),
    )
    context, error = orders._prepare_order_symbol_context(broker, symbol="EURUSD", volume=.1, defer_margin_block=True)
    assert context is None and reason in error["blockers"]
    broker.build_trade_preflight.assert_called_once_with(account_info=account)
    broker.account_info.assert_called_once()
    broker.symbol_info.assert_not_called()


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
@pytest.mark.parametrize("bid,ask", [(True, 101.), (100., 100.), (102., 101.), (100., float("nan"))])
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
def test_invalid_fill_cannot_confirm_close_or_trigger_position_recovery(monkeypatch, volume):
    broker = _broker(volume=volume)
    close = _close(broker)
    broker.history_deals_get.assert_not_called()
    assert close["position_volume_remaining_estimate"] is close["pnl"] is close["close_price"] is None
    market = _market_broker(monkeypatch, [(100., 101.), (100., 101.)])
    market.order_send.return_value = broker.order_send.return_value
    attach = Mock()
    monkeypatch.setattr(orders, "_attach_post_fill_protection", attach)
    placed = orders._place_market_order("EURUSD", .1, "BUY", stop_loss=95., gateway=market)
    attach.assert_not_called()
    for outcome in (close, placed):
        assert outcome["success"] is False and outcome["ambiguous"] is True
        assert outcome["error_code"] == "fill_volume_unverified"
        assert outcome["filled_volume"] is outcome["remaining_volume"] is None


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


def test_queued_market_order_cannot_auto_close_a_candidate_ticket(monkeypatch):
    broker = _market_broker(monkeypatch, [(100., 101.), (100., 101.)])
    broker.order_send.return_value.retcode = 10008
    close = Mock()
    result = run_trade_place(
        TradePlaceRequest(
            symbol="EURUSD", volume=.1, order_type="BUY", stop_loss=95., take_profit=110., dry_run=False,
        ),
        normalize_order_type_input=validation._normalize_order_type_input,
        normalize_pending_expiration=lambda value: (value, False),
        prevalidate_trade_place_market_input=lambda symbol, volume: None,
        place_market_order=orders._place_market_order, place_pending_order=Mock(),
        close_positions=close, safe_int_ticket=validation._safe_int_ticket, idempotency_store=None,
    )
    assert result["execution_status"] == "queued" and result["order_sent"] is True
    assert result["protection_status"] == "pending_fill"
    assert result["filled_volume"] == 0. and result["remaining_volume"] == .1
    assert "auto_close_result" not in result
    close.assert_not_called()
    broker.order_send.assert_called_once()


def _protection_recovery(close, **changes):
    return run_trade_place(
        TradePlaceRequest(
            symbol="EURUSD", volume=.1, order_type="BUY", stop_loss=95., take_profit=110., dry_run=False, magic=7,
        ),
        normalize_order_type_input=validation._normalize_order_type_input,
        normalize_pending_expiration=lambda value: (value, False),
        prevalidate_trade_place_market_input=lambda symbol, volume: None,
        place_market_order=lambda **_: {
            "retcode": 10010, "execution_status": "partial", "filled_volume": .04,
            "order": 23, "deal": 41, "position_ticket_candidates": [23, 41],
            "position_ticket": 92, "position_ticket_resolution": {"matched": True},
            "sl_tp_result": {"status": "failed", "requested": {"sl": 95.}}, **changes,
        },
        place_pending_order=Mock(), close_positions=close, safe_int_ticket=validation._safe_int_ticket,
        idempotency_store=None,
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
def test_ambiguous_close_and_place_replies_require_reconciliation(retcode):
    close_broker = _broker(retcode=retcode, comment="Timeout")
    close = _close(close_broker)
    close_broker.order_send.assert_called_once()
    place_broker = _broker(retcode=retcode, comment="Timeout")
    outcome, failure = orders._submit_order_request(
        place_broker, {"type_filling": 0}, base_error="Rejected", invalid_comment_error="Invalid comment",
    )
    place_broker.order_send.assert_called_once()
    assert outcome is None
    for result in (close, failure):
        assert result["error_code"] == "order_send_ambiguous"
        assert result["ambiguous"] is True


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


def test_transport_exception_after_invalid_fill_does_not_reuse_the_rejection():
    broker = _broker(retcode=10030)
    broker.order_send.side_effect = [broker.order_send.return_value, ConnectionError()]
    _, failure = orders._submit_order_request(
        broker, {"type_filling": 0}, base_error="rejected", invalid_comment_error="invalid comment",
    )
    assert failure["ambiguous"] is True
    assert failure["last_error"]["exception"] == "ConnectionError"
    assert broker.order_send.call_count == 2


@pytest.mark.parametrize("reply,expected", [
    (10012, "unverified"), (10008, "unverified"), (10010, "unverified"), (None, "unverified"),
    (10009.5, "unverified"), (10006, "failed"), ("10009", "applied"), (10025, "applied"),
])
def test_protection_writes_stop_on_uncertain_or_final_replies(monkeypatch, reply, expected):
    broker = _broker(retcode=reply)
    broker.TRADE_ACTION_SLTP = 6
    broker.positions_get = Mock(return_value=[SimpleNamespace(ticket=7, sl=95., tp=0.)])
    monkeypatch.setattr(orders, "_resolve_fill_identity", lambda *a, **kw: (SimpleNamespace(sl=0., tp=0.), 7, {}))
    monkeypatch.setattr(orders._stdlib_time, "sleep", lambda _: None)
    outcome = orders._attach_post_fill_protection(
        broker, symbol="EURUSD", side="BUY", volume=.1, position_ticket_candidates=[7],
        stop_loss=95., take_profit=None, symbol_info=SimpleNamespace(digits=2, point=.01),
        comment="test", request_comment="test",
    )
    broker.order_send.assert_called_once()
    assert outcome["sl_tp_result"]["status"] == expected
    assert broker.positions_get.call_count == int(expected == "applied")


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


@pytest.mark.parametrize("bid,ask", [(True, 101.), (101., 101.), (102., 101.), (0., 100.)])
def test_market_send_requires_a_valid_final_quote(monkeypatch, bid, ask):
    broker = _market_broker(monkeypatch, [(100., 101.), (bid, ask)])
    result = orders._place_market_order("EURUSD", .1, "BUY", gateway=broker)
    assert result["error_code"] == "invalid_market_quote"
    broker.order_send.assert_not_called()


def _market_broker(monkeypatch, quotes):
    broker = _broker(retcode=10020, comment="Price changed")
    broker.ORDER_TYPE_BUY = 0
    broker.symbol_info_tick.side_effect = [SimpleNamespace(bid=bid, ask=ask, time=time()) for bid, ask in quotes]
    monkeypatch.setattr(orders, "_prepare_order_gateway", lambda _: (broker, None))
    monkeypatch.setattr(orders, "_prepare_order_symbol_context", lambda *a, **kw: ({
        "symbol_info": SimpleNamespace(point=.01, digits=2), "volume": .1,
    }, None))
    monkeypatch.setattr(orders, "_evaluate_live_trade_guardrails", Mock(return_value=None))
    return broker


@pytest.mark.parametrize("retcode", [10020, 10030])
def test_retry_revalidates_stop_side_before_resubmission(monkeypatch, retcode):
    broker = _market_broker(monkeypatch, [(100., 101.), (100., 101.), (94., 95.)])
    broker.order_send.return_value.retcode = retcode
    result = orders._place_market_order("EURUSD", .1, "BUY", stop_loss=95., gateway=broker)
    assert "stop_loss" in result["error"]
    assert result["fill_mode_attempts"][0]["retcode"] == retcode
    broker.order_send.assert_called_once()


def test_requote_rechecks_guardrails_at_new_price(monkeypatch):
    broker = _market_broker(monkeypatch, [(100., 101.), (100., 101.), (103., 104.)])
    guard = orders._evaluate_live_trade_guardrails
    guard.side_effect = [None, {"error": "risk limit exceeded"}]
    result = orders._place_market_order("EURUSD", .1, "BUY", gateway=broker)
    assert result["error"] == "risk limit exceeded"
    assert [call.kwargs["entry_price"] for call in guard.call_args_list] == [101., 104.]
    broker.order_send.assert_called_once()


@pytest.mark.parametrize("child", [
    {"ambiguous": True, "error": "timeout"},
    {"success": False, "execution_status": "queued"},
    {"success": False, "execution_status": "partial", "filled_volume": .01},
])
def test_all_exposure_retains_unfinished_sends_across_replay(tmp_path, child):
    request = TradeCloseRequest(
        magic=3, target="all_exposure", dry_run=False, confirm_close_all=True, idempotency_key="bulk",
    )
    close = Mock(return_value={"success": False, "closed_count": 0, "results": [child]})
    cancel = Mock(return_value={"cancelled_count": 0})

    def invoke():
        return run_trade_close(
            request, close_positions=close, cancel_pending=cancel,
            idempotency_store=SQLiteIdempotencyStore(tmp_path / "outcomes.db"),
        )

    first = invoke()
    assert first["success"] is False and first["order_sent"] is True
    assert invoke()["duplicate"] is True
    close.assert_called_once()
    cancel.assert_called_once()
