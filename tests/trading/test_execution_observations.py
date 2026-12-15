from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import comments, common, execution, orders, validation
from mtdata.core.trading.requests import TradeCloseRequest
from mtdata.core.trading.use_cases.close import _run_trade_close_once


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
