from time import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading import execution


def _target(**changes):
    return SimpleNamespace(**{
        "ticket": 7, "symbol": "EURUSD.m", "type": 0, "profit": 5., "magic": 11, "volume": .1, **changes,
    })


@pytest.fixture
def broker(monkeypatch):
    monkeypatch.setattr(execution, "trading_connection_error", lambda _: None)
    return SimpleNamespace(
        TRADE_ACTION_DEAL=1, TRADE_ACTION_REMOVE=8, ORDER_TIME_GTC=0,
        positions_get=Mock(), orders_get=Mock(), symbol_info=Mock(return_value=SimpleNamespace()),
        symbol_info_tick=Mock(return_value=SimpleNamespace(bid=100., ask=101., time=time())),
        order_send=Mock(return_value=SimpleNamespace(
            retcode=10009, order=4, deal=27, volume=.1, price=100., profit=5., comment="Done",
        )), retcode_name=str,
    )


@pytest.mark.parametrize("changes", [
    {"symbol": "GBPUSD"}, {"type": 1}, {"magic": 22}, {"profit": -1.}, {"profit": None},
])
def test_close_rechecks_selected_scope_before_sending(broker, changes):
    broker.positions_get.side_effect = [[_target()], [_target(**changes)]]
    result = execution._close_positions(symbol="EURUSD.m", magic=11, profit_only=True, gateway=broker)
    assert result["closed_count"] == 0
    assert result["results"][0]["error_code"] == "close_scope_changed"
    broker.order_send.assert_not_called()


@pytest.mark.parametrize("pending", [True, False])
def test_bulk_selection_checks_actual_symbol_even_if_gateway_ignores_filter(broker, pending):
    rows = [_target(), _target(ticket=9, symbol="GBPUSD")]
    broker.positions_get.return_value = broker.orders_get.return_value = rows
    operation = execution._cancel_pending if pending else execution._close_positions
    result = operation(symbol="EURUSD.m", gateway=broker)
    assert result["attempted_count"] == 1
    broker.order_send.assert_called_once()
    assert broker.order_send.call_args.args[0]["order" if pending else "position"] == 7


def test_pending_preview_cannot_match_wrong_symbol_in_either_lookup(broker):
    broker.orders_get.return_value = [_target(symbol="GBPUSD")]
    result = execution._resolve_close_dry_run_target(ticket=7, symbol="EURUSD.m", target="pending", gateway=broker)
    assert result["error_code"] == "ticket_not_found"
    broker.order_send.assert_not_called()


@pytest.mark.parametrize("operation", [execution._cancel_pending, execution._close_positions])
@pytest.mark.parametrize("bad_ticket", [7, "007", None, True, 7.1, 2**64])
@pytest.mark.parametrize("dry_run", [True, False])
def test_ambiguous_or_invalid_bulk_tickets_block_entire_batch_before_send(broker, operation, bad_ticket, dry_run):
    rows = [_target(), _target(ticket=bad_ticket)]
    broker.positions_get.return_value = broker.orders_get.return_value = rows
    result = operation(dry_run=dry_run, gateway=broker)
    assert result["error_code"] == "invalid_target_tickets"
    broker.order_send.assert_not_called()


@pytest.mark.parametrize("operation", [
    execution._cancel_pending, execution._close_positions, execution._modify_position, execution._modify_pending_order,
])
def test_fractional_ticket_never_selects_an_existing_trade(broker, operation):
    result = operation(ticket=7.1, gateway=broker)
    assert "Invalid ticket" in result["error"]
    broker.positions_get.assert_not_called()
    broker.orders_get.assert_not_called()


def test_duplicate_refresh_rows_cannot_authorize_a_close(broker):
    broker.positions_get.side_effect = [[_target()], [_target(), _target(type=1)]]
    result = execution._close_positions(gateway=broker)
    assert result["closed_count"] == 0
    broker.order_send.assert_not_called()


def test_sparse_cancel_replies_preserve_completed_and_queued_outcomes(broker):
    broker.orders_get.return_value = [_target(), _target(ticket=8)]
    broker.order_send.side_effect = [SimpleNamespace(retcode=10009), SimpleNamespace(retcode=10008)]
    result = execution._cancel_pending(gateway=broker)
    assert result["cancelled_count"] == 1
    assert result["partial_failure"] is True
    assert [row["execution_status"] for row in result["results"]] == ["complete", "queued"]


def test_preview_checks_each_symbol_once_and_preserves_single_ticket_veto(broker):
    broker.positions_get.return_value = [_target(), _target(ticket=8)]
    preview = execution._close_positions(dry_run=True, gateway=broker)
    assert preview["market_readiness"]["symbols_checked"] == 1
    broker.symbol_info_tick.assert_called_once()
    broker.positions_get.return_value = [_target()]
    broker.symbol_info_tick.return_value = SimpleNamespace(time=1, bid=1., ask=1.01)
    single = execution._resolve_close_dry_run_target(ticket=7, gateway=broker)
    assert single["success"] is single["preview_ok"] is False
    assert single["error_code"] == "preview_blocked"


@pytest.mark.parametrize("bad", [True, None, float("nan"), float("inf"), "missing"])
def test_preview_never_totals_partial_observations(broker, bad):
    broker.positions_get.return_value = [_target(), _target(ticket=8, profit=bad)]
    preview = execution._close_positions(dry_run=True, gateway=broker)
    assert preview["total_profit"] is None and preview["total_volume"] == .2
    assert "profit" not in preview["matched_positions"][1]
    broker.positions_get.return_value = [_target(), _target(ticket=8, profit=-5., volume=bad)]
    preview = execution._close_positions(dry_run=True, gateway=broker)
    assert preview["total_profit"] == 0. and preview["total_volume"] is None
    assert preview["preview_ok"] is False and "invalid_position_volume" in preview["blockers"]
    broker.order_send.assert_not_called()


@pytest.mark.parametrize("changes", [{"volume": -1.}, {"volume": 0.}, {"type": None}, {"symbol": None}])
def test_invalid_position_blocks_preview_even_with_other_ready_rows(broker, changes):
    broker.positions_get.return_value = [_target(), _target(ticket=8, **changes)]
    preview = execution._close_positions(dry_run=True, gateway=broker)
    assert preview["success"] is preview["preview_ok"] is False
    broker.order_send.assert_not_called()
