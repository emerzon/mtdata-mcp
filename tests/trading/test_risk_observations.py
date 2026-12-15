from time import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core.trading.requests import TradeRiskAnalyzeRequest
from mtdata.core.trading.use_cases.risk import run_trade_risk_analyze


def _analyze(*, positions=(), orders=(), equity=1000., symbol=None, metadata=True, limits=None, **kwargs):
    info = SimpleNamespace(**{
        "trade_contract_size": 1., "trade_tick_size": 1., "trade_tick_value": 1., **(limits or {}),
    })
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=equity, currency="USD"),
        positions_get=lambda **kw: positions, orders_get=lambda **kw: orders,
        symbol_info=lambda _: info if metadata else None,
        symbol_info_tick=lambda _: None,
    )
    return run_trade_risk_analyze(TradeRiskAnalyzeRequest(detail="full", symbol=symbol, **kwargs), gateway=gateway)


def _position(**overrides):
    row = dict(ticket=42, symbol="BTCUSD", type=0, price_open=100., price_current=100., volume=1., sl=90., tp=120.)
    return SimpleNamespace(**{**row, **overrides})


def test_scoped_risk_and_sizing_share_the_validated_symbol_snapshot():
    lookup = Mock(side_effect=[
        SimpleNamespace(
            trade_contract_size=1., trade_tick_size=1., trade_tick_value=2.,
            volume_min=.1, volume_max=10., volume_step=.1,
        ),
        RuntimeError("broker economics changed"),
    ])
    gateway = SimpleNamespace(
        ensure_connection=lambda: None, symbol_info=lookup, symbol_info_tick=lambda _: None,
        account_info=lambda: SimpleNamespace(equity=10000., currency="USD"),
        positions_get=lambda **kw: [_position()], orders_get=lambda **kw: [_position(type=2, ticket=9)],
    )
    result = run_trade_risk_analyze(TradeRiskAnalyzeRequest(
        symbol="BTCUSD", direction="long", entry=100., stop_loss=95.,
        sizing={"risk_pct": .5}, detail="full",
    ), gateway=gateway)
    lookup.assert_called_once_with("BTCUSD")
    assert result["scoped_risk"]["total_risk_currency"] == 40.
    assert result["trade_evaluation"]["risk_per_lot"] == 10.
    assert result["position_sizing"]["suggested_volume"] == 5.


@pytest.mark.parametrize("stop,expected", [(95., [101., 102.]), (110., [99., 100.])])
def test_reused_request_infers_entry_from_one_fresh_snapshot_per_analysis(stop, expected):
    ticks = Mock(side_effect=[
        SimpleNamespace(bid=99., ask=101., time=time()), SimpleNamespace(bid=100., ask=102., time=time()),
    ])
    gateway = SimpleNamespace(
        ensure_connection=lambda: None, symbol_info_tick=ticks,
        symbol_info=lambda _: SimpleNamespace(
            trade_contract_size=1., trade_tick_size=1., trade_tick_value=1.,
            volume_min=.1, volume_max=10., volume_step=.1,
        ),
        account_info=lambda: SimpleNamespace(equity=1000., currency="USD"),
        positions_get=lambda **kw: [], orders_get=lambda **kw: [],
    )
    request = TradeRiskAnalyzeRequest(symbol="BTCUSD", stop_loss=stop, sizing={"risk_pct": 1.}, detail="full")
    for price in expected:
        result = run_trade_risk_analyze(request, gateway=gateway)
        assert request.entry is None
        assert result["trade_evaluation"]["entry"] == result["position_sizing"]["entry"] == price
        assert result["trade_evaluation"]["direction_source"] == "inferred_from_stop_loss"
    assert ticks.call_count == 2


def test_failed_valuations_are_still_in_scope():
    result = _analyze(positions=[_position(price_current=None)], symbol="BTCUSD")
    summary = result["scoped_risk"]
    assert result["scope"]["matched_positions"] == 1
    assert result["scope"]["other_positions"] == 0
    assert summary["positions_count"] == 1
    assert summary["overall_risk_status"] == "incomplete"


def test_missing_symbol_metadata_counts_against_notional_coverage():
    result = _analyze(positions=[_position()], orders=[_position(ticket=73, type=2)], metadata=False)
    summary = result["portfolio_risk"]
    assert summary["positions_count"] == summary["pending_orders_count"] == 1
    assert summary["notional_positions_total"] == 2
    assert summary["notional_exposure_complete"] is False
    assert summary["overall_risk_status"] == "incomplete"


@pytest.mark.parametrize("field,invalid", [
    ("volume", True), ("volume", -2.), ("volume", 0.), ("volume", float("nan")),
    ("sl", float("inf")), ("sl", True), ("sl", -2.), ("price_current", True),
])
def test_invalid_exposure_does_not_contaminate_observed_stop_risk(field, invalid):
    result = _analyze(positions=[_position(), _position(ticket=43, **{field: invalid})])
    summary = result["portfolio_risk"]
    assert summary["quantified_risk_currency"] == 10.
    assert summary["total_risk_currency"] is None
    assert summary["risk_items_quantified"] == 1
    assert result["risk_calculation_failures"][0]["ticket"] == 43


@pytest.mark.parametrize("bad", [
    {"type": 2.1}, {"sl": 105.}, {"sl": 100.}, {"sl": float("inf")},
    {"volume_current": 0.}, {"volume_current": -1.}, {"volume_current": True},
])
def test_pending_stop_requires_valid_direction_remaining_volume_and_loss_geometry(bad):
    order = _position(**{"type": 2, "volume_initial": 1., **bad})
    result = _analyze(orders=[order])
    summary = result["portfolio_risk"]
    assert summary["pending_risk_complete"] is False
    assert summary["contingent_pending_risk_currency"] is None
    assert summary["risk_items_quantified"] == 0


@pytest.mark.parametrize("equity", [None, 0., -100., float("inf"), True])
def test_unavailable_equity_retains_money_risk_without_claiming_zero_percent(equity):
    result = _analyze(positions=[_position()], orders=[_position(type=2)], equity=equity)
    summary = result["portfolio_risk"]
    assert summary["total_risk_currency"] == 20.
    assert summary["total_risk_pct"] is summary["notional_exposure_pct"] is None
    assert result["positions"][0]["risk_pct"] is result["pending_orders"][0]["risk_pct"] is None
    assert summary["stop_risk_level"] == summary["notional_risk_level"] == "unknown"
    assert summary["overall_risk_status"] == "incomplete"
    if equity is None:
        assert result["account"]["equity_available"] is False


@pytest.mark.parametrize("override", [
    {"volume_min": True}, {"volume_step": 0.}, {"volume_max": float("inf")},
    {"volume_min": 1.5}, {"volume_step": None}, {"volume_max": 0.95},
])
def test_sizing_needs_consistent_broker_volume_limits(override):
    result = _analyze(
        symbol="BTCUSD", sizing={"risk_pct": 1.}, direction="long", entry=100., stop_loss=95.,
        limits={"volume_min": .1, "volume_max": 1., "volume_step": .1, **override},
    )
    assert result["position_sizing_error"]["code"] == "invalid_volume_configuration"
    assert result["sizing_eligible"] is False


@pytest.mark.parametrize("contract_size", [None, "bad", True, -1., 0., float("inf")])
def test_contract_units_are_not_invented_when_tick_economics_are_available(contract_size):
    result = _analyze(
        positions=[_position()], orders=[_position(ticket=8, type=2)],
        limits={"trade_contract_size": contract_size},
    )
    for row in (result["positions"][0], result["pending_orders"][0]):
        assert row["contract_size"] is row["contract_price_product"] is None
        assert row["notional_value"] == 100.
        assert row["risk_currency"] == 10.
    assert result["portfolio_risk"]["total_risk_currency"] == 20.
