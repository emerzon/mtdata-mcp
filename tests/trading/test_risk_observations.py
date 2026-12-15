from types import SimpleNamespace

from mtdata.core.trading.requests import TradeRiskAnalyzeRequest
from mtdata.core.trading.use_cases.risk import run_trade_risk_analyze


def _analyze(*, positions=(), orders=(), equity=1000., symbol=None, metadata=True):
    info = SimpleNamespace(trade_contract_size=1., trade_tick_size=1., trade_tick_value=1.)
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=equity, currency="USD"),
        positions_get=lambda **kw: positions, orders_get=lambda **kw: orders,
        symbol_info=lambda _: info if metadata else None,
        symbol_info_tick=lambda _: None,
    )
    return run_trade_risk_analyze(TradeRiskAnalyzeRequest(detail="full", symbol=symbol), gateway=gateway)


def _position(**overrides):
    row = dict(ticket=42, symbol="BTCUSD", type=0, price_open=100., price_current=100., volume=1., sl=90., tp=120.)
    return SimpleNamespace(**{**row, **overrides})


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
