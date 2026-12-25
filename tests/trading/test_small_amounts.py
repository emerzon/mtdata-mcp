"""An account in BTC: its amounts have eight decimals, and most of them round to zero with two."""

import pytest

from mtdata.core.trading import safety, trade_account_info, trade_get_open
from mtdata.core.trading.requests import TradeGetOpenRequest
from tests.trading._broker import history, journal, preview, session


@pytest.fixture
def broker(broker):
    broker.currency, broker.currency_digits, broker.equity = "BTC", 8, 0.5
    return broker


def test_small_profits_and_losses_count(broker):
    """Ten trades with a true net of 0.0056 BTC were ten flat ones with a profit of zero."""
    broker.commission = 0.0001
    for _ in range(6):
        broker.traded("2026-12-20 12:00", 0.00123456)
    for _ in range(4):
        broker.traded("2026-12-20 13:00", -0.00061)
    answer = journal(detail="full")
    summary = answer["summary"]
    assert (summary["wins"], summary["losses"], summary["flats"]) == (6, 4, 0)
    assert summary["net_pnl"] == pytest.approx(6 * 0.00123456 - 4 * 0.00061 - 10 * 0.00002, abs=1e-12)
    assert (summary["avg_win"], summary["avg_loss"]) == (0.00121456, 0.00063)
    assert answer["entry_cost_coverage"]["entry_costs_included"] == -0.0001
    assert (answer["items"][0]["net_pnl"], answer["items"][0]["entry_costs"]) == (-0.00063, -0.00001)
    assert history(detail="summary")["summary"]["net_pnl"] == summary["net_pnl"]


def test_history_and_open_positions_show_small_amounts(broker):
    broker.commission = 0.0001
    broker.traded("2026-12-20 12:00", 0.00123456)
    row = history()["items"][0]
    assert (row["profit"], row["commission"], row["net_pnl"]) == (0.00123456, -0.00001, 0.00122456)
    broker.open(0, 0.1, swap=-0.00000123)
    (row,) = trade_get_open(request=TradeGetOpenRequest(detail="full"), __cli_raw=True)["items"]
    assert (row["swap"], row["net_profit"]) == (-0.00000123, -0.00000123)


def test_the_session_shows_the_same_distance_to_a_stop_out_as_the_account(broker):
    broker.margin = 0.001
    for detail in ("compact", "full"):
        assert session("EURUSD", detail)["trade_ready"]["margin_stress"]["loss_to_stop_out"] == 0.4995
    assert trade_account_info(__cli_raw=True)["loss_to_stop_out"] == 0.4995


def test_limits_name_small_amounts(broker, limits, monkeypatch):
    account = broker.account_info()
    account.profit, account.margin, account.margin_level = -0.00456, 0.001, 50_000.0
    monkeypatch.setattr(broker, "account_info", lambda: account)
    limits(MAX_FLOATING_LOSS="0.004")
    assert "have lost 0.00456000 BTC, and MTDATA_TRADE_MAX_FLOATING_LOSS allows 0.00400000." in str(preview())
    assert safety.assess_margin_stress(account)["loss_to_stop_out"] == 0.4995


@pytest.mark.parametrize("digits, shown", [(None, 1.23), (-1, 1.23), ("x", 1.23), (0, 1.0), (3, 1.235)])
def test_two_decimals_are_the_rule(broker, digits, shown):
    broker.traded("2026-12-20 12:00", 1.2346)
    broker.currency_digits = digits
    assert history()["items"][0]["profit"] == shown
    assert journal()["summary"]["net_pnl"] == shown
