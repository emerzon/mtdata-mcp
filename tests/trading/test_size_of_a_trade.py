"""trade_risk_analyze finds a volume whose loss at the stop is what the user allows, also for the account as a whole."""

import pytest

from tests.trading._broker import place
from tests.trading.test_risk_and_broker_rules import analyze


def _trade_once(broker, commission):
    """One closed trade, from which the commission can be learned."""
    broker.commission = commission
    broker.hit_target(place(volume=0.1, stop_loss=1.09, take_profit=1.11)["position_ticket"])
    broker.quote(1.1, 1.1001)


@pytest.mark.parametrize("pips", [5, 20])
@pytest.mark.parametrize("side", ["long", "short"])
def test_the_loss_at_the_stop_includes_the_commission(broker, pips, side):
    """With a stop of 5 pips and 7 USD per lot, a trade once lost 1.14% of the equity instead of 1%."""
    _trade_once(broker, 3.5)
    entry, sign = (1.1001, 1) if side == "long" else (1.1, -1)
    stop, target = entry - sign * pips / 10_000, entry + sign * 2 * pips / 10_000
    answer = analyze(0.5, direction=side, stop_loss=round(stop, 5), take_profit=round(target, 5))
    trade, size = answer["trade_evaluation"], answer["position_sizing"]
    assert (trade["commission_per_lot"], trade["commission_source"]) == (pytest.approx(7.0, rel=0.02), "account_deals")
    assert trade["reward_risk_ratio"] == pytest.approx((20 * pips - 7) / (10 * pips + 7), rel=0.001)
    assert size["rr_ratio"] == pytest.approx(trade["reward_risk_ratio"], abs=0.005)
    assert "warnings" not in answer

    order = place(volume=size["suggested_volume"], order_type="BUY" if side == "long" else "SELL", stop_loss=round(stop, 5))
    broker.hit_stop(order["position_ticket"], round(stop, 5))
    lost = -sum(deal.profit + deal.commission for deal in broker.deals if deal.position_id == order["position_ticket"])
    assert lost == pytest.approx(size["risk_currency"], rel=0.002)
    assert 0.98 * 0.005 * 10_000 < lost <= 0.005 * 10_000


def test_an_unknown_commission_is_named(broker):
    answer = analyze(direction="long", stop_loss=1.095)
    assert answer["trade_evaluation"]["commission_per_lot"] is None
    assert [warning["code"] for warning in answer["warnings"]] == ["commission_unavailable"]
    assert answer["candidate_valid"] is True


def test_a_year_of_deals_is_read_once_an_hour(broker, monkeypatch):
    _trade_once(broker, 3.5)
    reads, read = [], broker.history_deals_get
    monkeypatch.setattr(broker, "history_deals_get", lambda *args, **options: reads.append(options) or read(*args, **options))
    for _ in range(3):
        analyze(direction="long", stop_loss=1.095)
    assert reads == [{"group": "EURUSD"}]
    broker.login = 2  # Another account can pay another commission.
    analyze(direction="long", stop_loss=1.095)
    assert len(reads) == 2
