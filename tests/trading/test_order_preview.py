"""What the preview of an order says: the decision first, then the order and what it can cost."""

import numpy as np
import pytest

from mtdata.analytics import trade_costs
from tests.core._terminal import json_answer, text_answer
from tests.trading._broker import BUY, Broker, codes, preview

ORDER = {"symbol": "EURUSD", "volume": 0.1, "order_type": "BUY", "stop_loss": 1.095, "take_profit": 1.11}


def test_a_healthy_preview_is_short_and_says_each_thing_once(broker):
    """It had 54 lines, and said six times that nothing was sent."""
    lines = text_answer("trade_place", **ORDER).splitlines()
    assert lines[:5] == ["success: true", "preview_ok: true", "dry_run: true", "would_send_order: false", "blockers[0]:"]
    assert lines[5].startswith("message:") and "broker has not seen this order" in lines[5]
    assert lines[6] == 'account: "demo, Made-Up"' and len(lines) <= 31, lines
    text = "\n".join(lines)
    for shown in ("bid: 1.1", "ask: 1.1001", "spread_pips: 1", "sl_distance_pips: 51", "risk_currency: 51", "risk_pct_of_equity: 0.51",
                  "reward_currency: 99", "margin_required: 110.01", "guardrails_enabled: false"):
        assert shown in text, shown
    for gone in ("units", "quote_context", "account_state", "comment", "actionability", "validation", "checks_performed"):
        assert gone not in text, gone


def test_the_preview_names_the_commission_that_the_account_usually_pays(broker, limits):
    """For the same trade, trade_risk_analyze said 1.19 and the preview 1.5, without a word about the difference."""
    broker.commission = 3.5  # USD per lot, for opening and again for closing
    broker.traded("2026-12-10 10:00", 12.0)
    order = {**ORDER, "volume": 0.87, "stop_loss": 1.0996, "take_profit": 1.10085}
    risk = json_answer("trade_place", **order)["candidate_risk"]
    analysis = json_answer(
        "trade_risk_analyze", symbol="EURUSD", direction="long", entry=1.1001, stop_loss=1.0996, take_profit=1.10085,
    )["trade_evaluation"]
    # The risk itself stays the one that the limits judge.
    assert (risk["risk_currency"], risk["reward_risk_ratio"]) == (43.5, 1.5)
    assert risk["commission_currency"] == pytest.approx(0.87 * 7, abs=0.01) == 0.87 * analysis["commission_per_lot"]
    assert risk["reward_risk_after_commission"] == pytest.approx(analysis["reward_risk_ratio"], abs=0.005)
    limits(MAX_RISK_PCT_OF_EQUITY="0.44")
    assert json_answer("trade_place", **order)["preview_ok"] is True


def test_a_commission_that_nobody_knows_is_not_mentioned(broker):
    for past_trades in (0, 1):  # none at all, and one without a commission
        broker.traded("2026-12-10 10:00", 12.0) if past_trades else None
        assert json_answer("trade_place", **ORDER)["candidate_risk"].keys() == {
            "risk_currency", "risk_pct_of_equity", "reward_currency", "reward_risk_ratio",
        }


def test_an_order_that_only_makes_a_position_smaller_names_no_commission(monkeypatch):
    """It opens nothing, so what opening and closing cost would be too much."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.commission = 3.5
    broker.traded("2026-12-10 10:00", 12.0)
    broker.open(BUY, 0.5, sl=1.095, tp=1.11)
    answer = json_answer("trade_place", symbol="EURUSD", volume=0.2, order_type="SELL")
    assert answer["position_effect"] == "reduces" and "candidate_risk" not in answer


def test_a_live_order_does_not_wait_for_the_deals_of_a_year(broker, monkeypatch):
    read = []
    monkeypatch.setattr(trade_costs, "account_commission_bps", lambda *_: read.append("deals") or 0.3)
    assert json_answer("trade_place", **ORDER, dry_run=False)["success"] is True and not read
    assert "commission_currency" in json_answer("trade_place", **ORDER)["candidate_risk"] and read


def test_the_full_preview_adds_quote_account_and_limits(broker):
    answer = json_answer("trade_place", **ORDER, detail="full")
    assert answer["account_state"]["margin_stress"]["status"] == "normal"
    assert answer["quote_context"]["usable_for_live_trading"] is True
    assert (answer["deviation"], answer["deviation_enforced"], answer["magic"]) == (20, False, 234000)
    assert answer["applied_comment"] == "mtdata order"


def test_a_blocked_preview_leaves_out_what_only_matters_for_an_order(broker):
    broker.margin = 9_500.0
    answer = json_answer("trade_place", **{**ORDER, "stop_loss": 1.2})
    assert (answer["success"], answer["preview_ok"]) == (False, False)
    assert answer["blockers"] == ["critical_margin_stress", "invalid_stop_loss"]
    assert "margin level is 105.26%" in answer["error"] and "below the bid 1.1" in answer["error"]
    assert not {"candidate_risk", "margin_required", "sl_distance_pips", "message"} & answer.keys()


def bars_with_spread(broker, points):
    broker.add_bars("EURUSD", 1, [broker.now - 60 * minute for minute in range(1, 1500)])
    broker.bars["EURUSD", 1]["spread"] = np.where(np.arange(1499) % 3, points, 0)


@pytest.mark.parametrize("spread, usual, warned", [(46, 1, True), (46, 0, True), (46, 12, False), (8, 0, False), (10, 1, True)])
def test_a_spread_far_above_the_usual_one_is_named(monkeypatch, spread, usual, warned):
    """In the hour after the daily break an order costs many times as much as at other times."""
    broker = Broker().add(spread=spread).install(monkeypatch)
    bars_with_spread(broker, usual)
    warnings = preview(volume=1.0, stop_loss=1.095, take_profit=1.11).get("warnings", ())
    messages = [row["message"] for row in warnings if row["code"] == "wide_spread"]
    assert bool(messages) is warned
    if usual == 0 and warned:
        assert "came down to 0. This order" in messages[0]  # "0 or less" is no spread.
    elif spread == 46 and warned:
        assert "The spread is 46 points. In most minutes of the last day it came down to 1 or less. This order costs about 45.00 more" in messages[0]


@pytest.mark.parametrize("order, inside, outside, words", [
    ({"order_type": "BUY"}, 1.0999, 1.09989, "0.00010 from the bid, and the spread is 0.00010, so the next quotes can hit it"),
    ({"order_type": "SELL"}, 1.1002, 1.10021, "0.00010 from the ask"),
    ({"order_type": "BUY_LIMIT", "price": 1.09}, 1.0899, 1.08989, "0.00010 from the entry price"),
    ({"order_type": "SELL_STOP", "price": 1.09}, 1.0901, 1.09011, "as soon as the order is filled"),
])
def test_a_stop_that_the_spread_alone_can_reach_is_named(broker, order, inside, outside, words):
    """A waiting order was filled and stopped out 1.3 s later, for twice the risk that the preview had shown."""
    warned, fine = (preview(**order, stop_loss=stop) for stop in (inside, outside))
    (message,) = [row["message"] for row in warned["warnings"] if row["code"] == "stop_within_spread"]
    assert warned["preview_ok"] is True and words in message
    assert "stop_within_spread" not in codes(fine)


def test_without_bars_there_is_no_comparison(broker):
    assert "warnings" not in preview(stop_loss=1.095, take_profit=1.11)


def test_a_preview_names_the_position_that_it_would_change(monkeypatch):
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 0.5, sl=1.095)
    text = text_answer("trade_place", symbol="EURUSD", volume=0.1, order_type="BUY")
    assert "position_effect: increases" in text and "position_volume_after: 0.6" in text
