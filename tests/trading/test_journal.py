"""What trade_journal_analyze counts, and which costs belong to which exit."""

import pytest

from mtdata.core.trading.requests import TradeJournalAnalyzeRequest
from tests.core._terminal import json_answer
from tests.core.cli._program import run
from tests.trading._broker import BUY, SELL, Broker, close, history, journal, place


def _nets(answer):
    """Results of the closing deals, the oldest first."""
    return [row["net_pnl"] for row in answer["items"]][::-1]


def test_positions_are_counted_not_their_closing_deals(broker):
    """Winners that are closed in three parts and losers that are closed at once gave a win rate of 75%."""
    for day in range(10, 20):
        broker.traded(f"2026-12-{day} 12:00", 10.0, 20.0, 30.0)
        broker.traded(f"2026-12-{day} 15:00", -50.0)
    summary = journal()["summary"]
    assert (summary["closed_positions"], summary["closed_deals"]) == (20, 40)
    assert (summary["wins"], summary["losses"], summary["win_rate_pct"]) == (10, 10, 50.0)
    assert (summary["avg_win"], summary["avg_loss"], summary["expectancy"]) == (60.0, 50.0, 5.0)
    assert (summary["best_trade"], summary["worst_trade"]) == (60.0, -50.0)
    # The sums are those of all closing deals, as in MetaTrader's own report.
    assert (summary["net_pnl"], summary["gross_profit"], summary["gross_loss"], summary["profit_factor"]) == (100.0, 600.0, 500.0, 1.2)


def test_a_position_counts_when_nothing_is_left_of_it(broker):
    broker.traded("2026-12-20 12:00", 10.0, volume=0.3)
    broker.traded("2026-12-20 13:00", -5.0)
    summary = journal()["summary"]
    assert (summary["closed_positions"], summary["partly_closed_positions"], summary["closed_deals"]) == (1, 1, 2)
    assert (summary["net_pnl"], summary["wins"], summary["win_rate_pct"], summary["expectancy"]) == (5.0, 0, 0.0, -5.0)


def test_a_position_counts_with_the_parts_that_were_closed_before_the_period(broker):
    """+50 in November and -10 today are a profit, and no losing trade."""
    ticket = broker.traded("2026-11-10 12:00", 50.0, volume=0.2)
    broker._record_deal(broker._next(), broker._next(), SELL, 1, ticket, 0.1, 1.1, 0, "EURUSD", "", profit=-10.0)
    broker.wait(60)
    for filters in ({}, {"magic": 234000}, {"side": "long"}, {"symbol": "EURUSD"}):
        answer = journal(detail="full", **filters)
        summary = answer["summary"]
        assert (summary["closed_positions"], summary["wins"], summary["expectancy"]) == (1, 1, 40.0)
        assert (summary["closed_deals"], summary["net_pnl"], summary["gross_profit"]) == (1, -10.0, 0.0)
        assert _nets(answer) == [-10.0]
        assert [(row["net_pnl"], row["closed_deals"]) for row in answer["best_trades"]] == [(40.0, 2)]
    assert journal(deal_ticket=broker.deals[-1].ticket)["summary"]["expectancy"] == -10.0


def test_a_reversal_ends_one_trade_and_starts_the_next(monkeypatch):
    """All trades of a netting position have the same number. Ten round trips looked like one."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.commission = 1.0
    place(volume=1.0, require_stop_loss=False)
    for turn, volume in enumerate((2.0, 3.0)):
        broker.wait(60)
        broker.quote(1.1 + 0.001 * (turn + 1), 1.1001 + 0.001 * (turn + 1))
        place(order_type="SELL" if turn == 0 else "BUY", volume=volume, require_stop_loss=False)
    broker.wait(60)
    broker.quote(1.103, 1.1031)
    close(symbol="EURUSD", confirm_close_all=True)
    assert len({row.position_id for row in broker.deals}) == 1
    answer = journal(detail="full")
    assert (answer["summary"]["closed_positions"], answer["summary"]["closed_deals"]) == (3, 3)
    assert [row["side"] for row in answer["items"]] == ["long", "short", "long"]
    # 1 lot long, 1 lot short, 2 lots long, and 1 USD per lot for each opening and closing.
    assert _nets(answer) == [90.0 - 2.0, -110.0 - 2.0, 180.0 - 4.0]
    assert [row["volume"] for row in answer["items"]] == [2.0, 1.0, 1.0]
    assert answer["entry_cost_coverage"]["status"] == "complete"


def test_the_history_is_read_once_however_long_it_is(broker):
    """Each page read the whole period again: 3,000 deals took 21 s."""
    for number in range(300):
        broker.traded(f"2026-12-{1 + number % 20:02d} 12:00", 1.0)
    answer = journal(detail="full", limit=10)
    assert broker.lookups == [None]
    assert answer["summary"]["closed_deals"] == 300 and answer["summary"]["net_pnl"] == 300.0
    assert (len(answer["items"]), answer["items_omitted"]) == (10, 290)


def test_costs_of_opening_come_from_before_the_period(broker):
    """They were missing for each position that was open at the start of the period, and so was its strategy."""
    broker.commission = 50.0
    broker.traded("2026-12-20 12:00", -200.0, opened="2026-11-12 12:00", magic=77, exit_magic=0)
    answer = journal(magic=77, detail="full")
    assert answer["entry_cost_coverage"]["status"] == "complete" and "warnings" not in answer
    (row,) = answer["items"]
    assert (row["exit_net_pnl"], row["entry_costs"], row["net_pnl"]) == (-205.0, -5.0, -210.0)
    assert (row["magic"], row["deal_magic"]) == (77, 0)
    assert journal(magic=0)["summary"]["closed_deals"] == 0


def test_costs_that_cannot_be_looked_up_are_missed(broker, monkeypatch):
    broker.traded("2026-12-20 12:00", 10.0, opened="2026-11-12 12:00")
    broker.traded("2026-12-20 13:00", 10.0)
    read = broker.history_deals_get
    monkeypatch.setattr(broker, "history_deals_get", lambda *window, **selector: None if selector else read(*window))
    answer = journal()
    assert answer["entry_cost_coverage"]["status"] == "partial"
    assert "not known for 1 of 2 closing deals" in answer["warnings"][0]


@pytest.mark.parametrize("steps, nets", [
    ([("in", 2, -2), ("out", 1, 0), ("in", 1, -5), ("out", 2, 0)], [9.0, 4.0]),  # A later addition costs no earlier exit.
    ([("in", 3, -1), ("out", 1, 0), ("out", 1, 0), ("out", 1, 0)], [9.67, 9.66, 9.67]),  # No cent gets lost.
])
def test_each_exit_pays_for_its_part_of_the_opening(broker, steps, nets):
    for kind, volume, commission in steps:
        broker.wait(60)
        closing = kind == "out"
        broker._record_deal(
            77, broker._next(), int(closing), int(closing), 77, float(volume), 1.1, 0, "EURUSD", "",
            profit=10.0 if closing else 0.0,
        )
        broker.deals[-1] = broker.deals[-1]._replace(commission=float(commission))
    broker.wait(60)
    answer = journal(detail="full")
    assert _nets(answer) == nets
    last = answer["items"][0]["deal_ticket"]
    alone = journal(deal_ticket=last, detail="full")
    assert _nets(alone) == nets[-1:] and alone["entry_cost_coverage"]["status"] == "complete"


@pytest.mark.parametrize("side, nets", [("long", [10.0, 20.0]), ("short", [-5.0]), (None, [10.0, 20.0, -5.0])])
def test_a_side_selects_closed_positions(broker, side, nets):
    broker.traded("2026-12-20 12:00", 10.0, 20.0, side=BUY)
    broker.traded("2026-12-20 13:00", -5.0, side=SELL)
    answer = journal(side=side, detail="full")
    assert _nets(answer) == nets
    assert answer.get("side_filter", {}).get("value") == side


@pytest.mark.parametrize("side", ["buy", "SELL", "up"])
def test_the_journal_does_not_take_the_side_of_a_deal(broker, side):
    """side=buy showed the results of the short trades, because a purchase closes them. Everywhere else it means long."""
    broker.traded("2026-12-20 12:00", 10.0)
    answer = json_answer("trade_journal_analyze", side=side)
    assert answer["success"] is False and "The journal counts positions: write long or short" in answer["error"]
    ended = run("trade_journal_analyze", "--side", side, "--json")
    assert ended.status == 2 and all(word in ended.answer["error"] for word in ("choose from", "long", "short"))


def test_tickets_and_strategies_select_their_trades(broker):
    first = broker.traded("2026-11-02 12:00", 10.0, 20.0, magic=1)
    broker.traded("2026-12-20 13:00", -5.0, magic=2)
    deal = broker.deals[1]
    assert journal(position_ticket=first)["summary"]["net_pnl"] == 30.0  # It is older than the default period.
    assert journal(deal_ticket=deal.ticket)["summary"]["net_pnl"] == 10.0
    assert journal(magic=2)["summary"]["net_pnl"] == -5.0
    assert journal(magic=2)["magic"] == 2
    assert journal(symbol="EURUSD")["summary"]["net_pnl"] == -5.0


def test_costs_that_the_broker_books_on_their_own_are_not_forgotten(broker):
    """The journal said +100, while the account had lost 7 with daily commission, interest, a dividend and a tax."""
    broker.traded("2026-12-20 12:00", 100.0)
    for kind, amount in ((2, 5_000.0), (3, 50.0), (5, 1.0), (6, 9.0), (7, -20.0), (8, -50.0), (12, -45.0), (15, 20.0), (17, -12.0)):
        broker.booked(kind, amount)
    broker.wait(60)
    answer = journal()
    assert answer["summary"]["net_pnl"] == 100.0 and "warnings" not in answer
    assert answer["summary"]["other_charges"] == {"commission": -70.0, "interest": -45.0, "dividend": 20.0, "tax": -12.0}
    assert answer["summary"]["net_pnl_after_charges"] == -7.0
    # Nobody can tell which strategy or symbol such a deal belongs to.
    for filters in ({"magic": 234000}, {"symbol": "EURUSD"}, {"side": "long"}):
        answer = journal(**filters)
        assert "other_charges" not in answer["summary"]
        assert "commission -70.00, interest -45.00, dividend 20.00, tax -12.00" in answer["warnings"][0]


def test_costs_are_shown_also_without_a_closed_position(broker):
    broker.booked(9, -30.0)
    broker.wait(60)
    answer = journal()
    assert "No position was closed" in answer["message"]
    assert (answer["summary"]["closed_deals"], answer["summary"]["net_pnl_after_charges"]) == (0, -30.0)


def test_deals_without_a_valid_result_are_left_out_but_use_up_the_costs(broker):
    broker.commission = 10.0
    broker.traded("2026-12-20 12:00", 10.0, 10.0, 5.0)
    broker.deals[1] = broker.deals[1]._replace(profit=None)
    broker.deals[2] = broker.deals[2]._replace(swap=float("inf"))
    answer = journal(detail="full")
    assert _nets(answer) == [5.0 - 2.0]
    assert "2 closing deal(s) are left out" in answer["warnings"][0]


def test_deals_from_the_future_are_left_out(broker, monkeypatch):
    """With a wrong clock, a look-up by ticket can bring them. A period ends now."""
    ticket = broker.traded("2026-12-20 12:00", 10.0, 99.0)
    ahead = int(broker.now) + 3_600
    broker.deals[-1] = broker.deals[-1]._replace(time=ahead, time_msc=ahead * 1000)
    monkeypatch.setattr(broker, "_served", lambda rows: tuple(row._replace(time=int(broker.raw(row.time)), time_msc=0) for row in rows))
    answer = journal(position_ticket=ticket)
    assert answer["summary"]["net_pnl"] == 10.0 and "1 closing deal(s) with a time in the future" in answer["warnings"][0]


def test_noise_of_floating_point_numbers_is_no_profit(broker):
    broker.commission = 101.0
    broker.traded("2026-12-20 12:00", 20.2)  # 20.2 - 10.1 - 10.1
    summary = journal()["summary"]
    assert (summary["wins"], summary["losses"], summary["flats"], summary["net_pnl"]) == (0, 0, 1, 0.0)


def test_without_closed_positions_there_is_a_message(broker):
    broker.traded("2026-12-20 12:00")
    answer = journal(detail="full")
    assert answer["success"] is True and "No position was closed" in answer["message"]
    assert (answer["summary"]["closed_positions"], answer["summary"]["net_pnl"], answer["items"]) == (0, 0.0, [])
    assert "entry_cost_coverage" not in answer and "warnings" not in answer


def test_a_history_that_cannot_be_read_is_an_error(broker, monkeypatch):
    monkeypatch.setattr(broker, "history_deals_get", lambda *_window, **_selector: None)
    answer = journal()
    assert (answer["success"], answer["error_code"]) == (False, "history_deals_snapshot_unavailable")
    monkeypatch.setattr(broker, "initialize", lambda *_args, **_kwargs: False)
    broker.answers = False
    assert journal()["error_code"] == "mt5_connection_error"


def test_the_journal_reaches_back_a_month(broker):
    """A week seldom holds the 30 closed positions that the statistics ask for. The list of trades still shows a week."""
    broker.traded("2026-11-25 12:00", 10.0)
    assert journal()["summary"]["closed_deals"] == 1 and history()["items"] == []
    assert journal()["period_start"] == "2026-11-22T14:00:00Z"
    assert "43200 (30 days)" in TradeJournalAnalyzeRequest.model_fields["minutes_back"].description


def test_losses_in_a_row_are_counted_from_the_latest_position(broker):
    """A position that is closed in two parts looked like two losses. Agents stop for an hour after two of them."""
    broker.traded("2026-12-20 10:00", -1.0)
    broker.traded("2026-12-20 11:00", 2.0)
    broker.traded("2026-12-20 12:00", -3.0, -4.0)
    assert journal()["summary"]["consecutive_losses"] == 1
    broker.traded("2026-12-21 12:00", -5.0, magic=7, symbol="EURUSD")
    broker.traded("2026-12-21 09:00", -6.0, opened="2026-12-19 09:00")
    summary = journal()["summary"]
    assert (summary["consecutive_losses"], summary["losses"]) == (3, 4)
    assert journal(magic=7)["summary"]["consecutive_losses"] == 1
    broker.traded("2026-12-21 13:00", 0.0)
    assert journal()["summary"]["consecutive_losses"] == 0
    assert journal(end="2026-12-19")["summary"]["consecutive_losses"] == 0
