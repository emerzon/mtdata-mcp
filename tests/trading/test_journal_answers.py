"""The form of trade_journal_analyze: what each level of detail shows, and that nothing is left out silently."""

import math

import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from tests.trading._broker import SELL, journal


def _public(detail="compact", **request):
    return shape_public_tool_output(journal(detail=detail, **request), tool_name="trade_journal_analyze", detail=detail)


@pytest.fixture
def many_symbols(broker):
    for number in range(14):
        broker.add(f"SYM{number:02d}")
        broker.traded("2026-12-20 12:00", *([10.0, -2.0] if number % 2 else [-float(number) - 1.0]), symbol=f"SYM{number:02d}")
    return broker


def test_the_short_answer_says_what_is_counted_and_what_it_is_worth(broker):
    broker.traded("2026-12-20 12:00", 10.0, 10.0)
    broker.traded("2026-12-20 13:00", -5.0)
    answer = _public()
    assert list(answer) == ["success", "period_start", "period_end", "currency", "summary", "assessment", "basis", "source"]
    assert answer["assessment"].startswith("Only 1 of 2 position(s) lost money.")
    assert "30 or more closed positions tell more than these 2." in answer["assessment"]
    assert "count positions" in answer["basis"] and "the closing deals of the period" in answer["basis"]
    assert (answer["summary"]["win_rate_pct"], answer["summary"]["win_rate_pct_range"]) == (50.0, [9.5, 90.5])
    assert not {"win_rate", "sample_notice", "expectancy_range"} & answer["summary"].keys()
    assert not any(word in str(answer) for word in ("robust", "usable", "higher"))


def test_the_ranges_say_how_far_the_true_values_may_lie(broker):
    for day in range(1, 21):
        broker.traded(f"2026-12-{day:02d} 12:00", 12.0)
        broker.traded(f"2026-12-{day:02d} 14:00", -10.0)
    answer = _public()
    low, high = answer["summary"]["expectancy_range"]
    assert low < 0 < answer["summary"]["expectancy"] == 1.0 < high
    assert answer["assessment"] == "This result is within what luck alone produces."


def test_groups_that_are_left_out_are_added_up(many_symbols):
    """Of 14 symbols 10 were shown, and nothing said that their sum was not the total."""
    answer = journal(detail="full")
    rows = answer["breakdowns"]["by_symbol"]
    assert len(rows) == 11 and (rows[-1]["symbol"], rows[-1]["groups"]) == ("other", 4)
    for name in ("net_pnl", "closed_deals", "closed_positions"):
        assert math.fsum(row[name] for row in rows) == pytest.approx(answer["summary"][name])
    assert "Among 14 groups, at least one looks good or bad by luck alone in about 51% of cases." == answer["breakdowns_note"]
    assert [row["symbol"] for row in journal(detail="standard", breakdown_limit=2)["breakdowns"]["by_symbol"]][-1] == "other"
    assert len(journal(detail="standard", breakdown_limit=14)["breakdowns"]["by_symbol"]) == 14


def test_each_reason_of_closing_has_the_deals_that_it_closed(broker):
    """Two targets and a stop in one position were three deals by the stop, which had made a profit."""
    ticket = broker.traded("2026-12-20 12:00", 10.0, 20.0, -4.0, volume=0.3, reason=5)
    broker.deals[-1] = broker.deals[-1]._replace(reason=4)
    broker.traded("2026-12-20 13:00", 7.0, volume=0.2, reason=4)
    answer = journal(detail="full")
    rows = {row["exit_trigger"]: row for row in answer["breakdowns"]["by_exit_trigger"]}
    assert [(name, row["closed_deals"], row["net_pnl"]) for name, row in rows.items()] == [("TP", 2, 30.0), ("SL", 2, 3.0)]
    # The position itself counts once, for what closed the last part of it.
    assert [(row["closed_positions"], row["expectancy"], row.get("partly_closed_positions")) for row in rows.values()] == [
        (0, None, None), (1, 26.0, 1),
    ]
    assert (answer["best_trades"][0]["position_ticket"], answer["best_trades"][0]["exit_trigger"]) == (ticket, "SL")
    assert (answer["summary"]["closed_positions"], answer["summary"]["partly_closed_positions"]) == (1, 1)


@pytest.mark.parametrize("detail, tables", [
    ("compact", None), ("standard", ["by_symbol"]), ("summary", ["by_symbol", "by_side"]),
    ("full", ["by_symbol", "by_side", "by_exit_trigger"]),
])
def test_each_level_of_detail_has_its_tables(broker, detail, tables):
    broker.traded("2026-12-20 12:00", 10.0)
    broker.traded("2026-12-20 13:00", -5.0, side=SELL)
    answer = _public(detail)
    assert (list(answer["breakdowns"]) if tables else answer.get("breakdowns")) == tables
    assert ("items" in answer) is (detail == "full")
    if tables:
        row = answer["breakdowns"]["by_symbol"][0]
        short = {"symbol", "closed_positions", "closed_deals", "win_rate_pct", "net_pnl", "expectancy"}
        assert row.keys() == short if detail != "full" else row.keys() > short


def test_the_best_and_worst_positions_can_be_found_again(many_symbols):
    """They had a ticket and a profit, but neither a time nor a side, and mostly were not among the items."""
    many_symbols.traded("2026-12-21 12:00", 40.0, 5.0, side=SELL, symbol="SYM01")
    answer = journal(detail="full", limit=3)
    best, worst = answer["best_trades"], answer["worst_trades"]
    position = many_symbols.deals[-1].position_id
    assert best[0] == {
        "position_ticket": position, "symbol": "SYM01", "side": "short", "fill_time": "2026-12-21T12:00:01Z",
        "exit_trigger": best[0]["exit_trigger"], "closed_deals": 2, "net_pnl": 45.0,
    }
    assert (best[0]["net_pnl"], worst[0]["net_pnl"]) == (answer["summary"]["best_trade"], answer["summary"]["worst_trade"])
    assert len(best) == len(worst) == 5
    assert all(row["net_pnl"] > 0 for row in best) and all(row["net_pnl"] < 0 for row in worst)
    assert (len(answer["items"]), answer["items_omitted"]) == (3, 20)
    assert answer["items"][0]["fill_time"] == "2026-12-21T12:00:01Z"  # the newest first


def test_the_number_of_positions_can_be_checked_alone(broker):
    for _ in range(3):
        broker.traded("2026-12-20 12:00", 10.0, 10.0)
    answer = _public(check_only=True, min_sample=4)
    assert (answer["closed_positions"], answer["closed_deals"], answer["enough_positions"]) == (3, 6, False)
    assert "summary" not in answer
    assert _public(check_only=True, min_sample=3)["enough_positions"] is True


def test_without_losses_there_is_no_profit_factor(broker):
    broker.traded("2026-12-20 12:00", 10.0)
    assert journal()["summary"]["profit_factor"] is None
    broker.traded("2026-12-20 13:00", -5.0)
    assert journal()["summary"]["profit_factor"] == 2.0
    assert journal(symbol="EURUSD", side="sell", deal_ticket=broker.deals[-1].ticket)["summary"]["profit_factor"] == 0.0
