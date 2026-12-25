"""What trade_history says about each deal, and in its sums."""

import pytest

from tests.trading._broker import close, history, journal, place


def test_deals_that_are_no_trades_say_what_they_are(broker):
    """A deposit, a commission and interest looked the same: non_trade with a profit. Dividends and taxes were numbers."""
    for kind, amount in ((2, 5_000.0), (8, -50.0), (12, -45.0), (15, 20.0), (16, 5.0), (17, -3.0)):
        broker.booked(kind, amount)
    broker.wait(60)
    expected = {
        "Balance": 5_000.0, "Commission Daily": -50.0, "Interest": -45.0, "Dividend": 20.0, "Dividend Franked": 5.0, "Tax": -3.0,
    }
    for detail in ("compact", "full"):
        rows = history(order="asc", detail=detail)["items"]
        assert {row["deal_type"]: row["profit"] for row in rows} == expected
    summary = history(detail="summary")["summary"]
    assert (summary["non_trade_count"], summary["non_trade_amounts"], summary["net_pnl"]) == (6, expected, 0.0)


def test_deals_that_are_trades_have_no_type_of_their_own(broker):
    broker.traded("2026-12-20 12:00", 10.0)
    assert not any("deal_type" in row for row in history()["items"])
    assert "non_trade_amounts" not in history(detail="summary")["summary"]


@pytest.mark.parametrize("reason, trigger", [
    (0, "manual"), (1, "manual"), (2, "manual"), (3, "expert"), (4, "SL"), (5, "TP"), (6, "SO"), (7, "rollover"),
    (8, "variation_margin"), (9, "split"), (10, "corporate_action"), (99, None),
])
def test_a_closing_deal_says_what_closed_the_position(broker, reason, trigger):
    """Only stops and targets were named. A stop-out looked like a position that was closed by hand."""
    broker.traded("2026-12-20 12:00", 10.0, reason=reason)
    closing, opening = history()["items"]
    assert (closing.get("exit_trigger"), "exit_trigger" in opening) == (trigger, False)
    assert journal(detail="full")["breakdowns"]["by_exit_trigger"][0]["exit_trigger"] == (trigger or "Unspecified")


@pytest.mark.parametrize("reason, trigger, price", [(0, "SL", 1.09), (3, "SL", 1.09), (4, "SL", 1.09), (5, "TP", None), (6, "SO", None)])
def test_a_tag_in_the_comment_names_the_stop_unless_the_broker_does(broker, reason, trigger, price):
    broker.traded("2026-12-20 12:00", 10.0, reason=reason)
    broker.deals[-1] = broker.deals[-1]._replace(comment="[sl 1.09]")
    row = history()["items"][0]
    assert (row["exit_trigger"], row.get("exit_trigger_price")) == (trigger, price)


def test_a_level_in_the_comment_of_a_user_closes_nothing(broker):
    """A close of a part carries the comment of the position, which can name its stop. It counted as a stop loss then."""
    ticket = place(volume=0.3, stop_loss=1.09, comment="grid A [sl 1.09]")["position_ticket"]
    close(ticket=ticket, volume=0.1)
    row = history()["items"][0]
    assert row["comment"] == "grid A [sl 1.09]"
    assert (row["exit_trigger"], row.get("exit_trigger_price")) == ("expert", None)


def test_the_journal_warns_about_stop_outs(broker):
    broker.traded("2026-12-20 12:00", -10.0, reason=6)
    broker.traded("2026-12-20 12:00", -10.0, reason=4)
    assert "1 closing deal(s) were stop-outs" in journal()["warnings"][0]


@pytest.fixture
def renamed(broker):
    """A past future that the broker no longer lists, and symbols that differ only in a dot or in case."""
    broker.add("GBPUSD").add("US500.cash")
    for name in ("US500-DEC26", "EURUSD", "US500.cash", "XAUUSD.m", "XAUUSDm", "XAUUSDM"):
        broker.traded("2026-12-20 12:00", 10.0, symbol=name)
    return broker


@pytest.mark.parametrize("written, name, symbol_input", [
    ("US500-DEC26", "US500-DEC26", None), ("us500-dec26", "US500-DEC26", None), ("US500/DEC26", "US500-DEC26", "US500/DEC26"),
    ("eurusd", "EURUSD", None), ("EUR/USD", "EURUSD", "EUR/USD"), ("US500.CASH", "US500.cash", None),
    ("xauusd.M", "XAUUSD.m", None), ("XAUUSDm", "XAUUSDm", None), ("XAUUSDM", "XAUUSDM", None),
])
def test_past_trades_are_found_by_symbol_however_it_is_written(renamed, written, name, symbol_input):
    """Symbols that the broker has removed were unknown, and so were eurusd and EUR/USD."""
    answer = history(symbol=written)
    assert {row["symbol"] for row in answer["items"]} == {name} and len(answer["items"]) == 2
    assert answer["filters_applied"]["symbol"] == name
    assert answer.get("symbol_input") == symbol_input
    result = journal(symbol=written)
    assert (result["summary"]["closed_deals"], result["symbol"], result.get("symbol_input")) == (1, name, symbol_input)


def test_a_symbol_without_deals_is_not_an_unknown_symbol(renamed):
    answer = history(symbol="gbp/usd")
    assert answer["items"] == [] and "No deals found for GBPUSD" in answer["message"]
    for read in (history, journal):
        for unknown in ("NOPE", "XAU/USDM"):  # The second one fits several names.
            answer = read(symbol=unknown)
            assert (answer["success"], answer["error_code"]) == (False, "symbol_not_found")
            assert answer["error"].endswith("There are no deals of it in this period either.")


def test_the_next_page_accepts_the_symbol_as_it_was_written(renamed):
    first = history(symbol="us500-dec26", limit=1)
    second = history(symbol="us500-dec26", limit=1, cursor=first["pagination"]["next_cursor"])
    assert [row["deal_effect"] for row in first["items"] + second["items"]] == ["close", "open"]


def test_a_row_names_the_strategy_once(broker):
    """Four fields told the same number, and a constant about profit stood in each row: 30% of the text."""
    broker.traded("2026-12-20 12:00", 10.0, magic=77)
    broker.traded("2026-12-20 13:00", 10.0, magic=77, exit_magic=0)
    answer = history(magic=77)
    assert [(row["magic"], row.get("deal_magic", "same")) for row in answer["items"]] == [(77, 0), (77, "same"), (77, "same"), (77, "same")]
    assert answer["filters_applied"] == {"magic": 77}
    assert answer["profit_basis"] == "broker_profit_excluding_cost_components"
    assert not {"attributed_magic", "attribution_method", "profit_basis"} & answer["items"][0].keys()
    assert "profit_basis" not in history(magic=78)


def test_full_rows_hold_no_working_columns(broker):
    broker.traded("2026-12-20 12:00", 10.0)
    for row in history(detail="full")["items"]:
        assert row["attribution_method"] == "position_origin_entry"
        assert set(row["raw"]) <= {f"{name}{end}" for name in ("type", "entry", "reason") for end in ("", "_code", "_label")}


def test_columns_can_be_selected_before_there_are_rows(broker):
    from mtdata.core._mcp_tools import shape_public_tool_output

    answer = shape_public_tool_output(
        history(), tool_name="trade_history", output_fields=["items.net_pnl", "items.deal_magic", "items.deal_type"],
    )
    assert answer["success"] is True and answer["items"] == []
