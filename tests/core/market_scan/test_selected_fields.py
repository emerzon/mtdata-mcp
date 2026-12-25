"""Answers of the scan tools from which a client selects fields. What makes them unsafe or incomplete must stay."""

import pytest

from mtdata.core._mcp_tools import _select_output_fields, shape_public_tool_output

from ._market import ALL, codes, names, rows, slow

TOOLS = {
    "market_scan": lambda here, **more: here.scan(symbols=ALL, **more),
    "symbols_top_markets": lambda here, **more: here.leaders(**more),
    "market_radar": lambda here, **more: here.radar(symbols=ALL, **more),
}


@pytest.fixture(params=TOOLS)
def select(request):
    """Ask one of the tools for some fields only."""

    def answer(here, fields, **more):
        raw = TOOLS[request.param](here, **more)
        return shape_public_tool_output(raw, tool_name=request.param, detail="compact", output_fields=fields)

    answer.tool, answer.rows = request.param, "rows" if request.param == "market_radar" else "data"
    return answer


@pytest.mark.parametrize("path", ["{}.", ""])
def test_selected_prices_still_say_that_no_order_can_use_them(market, select, path):
    """The state of the quotes stands once beside the rows if it is equal in all of them, and the selection lost it."""
    here = market("2026-12-22 15:30:20")
    for symbol in here.symbols.values():
        symbol.last_quote = here.now - 200
    prefix = path.format(select.rows)

    answer = select(here, f"{prefix}bid,{prefix}ask")

    assert answer["quote_freshness_reason"] == "quote_age_exceeds_live_threshold"
    for row in rows(answer):
        assert row["bid"] < row["ask"] and row["quote_as_of"] == "2026-12-22T15:27:00Z"
        assert {**answer, **row}["quote_usable_for_live_trading"] is False
    names_only = select(here, f"{prefix}symbol")
    assert [set(row) for row in rows(names_only)] == [{"symbol"}] * 4 and "quote_freshness_reason" not in names_only


def test_a_selection_from_a_scan_that_was_cut_off_says_so(market, select):
    """Three of four names looked like the whole result."""
    here = market()
    slow(here, 12.0)

    answer = select(here, f"{select.rows}.symbol")

    assert len(names(answer)) == 3 and codes(answer) == ["time_budget_exhausted"]
    if select.tool == "market_radar":
        assert answer["partial_failure"] is True
    else:
        assert answer["partial"] is True and answer["ranking_complete"] is False


@pytest.mark.parametrize("fields", ["data.symbol,data.spread_pct", "symbol,spread_pct"])
def test_fields_can_be_selected_from_an_empty_leaderboard(market, fields):
    """On weekends no forex pair can be ranked by its spread. The selection was called wrong instead."""
    raw = market("2026-12-19 12:00").leaders(rank_by="spread", category="forex")
    answer = shape_public_tool_output(raw, tool_name="symbols_top_markets", detail="compact", output_fields=fields)
    assert (answer["success"], answer["data"]) == (True, [])


def test_all_fields_of_full_rows_are_known_without_a_row(market):
    here = market(timeframe="D1")
    here.symbols["EURUSD"].trade_mode = 1  # SYMBOL_TRADE_MODE_LONGONLY
    asked = {"timeframe": "D1", "detail": "full"}
    empty = {"success": True, "data": []}
    for tool, raw in (("market_scan", here.scan(rank_by="gap_pct", **asked)), ("symbols_top_markets", here.leaders(rank_by="all", **asked))):
        fields = {name for row in rows(raw) for name in row}
        assert len(fields) > 40 and "allowed_direction" in fields
        unknown = {name for name in fields if _select_output_fields(empty, f"data.{name}", tool_name=tool) != empty}
        assert unknown == set()
