"""What short answers of the scan tools say, and what they leave out. Two thirds of them were repeated status texts."""

import json

import pytest

from mtdata.core._mcp_tools import shape_public_tool_output

from ._market import ALL, codes, names, rows

TOOLS = {
    "market_scan": lambda here, **more: here.scan(symbols=ALL, **more),
    "symbols_top_markets": lambda here, **more: here.leaders(**more),
    "market_radar": lambda here, **more: here.radar(symbols=ALL, **more),
}
STATES = {"asset_class", "bar_stale", "quote_freshness_reason", "quote_source_state", "quote_stale", "spread_quality"}


@pytest.fixture(params=TOOLS)
def ask(request):
    """Ask one of the tools, and return its answer as clients get it."""

    def answer(here, detail="compact", **more):
        return shape_public_tool_output(TOOLS[request.param](here, detail=detail, **more), tool_name=request.param, detail=detail)

    answer.tool = request.param
    return answer


def test_what_is_normal_is_not_mentioned(market, ask):
    here = market("2026-12-22 15:30:20")  # All markets are open.
    answer = ask(here)

    assert len(rows(answer)) == 4
    for row in rows(answer):
        assert row.keys() & STATES <= {"asset_class"}
        assert {"symbol", "bar_close", "bid", "ask", "spread_pct", "price_change_pct", "usual_change_pct", "live_price_change_pct"} <= row.keys()
    assert not answer.keys() & {
        "units", "ranking_policy", "ranking_basis", "price_change_basis", "stale_rows", "unsafe_quote_rows", "quote_eligibility",
        "ranking_complete", "message", "summary", "group",
    }
    assert answer["bar_as_of"] == "2026-12-22T14:00:00Z" and all("time" not in row for row in rows(answer))


def test_what_holds_for_all_rows_is_said_once(market, ask):
    """On weekends, five columns repeated for each symbol that its market is closed."""
    here = market("2026-12-19 12:00")
    del here.symbols["BTCUSD"]
    answer = ask(here)

    assert answer["quote_freshness_reason"] == "market_closed"
    assert all("quote_freshness_reason" not in row for row in rows(answer)) and len(rows(answer)) == 3
    assert (answer["unsafe_quote_rows"], answer["session_status"]) == (3, "closed_weekend")
    assert "market_closed" in codes(answer) and "data_stale" not in codes(answer)
    if ask.tool != "market_radar":  # The Web UI reads it from each row.
        assert answer["quote_usable_for_live_trading"] is False


@pytest.mark.parametrize("trouble, field, normal", [
    (lambda here: vars(here.symbols["EURUSD"]).update(last_quote=here.now - 200), "quote_freshness_reason", {"live_quote"}),
    (lambda here: vars(here.symbols["EURUSD"]).update(last_quote=here.now - 200), "quote_usable_for_live_trading", {True}),
    (lambda here: here.bars.update({("EURUSD", 16385): here.known("EURUSD", "H1")[:-8]}), "bar_stale", {False}),
])
def test_one_row_that_differs_is_not_hidden(market, ask, trouble, field, normal):
    here = market("2026-12-22 03:00:20")
    del here.symbols["TSLA.NAS"]
    trouble(here)
    answer = ask(here)

    values = {row["symbol"]: row[field] for row in rows(answer)}
    assert values.pop("EURUSD") not in normal and set(values.values()) == normal
    assert field not in answer


def test_each_row_has_the_time_of_its_bar_if_they_differ(market, ask):
    answer = ask(market("2026-12-22 23:30"))  # The stock exchange has closed at 21:00.
    assert {row["symbol"]: row["time"] for row in rows(answer)}.items() >= {
        "TSLA.NAS": "2026-12-22T20:00:00Z", "BTCUSD": "2026-12-22T22:00:00Z",
    }.items()
    assert answer["bar_rank_comparable"] is False and "bar_as_of" not in answer


def test_a_radar_row_has_what_the_web_ui_reads(market):
    answer = shape_public_tool_output(market().radar(symbols=ALL), tool_name="market_radar", detail="compact")
    for row in answer["rows"]:
        assert {
            "symbol", "mid", "bar_close", "price_change_pct", "live_price_change_pct", "quote_not_live_ready",
            "quote_usable_for_live_trading",
        } <= row.keys()
    assert answer["rows"][0]["spread_pips"] == 1.0 and answer["rank_by"] == "watchlist"


def test_an_unknown_symbol_is_named_in_one_list_and_one_warning(market):
    """It stood in four lists and three warnings."""
    here = market()
    for tool, answer in (("market_scan", here.scan(symbols="EURUSD,NOPE")), ("market_radar", here.radar(symbols="EURUSD,NOPE"))):
        short = shape_public_tool_output(answer, tool_name=tool, detail="compact")
        assert short["missing_symbols"] == ["NOPE"] and short["partial_failure"] is True and "message" not in short
        assert "symbols_not_found" in codes(short) and json.dumps(short).count("NOPE") == 2


@pytest.mark.parametrize("change, shown", [(0.123456, 0.1235), (-0.00123456, -0.00123), (12.3456789, 12.3457)])
def test_percentages_are_as_long_as_they_are_worth(market, change, shown):
    here = market()
    here.closes("EURUSD", "H1", 100_000.0, 100_000.0 * (1 + change / 100))
    assert rows(here.scan(symbols="EURUSD"))[0]["price_change_pct"] == shown
    assert rows(here.scan(symbols="EURUSD", detail="full"))[0]["price_change_pct"] == pytest.approx(change, abs=1e-6)


def test_the_name_of_a_ranking_says_by_what_and_in_which_order(market):
    here = market()
    answer = shape_public_tool_output(here.scan(rank_by="price_change_pct", rank_order="asc"), tool_name="market_scan", detail="compact")
    assert answer["ranking"] == "lowest_price_change_pct" and not answer.keys() & {"rank_by", "rank_order"}
    radar = shape_public_tool_output(here.radar(symbols=ALL, rank_by="rsi", rank_order="asc"), tool_name="market_radar", detail="compact")
    assert (radar["rank_by"], radar["rank_order"]) == ("rsi", "asc")


def test_symbols_without_a_usable_quote_are_counted_by_reason(market):
    here = market("2026-12-19 12:00")
    answer = shape_public_tool_output(here.scan(symbols=ALL, rank_by="spread"), tool_name="market_scan", detail="compact")
    assert names(answer) == ["BTCUSD"]
    assert answer["quote_eligibility"]["excluded_reasons"] == {"market_closed": 3}


@pytest.mark.parametrize("now", ["2026-12-22 15:30:20", "2026-12-19 12:00"])
def test_short_answers_are_short(market, ask, now):
    """Ten rows had 8,600 characters in market_scan, and 15 rows of the radar 10,500."""
    here = market(now)
    for number in range(8):
        here.add(f"EUR{number}", path="Forex\\Minors", hours="forex")
        here.bars[f"EUR{number}", 16385] = here.bars["EURUSD", 16385]
    symbols = {} if ask.tool == "symbols_top_markets" else {"symbols": ",".join(here.symbols)}
    raw = {"market_scan": here.scan, "symbols_top_markets": here.leaders, "market_radar": here.radar}[ask.tool](**symbols)
    short = shape_public_tool_output(raw, tool_name=ask.tool, detail="compact")
    assert len(rows(short)) == (12 if ask.tool == "market_radar" else 10)
    assert len(json.dumps(short)) < 420 * len(rows(short)) + 900


def test_the_full_answer_keeps_everything(market, ask):
    here = market()
    answer = ask(here, detail="full")
    assert all(row.keys() >= {"symbol", "quote_age_seconds", "quote_stale", "bar_stale", "time"} for row in rows(answer))
    assert {"meta"} <= answer.keys()
    assert answer.keys() >= ({"ranking_policy", "price_change_basis"} if ask.tool != "symbols_top_markets" else {"sampling_window"})
