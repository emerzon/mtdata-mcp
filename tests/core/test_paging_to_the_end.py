"""Whoever follows ``pagination`` as documented gets every row once, at every detail level."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests.core._terminal import Terminal, connect, json_answer

_mt5_stub = Terminal()

SYMBOL = "XRPUSD"
CORE = {"offset", "limit", "returned", "has_more", "total"}
NOW = datetime.now(timezone.utc)


def ago(**time):
    return (NOW - timedelta(**time)).strftime("%Y-%m-%dT%H:%M:%SZ")


# The arguments with a small page, and the rows of the answer.
TOOLS = {
    "tools_list": ({"category": "trading", "limit": 6}, "tools"),
    "indicators_list": ({"category": "trend", "limit": 9}, "data"),
    "denoise_list_methods": ({"limit": 12}, "methods"),
    "forecast_list_methods": ({"limit": 30}, "methods"),
    "forecast_list_library_models": ({"library": "native", "limit": 9}, "models"),
    "symbols_list": ({"limit": 2}, "data"),
    "market_scan": ({"limit": 2}, "data"),
    "market_radar": ({"symbols": "XRPUSD,ETHUSD,BTCUSD", "limit": 2}, "rows"),
    "temporal_analyze": ({"symbol": SYMBOL, "limit": 3}, "groups"),
    "data_fetch_candles": ({"symbol": SYMBOL, "start": ago(hours=6), "end": ago(hours=1), "limit": 2}, "data"),
    "data_fetch_ticks": ({"symbol": SYMBOL, "start": ago(minutes=9), "end": ago(minutes=8), "limit": 5}, "data"),
    "trade_get_open": ({"limit": 1}, "items"),
    "trade_get_pending": ({"limit": 1}, "items"),
    "trade_history": ({"limit": 9}, "items"),
}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
@pytest.mark.parametrize("name", TOOLS)
def test_the_documented_paging_reaches_the_last_row(name, detail):
    arguments, rows_name = TOOLS[name]
    rows, following, pages = [], {}, 0
    while True:
        answer = json_answer(name, **{**arguments, **following, "detail": detail})
        page = answer["pagination"]
        rows += answer[rows_name]
        pages += 1
        assert CORE <= page.keys()
        assert page["returned"] == len(answer[rows_name])
        assert not {"total_count", "has_more", "next_cursor"} & answer.keys()
        if not page["has_more"]:
            break
        assert ("next_offset" in page) != ("next_cursor" in page)
        following = {"offset": page["next_offset"]} if "next_offset" in page else {"cursor": page["next_cursor"]}
        assert pages < 20

    assert pages > 1
    assert page["total"] in (None, len(rows))
    assert len({str(row) for row in rows}) == len(rows)


def test_a_page_of_the_history_does_not_repeat_its_period():
    answer = json_answer("trade_history", limit=9)

    assert answer["pagination"].keys() == CORE | {"next_cursor", "cursor_expires_at"}
    assert answer["period_start"] < answer["period_end"]


@pytest.mark.parametrize("name", ["trade_get_open", "trade_get_pending", "trade_history"])
def test_a_flat_account_has_an_empty_page(terminal, name):
    terminal.positions, terminal.orders, terminal.deals = [], [], []

    answer = json_answer(name)

    page = answer["pagination"]
    assert answer["items"] == []
    assert (page["returned"], page["has_more"], page["total"]) == (0, False, 0)
