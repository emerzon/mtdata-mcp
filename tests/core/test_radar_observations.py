import pytest

from mtdata.core.radar import MarketRadarRequest, run_market_radar


@pytest.mark.parametrize("blocker", [
    {"quote_timestamp_in_future": True}, {"send_path_tick_fresh": False},
    {"spread_valid": False}, {"spread_quality": "locked"},
])
def test_radar_honors_explicit_blockers_on_otherwise_ready_rows(blocker):
    row = {"symbol": "ABC", "quote_usable_for_live_trading": True, **blocker}
    result = run_market_radar(MarketRadarRequest(symbols="ABC"), call_section=lambda *_: {"data": [row]})
    assert result["unsafe_quote_rows"] == 1
    assert result["rows"][0]["quote_usable_for_live_trading"] is False


def test_web_watchlist_preserves_distinct_broker_cases_and_excluded_names(monkeypatch):
    from mtdata.core.web_api_radar import get_radar_response

    def caller(name, kwargs):
        assert kwargs["symbols"] == "Abc,abc,ABC,Ab-C,X.y,X-Y"
        return {
            "success": True,
            "data": [{"symbol": "ABC"}, {"symbol": "X.y"}, {"symbol": "abc"}],
            "symbol_aliases": {"X-Y": "X.y"},
            "ambiguous_symbols": {"Ab-C": ["ABC", "abc"]},
            "failed_symbols": [{"reason": "No bars", "count": 1, "symbols": ["Abc"]}],
            "meta": {"request": {"missing_symbols": []}},
        }

    monkeypatch.setattr("mtdata.core.radar._default_call_section", caller)
    result = get_radar_response(
        symbols="Abc,abc,ABC,Ab-C,X.y,X-Y,abc", timeframe="H1", rank_by="watchlist", limit=6,
    )
    assert [row["symbol"] for row in result["rows"]] == ["abc", "ABC", "X.y"]
    assert result["unavailable_symbols"] == ["Abc", "Ab-C"]
    assert result["ambiguous_symbols"] == {"Ab-C": ["ABC", "abc"]}


def test_radar_seed_keeps_case_distinct_leaders():
    def caller(name, kwargs):
        if name == "scan" and "EURUSD" in kwargs["symbols"]:
            return {"success": False, "error_code": "symbol_not_found", "details": {"missing_symbols": kwargs["symbols"].split(",")}}
        if name == "scan":
            assert kwargs["symbols"] == "abc,ABC"
        return {"success": True, "data": [{"symbol": "abc"}, {"symbol": "ABC"}]}

    result = run_market_radar(MarketRadarRequest(), call_section=caller)
    assert [row["symbol"] for row in result["rows"]] == ["abc", "ABC"]


@pytest.mark.parametrize("strict", [False, True])
def test_quote_exclusions_and_failed_evaluations_are_not_unknown_symbols(strict):
    scan = {
        "success": True,
        "data": [{"symbol": "OK"}],
        "failed_symbols": [{"reason": "Insufficient history", "count": 1, "symbols": ["GAP"]}],
        "meta": {"request": {"missing_symbols": []}},
        "quote_eligibility": {"excluded_symbols": 1},
        "ranking_complete": False,
    }
    radar = run_market_radar(
        MarketRadarRequest(symbols="OK,GAP,STALE", allow_partial=not strict),
        call_section=lambda *_: scan,
    )
    assert radar["success"] is not strict
    assert "missing_symbols" not in radar
    assert radar["unavailable_symbols"] == ["GAP", "STALE"]
    assert radar["failed_symbols"] == scan["failed_symbols"]
    assert radar["ranking_complete"] is False


def test_scanner_error_does_not_invent_missing_broker_names():
    result = run_market_radar(
        MarketRadarRequest(symbols="EURUSD,USDJPY"),
        call_section=lambda *_: {"success": False, "error_code": "mt5_connection_error"},
    )
    assert result["error_code"] == "mt5_connection_error"
    assert "missing_symbols" not in result


def test_seed_fallback_respects_requested_ranking_and_detail():
    calls = []

    def caller(name, kwargs):
        calls.append((name, kwargs))
        if len(calls) == 1:
            return {"success": False, "error_code": "symbol_not_found", "details": {"missing_symbols": kwargs["symbols"].split(",")}}
        return {"success": True, "data": [{"symbol": "Index.m"}]}

    result = run_market_radar(
        MarketRadarRequest(rank_by="price_change_pct", rank_order="asc", detail="full"),
        call_section=caller,
    )
    assert result["rows"][0]["symbol"] == "Index.m"
    assert [name for name, _ in calls] == ["scan", "top_markets", "scan"]
    assert calls[-1][1] == {**calls[0][1], "symbols": "Index.m", "limit": 1}


def test_failed_seed_scan_does_not_silently_replace_watchlist():
    def caller(name, kwargs):
        assert name == "scan"
        return {"success": False, "error_code": "market_scan_incomplete"}

    result = run_market_radar(MarketRadarRequest(), call_section=caller)
    assert result["error_code"] == "market_scan_incomplete"


@pytest.mark.parametrize("offset, unsafe", [(0, 1), (1, 0), (2, 0)])
def test_paged_radar_distinguishes_watchlist_and_returned_freshness(offset, unsafe):
    scan = {"data": [
        {"symbol": "A", "quote_stale": True, "bar_stale": True},
        {"symbol": "B", "quote_usable_for_live_trading": True},
    ]}
    result = run_market_radar(
        MarketRadarRequest(symbols="A,B", limit=1, offset=offset), call_section=lambda *_: scan,
    )
    assert result["unsafe_quote_rows"] == 1
    assert result["freshness_scope"] == "ranked_watchlist"
    assert result["page_freshness"] == {
        "unsafe_quote_rows": unsafe, "stale_bar_rows": unsafe, "stale_rows": unsafe,
    }
