import pytest

from mtdata.core.radar import MarketRadarRequest, run_market_radar


@pytest.mark.parametrize("strict", [False, True])
def test_quote_exclusions_and_failed_evaluations_are_not_unknown_symbols(strict):
    scan = {
        "success": True,
        "data": [{"symbol": "OK"}],
        "failed_symbols": [{"symbol": "GAP", "reason": "Insufficient history"}],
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
            return {"success": True, "data": []}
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
