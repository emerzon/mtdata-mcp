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
