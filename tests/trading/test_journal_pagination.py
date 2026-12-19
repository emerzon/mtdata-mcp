import pytest

from mtdata.core.trading import account
from mtdata.core.trading.requests import TradeJournalAnalyzeRequest


@pytest.mark.parametrize("limit", [250, 251, 500])
def test_journal_counts_all_exits_with_bounded_history_pages(monkeypatch, limit):
    rows = [
        {"ticket": i, "symbol": "EURUSD", "entry": "Out", "type": "Sell", "profit": 2.0,
         "volume": 0.1, "time": "2025-01-02 12:00"}
        for i in range(1, 601)
    ]
    pages = []

    def history(request):
        pages.append(request.limit)
        start = int(request.cursor or 0)
        end = start + request.limit
        return {
            "success": True, "items": rows[start:end], "currency": "USD",
            "pagination": {"total": 600, "has_more": end < 600, "next_cursor": str(end)},
        }

    monkeypatch.setattr(account, "_run_trade_history_request", history)
    result = account._run_trade_journal_request(TradeJournalAnalyzeRequest(
        start="2025-01-01", end="2025-01-03", limit=limit, detail="full",
    ))
    assert len(pages) >= 2 and max(pages) <= 500
    assert result["summary"]["closed_deals"] == 600
    assert result["summary"]["net_pnl"] == 1200
    assert len({item["deal_ticket"] for item in result["items"]}) == limit
