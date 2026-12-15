from unittest.mock import patch

from mtdata.core.trading import account
from mtdata.core.trading.requests import TradeJournalAnalyzeRequest


def _journal(*rows, **options):
    history = [
        {"symbol": "EURUSD", "position_ticket": 17, "deal_ticket": i, "deal_effect": "close", **row}
        for i, row in enumerate(rows, start=1)
    ]
    with patch.object(account, "_run_trade_history_request", return_value={"success": True, "items": history}):
        return account._run_trade_journal_request(TradeJournalAnalyzeRequest(detail="full", **options))


def test_zero_gross_profit_is_defined_when_realized_losses_exist():
    result = _journal({"profit": -10}, {"profit": 0})
    assert result["summary"]["profit_factor"] == 0
    assert "profit_factor_note" not in result["summary"]
    assert result["breakdowns"]["by_symbol"][0]["profit_factor"] == 0
    assert _journal({"profit": 10})["summary"]["profit_factor"] is None
