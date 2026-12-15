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


def test_incomplete_exits_consume_entry_costs_without_becoming_losses():
    result = _journal(
        {"deal_effect": "open", "commission": -3, "volume": 3},
        {"fee": -1, "volume": 1},
        {"profit": 10, "volume": 1, "swap": float("inf")},
        {"profit": 5, "volume": 1},
    )
    assert result["excluded_exits_missing_pnl"] == 2
    assert result["sample_size"] == 1
    assert result["summary"]["net_pnl"] == 4
    assert result["summary"]["win_rate"] == 1
    assert "Excluded 2" in result["warnings"][0]
    assert _journal({"commission": -1}, check_only=True)["sample_size"] == 0
    assert _journal({"commission": -1})["summary"]["net_pnl"] is None


def test_large_journal_limit_fetches_multiple_history_pages():
    rows = [{"ticket": i, "symbol": "EURUSD", "deal_effect": "close", "profit": 1} for i in range(1, 604)]

    def history(request):
        start = int(request.cursor or 0)
        stop = start + request.limit
        return {
            "success": True, "items": rows[start:stop],
            "pagination": {"has_more": stop < len(rows), "next_cursor": str(stop), "total": len(rows)},
        }

    with patch.object(account, "_run_trade_history_request", side_effect=history) as fetch:
        result = account._run_trade_journal_request(TradeJournalAnalyzeRequest(detail="full", limit=600))
    assert fetch.call_count >= 2
    assert len(result["items"]) == 600
    assert result["sample_size"] == result["summary"]["net_pnl"] == 603


def test_journal_stops_on_multi_page_cursor_cycle():
    pages = [
        {"items": [{"deal_ticket": ticket}], "pagination": {"has_more": True, "next_cursor": cursor}}
        for ticket, cursor in enumerate(["a", "b", "a"])
    ]
    with patch.object(account, "_run_trade_history_request", side_effect=pages):
        result = account._run_trade_journal_request(TradeJournalAnalyzeRequest())
    assert result["error_code"] == "trade_history_pagination_stalled"
    assert "summary" not in result


def test_scaled_entry_does_not_charge_an_earlier_exit():
    history = [
        {"deal_effect": "open", "volume": 2, "commission": -2},
        {"profit": 10, "volume": 1},
        {"deal_effect": "open", "volume": 1, "commission": -5},
        {"profit": 10, "volume": 2},
    ]
    result = _journal(*history)
    assert [row["net_pnl"] for row in result["items"]] == [9, 4]
    assert _journal(*history, deal_ticket=4)["summary"]["net_pnl"] == 4


def test_partial_exit_costs_conserve_cents_across_descending_pages():
    rows = [
        {"deal_ticket": ticket, "position_ticket": 5, "symbol": "EURUSD", "deal_effect": "close",
         "volume": 1, "profit": 1}
        for ticket in (4, 3, 2)
    ]
    rows.append({"deal_ticket": 1, "position_ticket": 5, "symbol": "EURUSD", "deal_effect": "open",
                 "volume": 3, "commission": -1, "fee": 0})
    pages = [
        {"items": rows[:2], "order": "desc", "pagination": {"has_more": True, "next_cursor": "2"}},
        {"items": rows[2:], "order": "desc"},
    ]
    with patch.object(account, "_run_trade_history_request", side_effect=pages):
        result = account._run_trade_journal_request(TradeJournalAnalyzeRequest(detail="full"))
    assert result["summary"]["net_pnl"] == 2
    assert [row["entry_costs"] for row in result["items"]] == [-0.33, -0.34, -0.33]
    assert result["entry_cost_coverage"]["entry_costs_included"] == -1
