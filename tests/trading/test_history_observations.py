from types import SimpleNamespace
from unittest.mock import patch

from mtdata.core.trading import account
from mtdata.core.trading.requests import TradeHistoryRequest
from mtdata.utils import mt5


def test_history_converts_broker_seconds_and_milliseconds_exactly_once(monkeypatch):
    server = 1_704_110_400 + 3 * 3600
    deal = SimpleNamespace(
        ticket=1, symbol="TEST", time=server, time_msc=server * 1000 + 123, profit=1,
    )
    module = SimpleNamespace(history_deals_get=lambda *_: [deal], account_info=lambda: None)
    monkeypatch.setattr(mt5.MT5Adapter, "_module", lambda *_: module)
    monkeypatch.setattr(mt5, "_timestamp_mode_for_history_query", lambda *_: "server_clock")
    monkeypatch.setattr(mt5, "_valid_cached_timestamp_mode", lambda *_: "server_clock")
    monkeypatch.setattr(mt5, "_server_epoch_to_utc", lambda t: t - 3 * 3600)
    with (
        patch.object(account, "ensure_mt5_connection_or_raise"),
        patch.object(account, "_use_client_tz", return_value=False),
    ):
        result = account._run_trade_history_request(TradeHistoryRequest(detail="full", minutes_back=120))
    row = result["items"][0]
    assert row["fill_time"] == "2024-01-01T12:00:00Z"
    assert row["fill_time_msc"] == 1_704_110_400_123
