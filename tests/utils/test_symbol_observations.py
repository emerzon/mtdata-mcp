from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import patch

from mtdata.core.symbols import catalog
from mtdata.utils import mt5


def test_metadata_fallback_keeps_normalized_quote_time_on_server_clock(monkeypatch):
    monkeypatch.setattr(mt5, "_valid_cached_timestamp_mode", lambda *_: "server_clock")
    monkeypatch.setattr(mt5, "_server_epoch_to_utc", lambda t: t - 7200)
    info = SimpleNamespace(name="EURUSD", digits=5, time=1_704_110_400)
    with (
        patch.object(catalog, "create_mt5_gateway") as create,
        patch.object(catalog, "_ensure_symbol_ready"),
        patch.object(catalog, "resolve_broker_symbol_name", return_value="EURUSD"),
        patch.object(catalog, "resolve_quote_tick", return_value=(None, {})),
    ):
        create.return_value.symbol_info.return_value = info
        result = unwrap(catalog.symbols_describe)("EURUSD", detail="full")
    assert result["details"]["time_epoch"] == 1_704_110_400
