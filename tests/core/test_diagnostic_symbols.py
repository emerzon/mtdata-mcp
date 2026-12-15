from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.core import diagnostics


@pytest.mark.parametrize("symbol", ["eurusd", "EUR/USD", "EUR.USD", "EURUSD.a"])
def test_diagnostics_resolve_symbols_before_fetching_and_preserve_identity(symbol):
    expected = "EURUSD.a" if symbol.endswith(".a") else "EURUSD"
    with (
        patch("mtdata.utils.mt5.mt5.symbols_get", return_value=[SimpleNamespace(name="EURUSD"), SimpleNamespace(name="EURUSD.a")]),
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None) as ready,
        patch.object(diagnostics, "_mt5_copy_rates_from", return_value=[{"time": 0, "close": 1.0}, {"time": 3600, "close": 1.1}]) as fetch,
    ):
        frame, error = diagnostics._fetch_diagnostic_bars(symbol, "H1", 2)
    assert error is None
    ready.assert_called_once_with(expected, gateway=None, require_tick=False)
    assert fetch.call_args.args[0] == expected
    metadata = diagnostics._diagnostic_history_metadata(frame, timeframe="H1", include_incomplete=False)
    assert metadata["symbol"] == expected
    assert metadata.get("symbol_input") == (symbol if symbol != expected else None)


def test_diagnostics_preserve_unresolved_symbol_error():
    with (
        patch.object(diagnostics, "resolve_public_symbol", return_value=("MISSING", None)),
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value="Symbol MISSING not found"),
        patch.object(diagnostics, "_mt5_copy_rates_from") as fetch,
    ):
        _, error = diagnostics._fetch_diagnostic_bars("MISSING", "H1", 2)
    assert error == "Symbol MISSING not found"
    fetch.assert_not_called()


def test_diagnostics_use_the_history_symbol_for_precision_and_session_economics():
    frame = pd.DataFrame({"time": np.arange(120) * 3600, "close": np.linspace(100, 110, 120)})
    frame.attrs.update(symbol="BTCUSD", symbol_input="ALIAS")
    with (
        patch.object(diagnostics, "create_mt5_gateway") as gateway,
        patch.object(diagnostics, "_fetch_diagnostic_bars", return_value=(frame, None)),
    ):
        gateway.return_value.symbol_info.return_value = SimpleNamespace(digits=3)
        outliers = diagnostics.outliers_detect.__wrapped__("ALIAS", score_fields="return")
        cone = diagnostics.volatility_term_structure.__wrapped__("ALIAS", horizons="2")
    gateway.return_value.symbol_info.assert_called_once_with("BTCUSD")
    assert outliers["price_precision"] == 3
    assert cone["symbol"] == "BTCUSD" and cone["symbol_input"] == "ALIAS"
    assert cone["sessions_per_year"] == 365
    assert cone["annualization_basis"] == "365_calendar_days_24h_crypto"


def test_diagnostic_history_orders_numeric_epochs_and_keeps_last_revision():
    rows = [
        {"time": "7200", "close": 1}, {"time": 3600, "close": 2},
        {"time": 7200, "close": 3}, {"time": float("-inf"), "close": 4},
        {"time": "invalid", "close": 5}, {"time": 10800, "close": 6},
    ]
    with (
        patch.object(diagnostics, "resolve_public_symbol", return_value=("TEST", None)),
        patch("mtdata.utils.mt5._ensure_symbol_ready", return_value=None),
        patch.object(diagnostics, "_mt5_copy_rates_from", return_value=rows),
    ):
        frame, error = diagnostics._fetch_diagnostic_bars("TEST", "H1", 10, as_of="1970-01-01T03:00Z")
        _, empty = diagnostics._fetch_diagnostic_bars("TEST", "H1", 10, as_of="1970-01-01T00:30Z")
    assert error is None
    assert frame["close"].tolist() == [2, 3]
    assert empty["error_code"] == "insufficient_data"
