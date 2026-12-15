from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mtdata.services.data_service import candles


def _history(n=400):
    close = 100 + np.random.default_rng(21).normal(size=n).cumsum()
    return pd.DataFrame({
        "time": 1704067200 + np.arange(n) * 3600, "open": close - 0.1,
        "close": close, "high": close + 0.5, "low": close - 0.5, "tick_volume": 100,
    }).to_records(index=False)


@pytest.mark.parametrize("spec", ["psar", "hilo", "td_seq", "qqe(14)", "supertrend(7,3)"])
def test_inactive_indicator_legs_do_not_discard_candles_or_trigger_refetch(spec):
    rates = _history()
    with (
        patch.object(candles, "resolve_broker_symbol_name", return_value="TEST"),
        patch.object(candles, "get_symbol_info_cached", return_value=None),
        patch.object(candles, "_symbol_ready_guard", return_value=nullcontext((None, None))),
        patch.object(candles, "_fetch_rates_with_warmup", return_value=(rates, None)) as read,
        patch.object(candles, "_resolve_live_bar_reference_epoch", return_value=1800000000),
    ):
        result = candles.fetch_candles("TEST", indicators=spec, limit=50, time_as_epoch=True)
    assert result["success"], result
    assert [row["time"] for row in result["data"]] == list(rates["time"][-50:])
    read.assert_called_once()


def test_psar_missing_both_legs_is_still_incomplete_per_parameter_set():
    frame = pd.DataFrame({
        "psarl_a_dn": [1., np.nan, np.nan], "psars_a_dn": [np.nan, 2., np.nan],
        "psarl_b_dn": [np.nan, np.nan, 1.], "psars_b_dn": [1., 2., np.nan],
    })
    columns = list(frame.columns)
    assert candles._latest_indicator_values_missing(frame, columns)
    complete, dropped, missing = candles._drop_incomplete_indicator_rows(frame, columns)
    assert dropped == 1 and missing == ["psarl_a_dn", "psars_a_dn"]
    pd.testing.assert_frame_equal(complete, frame.iloc[:2])
