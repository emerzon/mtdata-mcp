from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from mtdata.analytics import microstructure


@pytest.mark.parametrize("offset", [None, -600, 300])
def test_reconciliation_does_not_reuse_a_bad_timestamp_or_borrow_the_raw_epoch(offset):
    now = 1704110400
    row = pd.Series({"bid": 100, "ask": 100, "spread_quality": "locked", "epoch": now - 1})
    tick = SimpleNamespace(bid=100, ask=101, time=now + offset if offset is not None else None)
    with patch.object(microstructure, "resolve_quote_tick", return_value=(tick, {})):
        result = microstructure._microstructure_latest_quote(
            Mock(), "EURUSD", row, reconcile_live_quote=True, now_epoch=now, point=0.01,
        )
    assert not result["reconciled"]
    assert result["spread_quality"] == "locked"
    assert result["epoch"] == now - 1
