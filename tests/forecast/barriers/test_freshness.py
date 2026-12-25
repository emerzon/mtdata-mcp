"""Age of the bars and of the quote behind an answer."""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest

from mtdata.bootstrap.settings import mt5_config
from mtdata.forecast.barriers_shared import (
    _format_barrier_epoch,
    _history_freshness_context,
    _live_reference_time_context,
    _symbol_price_precision,
)


def _epoch(*parts):
    return datetime(*parts, tzinfo=timezone.utc).timestamp()


def test_barrier_history_freshness_keeps_absolute_weekend_staleness():
    frame = pd.DataFrame({"time": [_epoch(2026, 6, 5, 20)]})
    result = _history_freshness_context(frame, "H1", symbol="EURUSD", now_epoch=_epoch(2026, 6, 6, 12))
    assert result["data_stale"] is True
    assert result["history_policy_ok"] is False
    assert "usable_for_live_trading" not in result
    assert result["market_status_reason"] == "weekend"
    assert result["freshness"].startswith("closed weekend, data ")


def test_on_a_monday_the_daily_bar_of_friday_is_the_newest_one(monkeypatch):
    """All Monday long, the tools said that it was too old for a live trade."""
    monkeypatch.setattr(mt5_config, "server_tz_name", "America/New_York+7")
    frame = pd.DataFrame({"time": [_epoch(2026, 12, 17, 22)]})
    monday, tuesday = (
        _history_freshness_context(frame, "D1", symbol="EURUSD", now_epoch=_epoch(2026, 12, day, 10)) for day in (21, 22)
    )
    assert (monday["data_stale"], monday["history_policy_ok"]) == (False, True)
    assert (tuesday["data_stale"], tuesday["history_policy_ok"]) == (True, False)


def test_barrier_history_age_uses_completed_bar_end():
    bar_open = _epoch(2026, 7, 14, 15)
    frame = pd.DataFrame({"time": [bar_open]})
    result = _history_freshness_context(frame, "H1", symbol="EURUSD", now_epoch=_epoch(2026, 7, 14, 16, 25))
    assert result["history_last_bar_open_epoch"] == bar_open
    assert result["last_bar_open"] == result["history_last_bar_open"]
    assert result["data_as_of_epoch"] == bar_open + 3600
    assert result["data_as_of"] == result["last_observation_close_time"]
    assert result["data_as_of"] != result["history_last_bar_open"]
    assert result["history_window"]["end"] == result["data_as_of"]
    assert result["last_observation_close_epoch"] == bar_open + 3600
    assert result["data_freshness_seconds"] == 25 * 60
    assert result["data_stale"] is False
    assert result["freshness_basis"] == "last_completed_bar_close"


def test_barrier_reference_takes_a_missing_side_from_the_tick_stream():
    now = _epoch(2026, 8, 13, 12, 56)
    cached = {"time_msc": int(now * 1000), "bid": 1.15316, "ask": 0.0}
    streamed = {"time_msc": int((now - 1.0) * 1000), "bid": 1.15316, "ask": 1.15318}
    with (
        patch("mtdata.utils.mt5.mt5.symbol_info_tick", return_value=cached),
        patch("mtdata.utils.mt5.mt5.copy_ticks_range", return_value=[streamed]),
    ):
        result = _live_reference_time_context("EURUSD", now_epoch=now)
    assert result["reference_quote_source"] == "mt5.copy_ticks_range"
    assert result["reference_price_time_epoch"] == now - 1.0
    assert result["reference_freshness_state"] == "live"
    assert result["reference_usable_for_live"] is True
    assert result["reference_spread_quality"] == "two_sided"
    assert (result["reference_bid"], result["reference_ask"]) == (1.15316, 1.15318)
    assert result["reference_spread_pct"] == pytest.approx((1.15318 - 1.15316) / ((1.15318 + 1.15316) / 2.0) * 100.0)


@pytest.mark.parametrize("missing", [0.0, None, float("nan")])
def test_a_side_without_a_price_is_no_quote(missing):
    now = _epoch(2026, 8, 13, 12, 56)
    tick = {"time_msc": int(now * 1000), "bid": 1.15, "ask": missing}
    with (
        patch("mtdata.utils.mt5.mt5.symbol_info_tick", return_value=tick),
        patch("mtdata.utils.mt5.mt5.copy_ticks_range", return_value=None),
    ):
        result = _live_reference_time_context("EURUSD", now_epoch=now)
    assert result["reference_bid"] == 1.15 and result["reference_ask"] is None
    assert result["reference_usable_for_live"] is False


def test_barrier_history_uses_utc_across_client_zones():
    with patch("mtdata.utils.time._resolve_client_tz", return_value=timezone(timedelta(hours=-6))):
        assert _format_barrier_epoch(3600) == "1970-01-01T01:00Z"


def test_barrier_symbol_price_precision_reads_cached_digits(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("mtdata.utils.mt5.get_symbol_info_cached", lambda symbol: SimpleNamespace(digits=5))
    assert _symbol_price_precision("EURUSD") == 5
