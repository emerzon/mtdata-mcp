from math import log
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from mtdata.analytics import microstructure
from mtdata.analytics.requests import MarketMicrostructureRequest


def _analyze(offsets, *, detail="full", trade=False, sizes=None, point=0.01, quote=True):
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        symbol_info=lambda _: SimpleNamespace(point=point, digits=2),
        copy_ticks_range=lambda *args: [
            {"time_msc": 1704110400000 + offset, "time": 1704110400,
             "bid": 100 + i if quote else 0, "ask": 101 + i if quote else 0,
             "last": 101 + i if trade else 0, "flags": 24 if trade else 6,
             "volume_real": sizes[i] if sizes is not None else int(trade)}
            for i, offset in enumerate(offsets)
        ],
    )
    request = MarketMicrostructureRequest(
        symbol="TEST", start="2024-01-01T12:00:00Z", end="2024-01-01T12:00:10Z", detail=detail,
    )
    with patch.object(microstructure, "resolve_public_symbol", return_value=("TEST", None)):
        return microstructure.analyze_microstructure(request, gateway)


def test_subsecond_bucket_rates_match_observed_tick_duration():
    result = _analyze(range(1, 22))
    window = result["windows"][0]
    assert result["summary"]["duration_seconds"] == 0.02
    assert window["ticks_per_second"] == result["summary"]["ticks_per_second"] == 1000  # one per millisecond
    assert pd.Timestamp(window["end"]) - pd.Timestamp(window["start"]) == pd.Timedelta(milliseconds=20)


@pytest.mark.parametrize("point", [True, "bad", float("inf"), 1e-320])
def test_unusable_point_retains_absolute_spread_distribution(point):
    spread = _analyze(range(20), point=point, detail="compact")["summary"]["spread"]
    assert spread["unit"] == "absolute_price"
    assert spread["latest"] == spread["window_median"] == spread["recent_5m_median"] == 1


def test_trade_only_stream_does_not_imply_balanced_quote_revisions():
    result = _analyze(range(20), trade=True, quote=False)
    assert not result["method_applicability"]["quote_metrics"]
    assert result["summary"]["broker_quote_revision_imbalance"] is None
    assert result["summary"]["trade_count"] == 20


@pytest.mark.parametrize("ticks, available", [(20, False), (21, True)])
def test_impact_requires_twenty_signed_returns_not_twenty_ticks(ticks, available):
    result = _analyze(range(ticks), trade=True)
    summary = result["summary"]
    assert summary["feed_tier"] == "trade_volume"
    assert summary["volume_impact_observations"] == ticks - 1
    assert result["method_applicability"]["volume_impact_metrics"] is available
    assert ("broker_tick_signed_volume_impact_slope" in summary) is available


@pytest.mark.parametrize("size", [1e-250, 1e308])
def test_impact_and_vwap_scale_with_actual_broker_volume(size):
    result = _analyze(range(21), trade=True, sizes=[size] * 21)
    summary = result["summary"]
    assert result["method_applicability"]["volume_impact_metrics"]
    assert summary["vwap"] == 111
    assert summary["signed_volume_imbalance"] == pytest.approx(20 / 21)
    for key in ("broker_tick_signed_volume_impact_slope", "broker_tick_abs_return_per_real_volume"):
        assert summary[key] * size == pytest.approx(log(121 / 101) / 20)


def test_unsized_trade_contributes_price_but_no_impact_weight():
    sizes = [1.] * 22
    sizes[10] = 0
    summary = _analyze(range(22), trade=True, sizes=sizes)["summary"]
    assert summary["volume_impact_observations"] == 20
    assert summary["vwap"] == pytest.approx((sum(range(101, 123)) - 111) / 21)
    assert summary["broker_tick_signed_volume_impact_slope"] == pytest.approx(
        (log(122 / 101) - log(111 / 110)) / 20
    )


@pytest.mark.parametrize("detail", ["full", "compact"])
def test_simultaneous_updates_do_not_imply_an_observed_rate(detail):
    result = _analyze([100] * 20, detail=detail)
    assert result["summary"]["ticks_per_second"] is None
    assert result["data_quality"]["observed_duration_seconds"] == 0
    if detail == "full":
        assert result["windows"][0]["ticks_per_second"] is None


@pytest.mark.parametrize("offset", [None, -600, 300])
def test_reconciliation_does_not_reuse_a_bad_timestamp_or_borrow_the_raw_epoch(offset):
    now = 1704110400
    row = pd.Series({"bid": 100, "ask": 99, "spread_quality": "inverted", "epoch": now - 1})
    tick = SimpleNamespace(bid=100, ask=101, time=now + offset if offset is not None else None)
    with patch.object(microstructure, "resolve_quote_tick", return_value=(tick, {})):
        result = microstructure._microstructure_latest_quote(
            Mock(), "EURUSD", row, reconcile_live_quote=True, now_epoch=now, point=0.01,
        )
    assert not result["reconciled"]
    assert result["spread_quality"] == "inverted"
    assert result["epoch"] == now - 1
