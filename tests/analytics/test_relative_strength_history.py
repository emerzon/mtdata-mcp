from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.analytics.engine_common import _rates
from mtdata.analytics.relative_strength import _peer_factors, rank_relative_strength
from mtdata.analytics.requests import MarketRelativeStrengthRequest
from mtdata.utils.time import bar_close_epoch


class HistoricalGateway:
    def __init__(self):
        self.cutoff = datetime(2025, 1, 15, 12, tzinfo=timezone.utc).timestamp()
        self.frames = {}
        for idx, symbol in enumerate(["EURUSD", "GBPUSD", "USDJPY"]):
            close = 100 * np.exp(np.cumsum(np.random.default_rng(idx).normal(.0001 * idx, .002, 240)))
            self.frames[symbol] = pd.DataFrame(
                {
                    "time": self.cutoff + (np.arange(240) - 220) * 3600,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "tick_volume": 100,
                }
            )
        self.symbol_info_tick = Mock(side_effect=AssertionError("Historical ranking must not query live quotes"))
        self.copy_rates_from_pos = Mock(side_effect=AssertionError("Historical ranking must not fetch latest history"))

    def symbols_get(self):
        return [SimpleNamespace(name=name, visible=True, path="Forex") for name in self.frames]

    def copy_rates_from(self, symbol, timeframe, end, count):
        frame = self.frames[symbol]
        return frame[frame.time <= end.timestamp()].tail(count)


def test_peers_use_only_same_interval_observations_and_exclude_own_extreme_move():
    returns = {
        "A": pd.Series([1e-17, 0.02], index=pd.MultiIndex.from_tuples([(1, 2), (2, 3)])),
        "B": pd.Series([500.0, 0.04], index=pd.MultiIndex.from_tuples([(1, 2), (2, 4)])),
        "C": pd.Series([3e-17, -0.03], index=pd.MultiIndex.from_tuples([(1, 2), (2, 3)])),
    }
    factors = _peer_factors(returns)
    assert factors["B"].iloc[0] == pytest.approx(2e-17, abs=0)
    assert pd.isna(factors["B"].iloc[1])
    assert factors["A"].iloc[1] == -0.03
    assert factors["C"].iloc[1] == 0.02


@pytest.mark.parametrize("cutoff", ["2025-01-15T12:00:00Z", "2025-01-15T12:30:00Z"])
def test_rankings_are_replayable_and_ignore_future_prices_and_live_quotes(cutoff):
    gateway = HistoricalGateway()
    request = MarketRelativeStrengthRequest(symbols="EURUSD,GBPUSD,USDJPY", as_of=cutoff, detail="full")
    before = rank_relative_strength(request, gateway)
    assert before["success"] is True
    assert before["status"] == "ranked"
    assert before["history_mode"] == "historical"
    assert before["quote_policy"] == "not_queried_historical"
    assert before["analysis_as_of"] == cutoff
    for frame in gateway.frames.values():
        frame.loc[frame.time >= gateway.cutoff, "close"] *= 10
    after = rank_relative_strength(request, gateway)
    assert before["rankings"] == after["rankings"]
    assert before["breadth"] == after["breadth"]
    assert all(row["spread_pct"] is None for row in before["rankings"])
    gateway.symbol_info_tick.assert_not_called()
    gateway.copy_rates_from_pos.assert_not_called()
    rates = _rates(gateway, "EURUSD", "H1", 100, end=cutoff)
    assert len(rates) == 100
    assert bar_close_epoch(float(rates.time.iloc[-1]), "H1") == gateway.cutoff


@pytest.mark.parametrize("kwargs,match", [
    ({"as_of": "invalid", "symbols": "EURUSD,GBPUSD"}, "valid date"),
    ({"as_of": "2999-01-01", "symbols": "EURUSD,GBPUSD"}, "future"),
    ({"as_of": "2025-01-01"}, "explicit symbols"),
    ({"as_of": "2025-01-01", "symbols": "EURUSD,GBPUSD", "max_spread_pct": .1}, "current quotes"),
])
def test_historical_controls_reject_unreproducible_filters(kwargs, match):
    with pytest.raises((ValueError, ValidationError), match=match):
        MarketRelativeStrengthRequest(**kwargs)


def test_cutoff_normalizes_utc_offset():
    request = MarketRelativeStrengthRequest(symbols="EURUSD,GBPUSD", as_of="2025-01-15T07:00:00-05:00")
    assert request.as_of == "2025-01-15T12:00:00Z"


@pytest.mark.parametrize(("cutoff", "expected_close"), [
    ("2025-01-14", "2025-01-15T00:00:00Z"),
    ("2025-01-14T23:59:59.999999Z", "2025-01-14T23:00:00Z"),
])
def test_historical_strength_distinguishes_calendar_close_from_precise_instant(cutoff, expected_close):
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,GBPUSD,USDJPY", as_of=cutoff, detail="full",
    ), HistoricalGateway())
    assert result["data_window"]["endpoint_alignment"]["latest_bar_close"] == expected_close


def test_broker_suffix_and_external_factor_do_not_consume_a_candidate_slot():
    gateway = HistoricalGateway()
    gateway.frames = {f"{name}.pro": frame for name, frame in gateway.frames.items()}
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="eurusd.PRO,gbpusd.pro,usdjpy.pro", benchmark="EURUSD.PRO",
        as_of="2025-01-15T12:00:00Z", max_symbols=2, detail="full",
    ), gateway)
    assert result["factor"]["source"] == "EURUSD.pro"
    assert {row["symbol"] for row in result["rankings"]} == {"GBPUSD.pro", "USDJPY.pro"}


def test_repeated_catalog_rows_do_not_consume_candidate_slots():
    gateway = HistoricalGateway()
    catalog = gateway.symbols_get()
    gateway.symbols_get = lambda: [catalog[0], *catalog]
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,GBPUSD", as_of="2025-01-15T12:00:00Z", max_symbols=2, detail="full",
    ), gateway)
    assert {row["symbol"] for row in result["rankings"]} == {"EURUSD", "GBPUSD"}


@pytest.mark.parametrize("benchmark", [None, "GBPUSD"])
def test_one_failed_history_read_is_isolated_unless_required_as_benchmark(benchmark):
    gateway = HistoricalGateway()
    provider = gateway.copy_rates_from

    def history(symbol, *args):
        if symbol == "GBPUSD":
            raise RuntimeError("feed unavailable")
        return provider(symbol, *args)

    gateway.copy_rates_from = history
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,GBPUSD,USDJPY", benchmark=benchmark, as_of="2025-01-15T12:00:00Z", detail="full",
    ), gateway)
    if benchmark:
        assert result["error_code"] == "benchmark_history_unavailable"
        skipped = result["skipped"]
    else:
        assert {row["symbol"] for row in result["rankings"]} == {"EURUSD", "USDJPY"}
        skipped = result["data_quality"]["skipped"]
    assert skipped[0]["symbol"] == "GBPUSD"
    assert skipped[0]["reason"] == "history read failed"


@pytest.mark.parametrize("observed", [121, 122])
def test_strength_requires_at_least_ninety_percent_of_requested_history(observed):
    gateway = HistoricalGateway()
    gateway.frames["GBPUSD"] = gateway.frames["GBPUSD"].iloc[220 - observed:220]
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,GBPUSD,USDJPY", as_of="2025-01-15T12:00:00Z", detail="full",
    ), gateway)
    assert result["data_window"]["requested"]["lookback_bars"] == 135
    assert ("GBPUSD" in {row["symbol"] for row in result["rankings"]}) is (observed >= 122)


@pytest.mark.parametrize("volume", [None, True, -1, 1.5, np.nan, np.inf, "bad", 0, 2**53 + 1, 2**63])
def test_relative_strength_tick_filter_needs_an_observed_exact_count(volume):
    gateway = HistoricalGateway()
    gateway.frames["EURUSD"]["tick_volume"] = volume
    request = MarketRelativeStrengthRequest(
        symbols="EURUSD", benchmark="GBPUSD", as_of="2025-01-15T12:00:00Z", detail="full",
    )
    expected = volume if type(volume) is int and 0 <= volume < 2**63 else None
    result = rank_relative_strength(request, gateway)
    assert result["rankings"][0]["tick_volume"] == expected
    filtered = rank_relative_strength(request.model_copy(update={"min_tick_volume": expected or 0}), gateway)
    if expected is None:
        assert filtered["empty_reason"] == "tick_volume_unavailable"
    else:
        assert filtered["status"] == "compared"


@pytest.mark.parametrize(("bid", "ask", "age", "reason"), [
    (True, 1.00001, 0, "spread_unavailable"),
    (1.0, 1.00001, 3600, "spread_unavailable"),
    (1e308, 1.1e308, 0, "spread_filter"),
    (1.0, 1.00001, 0, None),
])
def test_explicit_spread_filter_requires_a_current_two_sided_quote(monkeypatch, bid, ask, age, reason):
    gateway = HistoricalGateway()
    monkeypatch.setattr("mtdata.utils.market_metadata.closed_session_context", lambda *_, **kw: None)
    monkeypatch.setattr(
        "mtdata.analytics.relative_strength._rates",
        lambda _, symbol, tf, count, **kw: gateway.frames[symbol].tail(count),
    )
    gateway.symbol_info_tick = lambda _: SimpleNamespace(
        bid=bid, ask=ask, time=datetime.now(timezone.utc).timestamp() - age,
    )
    request = MarketRelativeStrengthRequest(symbols="EURUSD,GBPUSD", detail="full")
    baseline = rank_relative_strength(request, gateway)
    assert baseline["universe_size"] == 2
    filtered = rank_relative_strength(request.model_copy(update={"max_spread_pct": 0.1}), gateway)
    assert filtered.get("empty_reason") == reason
    assert filtered["universe_size"] == (0 if reason else 2)


def test_rank_stability_replays_each_past_fit_without_the_latest_shock():
    gateway = HistoricalGateway()
    frame = gateway.frames["EURUSD"]
    frame.loc[frame.index == 219, ["open", "high", "low", "close"]] *= 1.2

    def replay(offset):
        cutoff = datetime.fromtimestamp(gateway.cutoff - offset * 3600, tz=timezone.utc)
        result = rank_relative_strength(MarketRelativeStrengthRequest(
            symbols="EURUSD,GBPUSD,USDJPY", as_of=cutoff.isoformat(), detail="full",
            horizons=[5, 15], weights=[0.5, 0.5], volatility_lookback=20,
        ), gateway)
        return {row["symbol"]: row for row in result["rankings"]}

    history = [replay(offset) for offset in (0, 5, 10)]
    for symbol, row in history[0].items():
        ranks = [snapshot[symbol]["rank"] for snapshot in history]
        assert row["temporal_rank_stability"] == pytest.approx(1 - np.std(ranks) / 2)


def test_short_factor_overlap_cannot_pass_as_long_momentum():
    gateway = HistoricalGateway()
    frame = gateway.frames["GBPUSD"]
    frame.loc[frame.index < 170, "time"] -= 3600 * 500
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,GBPUSD", as_of="2025-01-15T12:00:00Z", horizons=[80],
        weights=[1], volatility_lookback=20,
    ), gateway)
    assert result["empty_reason"] == "insufficient_factor_alignment"
    assert result["empty_reason_details"]["required_aligned_observations"] == 80


@pytest.mark.parametrize("benchmark", [None, "GBPUSD"])
def test_strength_factor_matches_return_start_and_end_across_market_gaps(benchmark):
    gateway = HistoricalGateway()
    gateway.frames["GBPUSD"] = gateway.frames["GBPUSD"].drop(index=215)
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,GBPUSD", benchmark=benchmark, as_of="2025-01-15T12:00:00Z", detail="full",
    ), gateway)
    row = next(item for item in result["rankings"] if item["symbol"] == "EURUSD")
    assert row["data_window"]["aligned_observations"] == 132
    prices = gateway.frames["EURUSD"]["close"]
    expected = np.log(prices.loc[214] / prices.loc[212]) + np.log(prices.loc[219] / prices.loc[216])
    assert row["raw_momentum"]["5"] == pytest.approx(expected)


def test_breadth_uses_representable_means_when_price_sums_overflow():
    gateway = HistoricalGateway()
    prices = np.linspace(1e307, 1.5e307, 240)
    for field in ("open", "high", "low", "close"):
        gateway.frames["EURUSD"][field] = prices
    with np.errstate(over="raise"):
        result = rank_relative_strength(MarketRelativeStrengthRequest(
            symbols="EURUSD,GBPUSD,USDJPY", as_of="2025-01-15T12:00:00Z", detail="full",
        ), gateway)
    row = next(item for item in result["rankings"] if item["symbol"] == "EURUSD")
    assert row["above_sma20"] is True
    assert row["above_sma50"] is True


def test_one_remaining_candidate_is_a_comparison_not_a_tied_cross_section():
    gateway = HistoricalGateway()
    gateway.frames["USDJPY"]["tick_volume"] = 20
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD,USDJPY", benchmark="GBPUSD", min_tick_volume=50,
        as_of="2025-01-15T12:00:00Z", detail="full",
    ), gateway)
    assert result["status"] == "compared"
    assert result["breadth"]["status"] == "not_applicable_pairwise"
    assert result["rankings"][0]["symbol"] == "EURUSD"
    assert result["rankings"][0]["temporal_rank_stability"] is None


def test_stale_benchmark_prevents_pairwise_ranking():
    gateway = HistoricalGateway()
    gateway.frames["GBPUSD"] = gateway.frames["GBPUSD"].iloc[:215]
    result = rank_relative_strength(MarketRelativeStrengthRequest(
        symbols="EURUSD", benchmark="GBPUSD", as_of="2025-01-15T12:00:00Z",
    ), gateway)
    assert result["status"] == "incomparable"
    assert result["leaders"] == []
    assert result["data_window"]["endpoint_alignment"]["lagging_symbols"] == ["GBPUSD"]
