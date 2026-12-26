"""The strategy backtest trades at the next open and pays real costs."""

from datetime import datetime, timezone
from inspect import unwrap
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from pydantic import ValidationError

from mtdata.analytics import strategy_backtest as engine
from mtdata.core import forecast as core_forecast
from mtdata.forecast.requests import StrategyBacktestRequest

from ._broker import MONDAY, Broker, bars_from, random_walk

RISING = bars_from(np.linspace(100.0, 120.0, 60))


def _run(broker, **settings):
    settings = {"symbol": "TEST", "fast_period": 5, "slow_period": 20, "commission_bps_per_side": 0.0, **settings}
    return engine.strategy_backtest(StrategyBacktestRequest(**settings), broker)


def _on(monkeypatch, bars, first, **settings):
    """Run on exactly these bars, without the clean-up of the history loader."""
    monkeypatch.setattr(engine, "_rates_with_warmup", lambda *args, **kwargs: (bars, first))
    return _run(Broker(bars), detail="full", spread_bps=0.0, slippage_bps=0.0, **settings)


def _iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def test_every_trade_pays_the_spread_that_the_broker_quoted():
    bars = bars_from(random_walk(600))
    spreads = np.random.default_rng(3).uniform(0.5, 4.0, 600)
    result = _run(Broker(bars, spread_bps=spreads), lookback=500, detail="full")
    assert result["success"] is True
    assert result["cost_quality"] == "observed"
    assert "warnings" not in result
    opens = {_iso(time): spread for time, spread in zip(bars["time"], spreads)}
    for trade in result["trades"][:-1]:
        paid_at = trade["entry_time"] if trade["direction"] == "long" else trade["exit_time"]
        assert trade["spread_cost_bps"] == pytest.approx(opens[paid_at], abs=1e-3)
        assert trade["cost_bps"] == pytest.approx(trade["spread_cost_bps"] + 2 * 0.2, abs=1e-3)
        assert trade["return_net"] == pytest.approx(trade["return_gross"] - trade["cost_bps"] / 1e4, abs=1e-7)
    total = np.prod([1 + trade["return_net"] for trade in result["trades"]]) - 1
    assert result["summary"]["net_return_pct"] == pytest.approx(100 * total)
    assert result["summary"]["net_return_pct"] < result["summary"]["gross_return_pct"]


def test_fixed_costs_count_on_both_fills():
    result = _run(Broker(RISING), lookback=30, detail="full", spread_bps=3.0, slippage_bps=0.5, commission_bps_per_side=2.5)
    trade, = result["trades"]
    assert trade["cost_bps"] == pytest.approx(9.0)
    assert trade["return_net"] == pytest.approx(trade["return_gross"] - 0.0009)
    assert result["cost_quality"] == "user_assumption"
    assert result["cost_model"]["spread_source"] == "explicit"
    assert result["cost_model"]["round_trip_cost_bps"] == pytest.approx(9.0)


@pytest.mark.parametrize("strategy, warmup", [("sma_cross", 20), ("ema_cross", 100), ("rsi_reversion", 140)])
def test_indicators_are_ready_before_the_first_evaluated_bar(strategy, warmup):
    bars = bars_from(random_walk(700))
    result = _run(Broker(bars, spread_bps=1.0), strategy=strategy, lookback=500, detail="full")
    assert result["summary"]["bars_used"] == 500
    assert result["summary"]["warmup_bars"] == warmup
    assert result["summary"]["evaluation_start"] == _iso(bars["time"].iloc[-500])
    assert result["summary"]["evaluation_end"] == _iso(bars["time"].iloc[-1])
    if strategy != "rsi_reversion":
        # The close before the period already gave a signal, so trading starts at once.
        assert result["trades"][0]["entry_time"] == result["summary"]["evaluation_start"]
        assert result["summary"]["time_in_market_pct"] == 100.0


@pytest.mark.parametrize("strategy", ["sma_cross", "ema_cross", "rsi_reversion"])
def test_a_date_range_gives_the_same_result_as_the_same_bars_by_count(strategy):
    bars = bars_from(random_walk(700))
    broker = Broker(bars, spread_bps=1.0)
    by_count = _run(broker, strategy=strategy, lookback=400, detail="full")
    by_date = _run(broker, strategy=strategy, start=_iso(bars["time"].iloc[-400]), end="2024-02-15", detail="full")
    open_ended = _run(broker, strategy=strategy, start=_iso(bars["time"].iloc[-400]), detail="full")
    assert by_count["summary"]["num_trades"] > 3
    for other in (by_date, open_ended):
        assert other["summary"] == by_count["summary"]
        assert other["trades"] == by_count["trades"]
    assert by_date["parameters"]["end"] == "2024-02-15"


def test_a_start_date_without_older_bars_loses_the_first_bars_to_the_indicators():
    bars = bars_from(random_walk(300))
    result = _run(Broker(bars, spread_bps=1.0), start=_iso(bars["time"].iloc[5]), detail="full")
    assert result["summary"]["warmup_bars"] == 20
    assert "The first 15 bars of the period only start the indicators" in result["warnings"][0]


def test_a_short_history_is_reported():
    result = _run(Broker(bars_from(random_walk(120)), spread_bps=1.0), lookback=500)
    assert result["summary"]["bars_used"] == 100
    assert "Only 100 of the 500 requested bars" in result["warnings"][0]
    failed = _run(Broker(bars_from(random_walk(22)), spread_bps=1.0), lookback=500)
    assert failed["error_code"] == "insufficient_history"
    assert (failed["bars_available"], failed["bars_required"]) == (22, 25)


def test_a_trade_open_at_the_end_is_valued_at_the_last_close():
    result = _run(Broker(RISING, spread_bps=0.0), lookback=30, detail="full")
    trade, = result["trades"]
    assert trade["exit_reason"] == "end_of_data"
    assert trade["exit_price"] == RISING["close"].iloc[-1]
    assert trade["exit_time"] == _iso(RISING["time"].iloc[-1] + 3600)
    assert trade["bars_held"] == 30
    assert result["equity_curve"][-1]["time"] == trade["exit_time"]
    assert result["last_historical_signal"]["direction"] == "long"
    assert result["last_historical_signal"]["time"] == result["summary"]["evaluation_end"]


@pytest.mark.parametrize("timeframe, zone, last_open, closes", [
    # The night of the spring change is an hour shorter.
    ("D1", ZoneInfo("Europe/Helsinki"), datetime(2026, 3, 28, 22), "2026-03-29T21:00Z"),
    ("MN1", timezone.utc, datetime(2026, 2, 1), "2026-03-01T00:00Z"),
])
def test_the_last_close_follows_the_brokers_calendar(monkeypatch, timeframe, zone, last_open, closes):
    monkeypatch.setattr("mtdata.utils.time._broker_calendar_timezone", lambda _time: zone)
    bars = bars_from(np.linspace(100.0, 120.0, 40))
    bars["time"] = last_open.replace(tzinfo=timezone.utc).timestamp() - 86_400.0 * np.arange(39, -1, -1)
    result = _on(monkeypatch, bars, 30, timeframe=timeframe)
    assert result["trades"][-1]["exit_time"] == closes


def test_a_timed_exit_waits_for_a_fresh_signal():
    result = _run(Broker(RISING, spread_bps=0.0), lookback=30, max_hold_bars=3, detail="full")
    trade, = result["trades"]
    assert (trade["exit_reason"], trade["bars_held"]) == ("max_hold", 3)
    assert result["parameters"]["max_hold_reentry_policy"] == "fresh_signal_required"
    assert result["summary"]["time_in_market_pct"] == 10.0


def test_long_only_stays_out_of_falling_markets():
    broker = Broker(bars_from(random_walk(600)), spread_bps=1.0)
    both, long_only = _run(broker, lookback=500), _run(broker, lookback=500, position_mode="long_only")
    assert both["summary"]["short_trades"] > 0
    assert long_only["summary"]["short_trades"] == 0
    assert abs(long_only["summary"]["long_trades"] - both["summary"]["long_trades"]) <= 1
    assert long_only["summary"]["time_in_market_pct"] < 100.0


def test_a_market_that_stands_still_gives_no_trades():
    result = _run(Broker(bars_from([100.0] * 60), spread_bps=1.0), lookback=30)
    assert result["success"] is True
    assert result["evidence"] == {"classification": "inconclusive", "explanation": "The rule made no trades in this period."}
    assert result["summary"]["num_trades"] == 0
    assert not {"metrics", "cost_quality"} & set(result)


def test_buying_and_holding_is_shown_after_costs():
    result = _run(Broker(RISING), lookback=30, spread_bps=10.0, slippage_bps=0.0, detail="full")
    held = RISING["close"].iloc[-1] / RISING["open"].iloc[-30] - 1.0 - 0.001
    assert result["summary"]["buy_and_hold_return_pct"] == pytest.approx(100 * held, abs=1e-6)


def test_the_drawdown_includes_losses_before_a_trade_ends():
    # One long trade that is down by a fifth for one bar on the way to its profitable end.
    closes = np.concatenate((np.linspace(100, 130, 40), [104.0], np.linspace(130, 160, 23)))
    result = _run(Broker(bars_from(closes), spread_bps=0.0), slow_period=30, lookback=34, detail="full")
    assert [trade["direction"] for trade in result["trades"]] == ["long"]
    assert result["summary"]["net_return_pct"] > 0
    assert result["metrics"]["max_drawdown_pct"] == pytest.approx(100 * (1 - 104 / 130), abs=0.1)
    assert result["drawdown_periods"][0]["drawdown_pct"] == pytest.approx(20.0, abs=0.1)
    assert result["drawdown_periods"][0]["recovered"] is True


def test_a_compact_answer_keeps_the_summary_and_drops_the_lists():
    broker = Broker(RISING, spread_bps=1.0)
    compact, full = _run(broker, lookback=30), _run(broker, lookback=30, detail="full")
    lists = {"trades", "equity_curve", "drawdown_periods", "monthly_breakdown", "trade_distribution"}
    assert lists <= set(full)
    assert not lists & set(compact)
    assert full["price_basis"] == "bid"
    assert compact["usage"] == "research_only"
    # One trade supports no figures about a typical one, and the verdict says so.
    assert "metrics" not in compact
    assert compact["evidence"]["explanation"].startswith("Only 1 trade. At least 30 are needed")
    assert compact["parameters"] == {"lookback": 30, "fast_period": 5, "slow_period": 20}


def test_the_answer_begins_with_how_sure_it_is_and_has_each_figure_once():
    result = _run(Broker(bars_from(random_walk(2_200)), spread_bps=1.0, digits=5), lookback=2_000)
    assert result["summary"]["num_trades"] >= 30
    assert list(result)[5:8] == ["evidence", "summary", "metrics"]
    low, high = result["evidence"]["confidence_interval_95_pct"]
    assert low < result["evidence"]["avg_return_per_trade_pct"] < high
    figures = {**result["evidence"], **result["summary"], **result["metrics"]}
    numbers = {name: value for name, value in figures.items() if isinstance(value, float)}
    # No figure comes both as a fraction and in percent, and none has more than four digits.
    assert not {f"{name}_pct" for name in numbers} & set(numbers)
    assert all(value == float(f"{value:.4g}") for value in numbers.values())
    assert "units" not in result and "kelly_fraction" not in figures
    signal = result["last_historical_signal"]
    assert signal["fast_ma"] == round(signal["fast_ma"], 6)


def test_every_return_says_whether_it_is_in_percent():
    full = _run(Broker(bars_from(random_walk(400)), spread_bps=1.0), lookback=300, detail="full")
    names = set()

    def collect(value):
        for name, item in value.items() if isinstance(value, dict) else enumerate(value):
            names.add(str(name))
            if isinstance(item, (dict, list)):
                collect(item)

    collect(full)
    returns = {name for name in names if "return" in name}
    assert {"return_net", "avg_return_pct", "net_return_pct"} <= returns
    assert not {name for name in returns if not name.endswith("_pct")} - set(full["units"])


def test_a_rule_that_proves_itself_shows_how_much_to_stake():
    rng = np.random.default_rng(4)
    waves = 100 * np.exp(0.05 * np.sin(np.arange(3_200) / 14) + rng.normal(0, 0.01, 3_200))
    result = _run(Broker(bars_from(waves), spread_bps=1.0), lookback=3_000)
    assert result["evidence"]["classification"] == "positive"
    assert 0 < result["metrics"]["half_kelly_fraction"] < result["metrics"]["kelly_fraction"] < 1


@pytest.mark.parametrize("period, shown", [
    ({"lookback": 300}, {"lookback": 300}),
    ({"lookback": 300, "end": "2024-01-20"}, {"lookback": 300, "end": "2024-01-20"}),
    ({"start": "2024-01-10", "end": "2024-01-20"}, {"start": "2024-01-10", "end": "2024-01-20"}),
])
def test_the_answer_names_only_settings_that_had_an_effect(period, shown):
    parameters = _run(Broker(bars_from(random_walk(700)), spread_bps=1.0), **period)["parameters"]
    assert parameters == {**shown, "fast_period": 5, "slow_period": 20}


@pytest.mark.parametrize("field, bar, value", [("open", 30, np.nan), ("open", 45, 0.0), ("close", 59, np.inf)])
def test_a_fill_without_a_price_stops_the_backtest(monkeypatch, field, bar, value):
    # Up until bar 40 and down afterwards, with the reversal filled at bar 45.
    bars = bars_from(np.concatenate((np.linspace(100, 120, 40), np.linspace(118, 60, 20))))
    signal = np.where(np.arange(60) < 44, 1.0, -1.0)
    monkeypatch.setattr(engine.StrategyRules, "positions", lambda _self, close: close * 0 + signal)
    bars.loc[bar, field] = value
    result = _on(monkeypatch, bars, 30)
    assert result["error_code"] == "missing_fill_price"
    assert result["details"] == {"bar": bar, "field": field}
    assert "metrics" not in result


def test_a_missing_price_while_holding_changes_nothing(monkeypatch):
    bars = RISING.copy()
    expected = _on(monkeypatch, bars.copy(), 30)
    bars.loc[40, "open"] = np.nan
    assert _on(monkeypatch, bars, 30)["trades"] == expected["trades"]


def test_unknown_symbols_and_unknown_costs_are_errors():
    unknown = _run(Broker(RISING), symbol="NOPE", lookback=30)
    assert unknown["error_code"] == "history_unavailable"
    unpriced = _run(Broker(RISING), lookback=30)
    assert unpriced["error_code"] == "cost_model_unavailable"
    assert "spread_bps" in unpriced["remediation"]
    assert "summary" not in unpriced


def test_request_defaults_and_limits():
    request = StrategyBacktestRequest(symbol="TEST")
    assert (request.lookback, request.slippage_bps) == (2_000, 0.2)
    assert (request.fast_period, request.slow_period) == (20, 50)
    assert request.spread_bps is None
    assert request.commission_bps_per_side is None
    assert request.include_financing is True
    with pytest.raises(ValidationError, match="fast_period must be less than slow_period"):
        StrategyBacktestRequest(symbol="TEST", fast_period=20, slow_period=10)
    assert StrategyBacktestRequest(symbol="TEST", strategy="rsi_reversion", fast_period=30, slow_period=10)


@pytest.mark.parametrize("value", ["auto", "fixed", "historical_bar_spread"])
def test_the_removed_cost_model_explains_what_replaces_it(value):
    with pytest.raises(ValidationError, match="cost_model was removed.*spread_bps"):
        StrategyBacktestRequest(symbol="TEST", cost_model=value)


def test_the_tool_passes_the_whole_request_to_the_engine(monkeypatch):
    monkeypatch.setattr(core_forecast, "ensure_mt5_connection_or_raise", lambda: None)
    monkeypatch.setattr(core_forecast, "_strategy_backtest_impl", lambda request: {"ok": True, **request.model_dump()})
    request = StrategyBacktestRequest(symbol="TEST", strategy="ema_cross", start="2023-01-01", commission_bps_per_side=0.25)
    result = unwrap(core_forecast.strategy_backtest)(request=request)
    assert result["ok"] is True
    assert (result["strategy"], result["start"], result["commission_bps_per_side"]) == ("ema_cross", "2023-01-01", 0.25)


def test_months_belong_to_the_utc_calendar():
    bars = bars_from(random_walk(900), start=MONDAY + 26 * 86_400)
    result = _run(Broker(bars, spread_bps=0.0), lookback=800, detail="full")
    months = result["monthly_breakdown"]
    assert [row["month"] for row in months] == ["2024-01", "2024-02", "2024-03"]
    assert sum(row["trades"] for row in months) == result["summary"]["num_trades"]
    total = np.prod([1 + row["return_pct"] / 100 for row in months]) - 1
    assert 100 * total == pytest.approx(result["summary"]["net_return_pct"], abs=1e-4)
