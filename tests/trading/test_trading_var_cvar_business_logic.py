from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mtdata.core.trading.requests import TradeVarCvarRequest
from mtdata.core.trading.use_cases import run_trade_var_cvar_calculate
from mtdata.core.trading.use_cases.risk import (
    _calculate_var_cvar_from_pnl,
    _cornish_fisher_var_cvar_tail,
    _position_mark_freshness,
)


def test_position_mark_freshness_fetches_each_symbol_once() -> None:
    calls = []
    gateway = SimpleNamespace(
        symbol_info_tick=lambda symbol: calls.append(symbol)
        or SimpleNamespace(bid=1.0, ask=1.1, time=1_700_000_000),
    )

    out = _position_mark_freshness(
        gateway,
        [
            SimpleNamespace(symbol="EURUSD"),
            SimpleNamespace(symbol="EURUSD"),
            SimpleNamespace(symbol="GBPUSD"),
        ],
    )

    assert calls == ["EURUSD", "GBPUSD"]
    assert out["mark_freshness"][0]["positions"] == 2
    assert out["mark_freshness"][1]["positions"] == 1


def test_position_mark_freshness_rejects_live_label_for_entry_fallback() -> None:
    gateway = SimpleNamespace(
        symbol_info_tick=lambda _symbol: SimpleNamespace(
            bid=99.0, ask=101.0, time=4_102_444_800
        )
    )

    out = _position_mark_freshness(
        gateway,
        [SimpleNamespace(symbol="EURUSD", price_current=0.0, price_open=100.0)],
    )

    assert out["mark_freshness_status"] == "entry_price_fallback"
    assert out["valuation_basis"] == "entry_price_fallback"
    assert out["mark_usability_status"] == "not_live_ready"
    assert "usable_for_live_trading" not in out
    assert out["entry_price_fallback_positions"] == 1


def _symbol_info(**overrides):
    values = {
        "trade_contract_size": 1.0,
        "trade_tick_size": 1.0,
        "trade_tick_value": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _bar(time, close):
    return {"time": time, "open": close, "high": close, "low": close, "close": close}


def test_calculate_var_cvar_from_pnl_uses_conservative_historical_tail() -> None:
    var_value, cvar_value, threshold = _calculate_var_cvar_from_pnl(
        [10.0, -5.0, -15.0, 5.0],
        confidence=0.75,
        method="historical",
    )

    assert var_value == 15.0
    assert cvar_value == 15.0
    assert threshold == -15.0


def test_calculate_var_cvar_from_pnl_gaussian_cvar_exceeds_var() -> None:
    var_value, cvar_value, threshold = _calculate_var_cvar_from_pnl(
        [12.0, -8.0, 5.0, -3.0, -15.0, 9.0],
        confidence=0.95,
        method="gaussian",
    )

    assert threshold < 0.0
    assert var_value > 0.0
    assert cvar_value >= var_value


def test_calculate_var_cvar_from_pnl_cornish_fisher_cvar_exceeds_var() -> None:
    var_value, cvar_value, threshold = _calculate_var_cvar_from_pnl(
        [18.0, -25.0, 7.0, -11.0, 9.0, -4.0, 3.0, -30.0, 16.0],
        confidence=0.95,
        method="cornish_fisher",
    )

    assert threshold < 0.0
    assert var_value > 0.0
    assert cvar_value >= var_value


def test_calculate_var_cvar_from_pnl_cornish_fisher_integrates_quantiles() -> None:
    import numpy as np
    from scipy.integrate import quad
    from scipy.stats import norm

    pnl = [-16.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 6.0, 22.0]
    confidence = 0.95
    var_value, cvar_value, threshold = _cornish_fisher_var_cvar_tail(pnl, confidence)

    ordered = np.asarray(pnl, dtype=float)
    mean_pnl = float(np.mean(ordered))
    std_pnl = float(np.std(ordered, ddof=1))
    alpha = 1.0 - confidence
    z_score = float(norm.ppf(alpha))
    standardized = (ordered - mean_pnl) / std_pnl
    skewness = float(np.mean(standardized ** 3))
    excess_kurtosis = float(np.mean(standardized ** 4) - 3.0)
    z_cf = (
        z_score
        + ((z_score**2 - 1.0) * skewness / 6.0)
        + ((z_score**3 - (3.0 * z_score)) * excess_kurtosis / 24.0)
        - (((2.0 * (z_score**3)) - (5.0 * z_score)) * (skewness**2) / 36.0)
    )
    expected_threshold = mean_pnl + (std_pnl * z_cf)
    expected_tail_mean = quad(
        lambda probability: mean_pnl
        + std_pnl
        * (
            (z := float(norm.ppf(probability)))
            + ((z**2 - 1.0) * skewness / 6.0)
            + ((z**3 - (3.0 * z)) * excess_kurtosis / 24.0)
            - (((2.0 * (z**3)) - (5.0 * z)) * (skewness**2) / 36.0)
        ),
        0.0,
        alpha,
    )[0] / alpha
    expected_var = max(0.0, -expected_threshold)
    expected_cvar = max(0.0, -expected_tail_mean)

    assert threshold == pytest.approx(expected_threshold)
    assert var_value == pytest.approx(expected_var)
    assert cvar_value == pytest.approx(expected_cvar)
    assert cvar_value > var_value


def test_calculate_var_cvar_from_pnl_ewma_emphasizes_recent_losses() -> None:
    pnl_values = [0.0] * 49 + [-10.0]

    historical_var, _, historical_threshold = _calculate_var_cvar_from_pnl(
        pnl_values,
        confidence=0.95,
        method="historical",
    )
    ewma_var, ewma_cvar, ewma_threshold = _calculate_var_cvar_from_pnl(
        pnl_values,
        confidence=0.95,
        method="ewma",
        ewma_decay=0.94,
    )

    assert historical_threshold == 0.0
    assert historical_var == 0.0
    assert ewma_threshold == -10.0
    assert ewma_var == 10.0
    assert ewma_cvar == 10.0


def test_calculate_var_cvar_from_pnl_ewma_uses_exact_tail_probability() -> None:
    pnl_values = [0.0] * 100
    pnl_values[68] = -100.0
    pnl_values[-1] = -10.0

    var_value, cvar_value, threshold = _calculate_var_cvar_from_pnl(
        pnl_values,
        confidence=0.99,
        method="ewma",
        ewma_decay=0.94,
    )

    assert threshold == -10.0
    assert var_value == 10.0
    assert cvar_value == pytest.approx(89.478664, rel=1e-6)


FIVE = (100.0, 95.0, 105.0, 90.0, 110.0)


def _position(symbol="EURUSD", *, ticket=11, price=100.0, volume=1.0, opened=99.0):
    return SimpleNamespace(
        ticket=ticket, symbol=symbol, type=0, volume=volume, price_current=price, price_open=opened, profit=1.0,
    )


def _account(closes=FIVE, *, positions=None, info=None, equity=1000.0, first=1, step=1, **functions):
    """A gateway with one long position, unless others are given, and one bar for each closing price."""
    return SimpleNamespace(**{
        "ensure_connection": lambda: None,
        "account_info": lambda: SimpleNamespace(equity=equity, currency="USD"),
        "positions_get": lambda symbol=None: [_position()] if positions is None else positions,
        "symbol_info": lambda symbol: info or _symbol_info(),
        "symbol_info_tick": lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=1),
        "copy_rates_from_pos": lambda symbol, timeframe, start, count: [
            _bar(first + index * step, close) for index, close in enumerate(closes)
        ][:count],
        "POSITION_TYPE_BUY": 0, "POSITION_TYPE_SELL": 1, "ORDER_TYPE_BUY": 0, "ORDER_TYPE_SELL": 1,
        **functions,
    })


def _ask(gateway, **request):
    """Hourly VaR. The history of these tests is short, so they lower what the tool demands."""
    return run_trade_var_cvar_calculate(TradeVarCvarRequest(**{"timeframe": "H1", **request}), gateway=gateway)


SHORT = {"lookback": 5, "confidence": 0.75, "method": "historical", "min_observations": 4}


def test_trade_var_cvar_ewma_reports_effective_sample_and_decay() -> None:
    gateway = _account([100.0 + index * 0.1 for index in range(100)])
    out = _ask(
        gateway, lookback=100, min_observations=20, confidence=0.95, method="ewma", ewma_decay=0.94, detail="full",
    )
    quality = out["summary"]["sample_quality"]
    assert out["success"] is True
    assert out["summary"]["ewma_decay"] == 0.94
    assert out["summary"]["ewma_half_life_bars"] == pytest.approx(11.2023)
    assert quality["effective_observations"] < quality["observations"]
    assert quality["effective_tail_observations"] < 2.0
    assert quality["status"] == "insufficient"


def test_run_trade_var_cvar_calculate_summarizes_open_position_portfolio() -> None:
    out = _ask(_account(), detail="full", **SHORT)

    assert out["success"] is True
    assert out["summary"]["positions"] == 1
    assert out["summary"]["symbols"] == 1
    assert out["summary"]["observations"] == 4
    assert out["summary"]["horizon_bars"] == 1
    assert out["summary"]["holding_period"].startswith("1 H1 bar, 1h 0m until ")
    assert out["summary"]["var"] == 14.29
    assert out["summary"]["cvar"] == 14.29
    assert out["summary"]["var_pct_of_equity"] == 1.4286
    assert out["summary"]["pnl_model"] == "tick_value_linear_sensitivity"
    assert out["symbol_exposures"][0]["symbol"] == "EURUSD"
    assert out["positions"][0]["signed_notional"] == 100.0
    assert out["worst_observations"][0] == {"time": "1970-01-01T01:00:04Z", "simulated_pnl": -14.29}
    assert out["mark_freshness_status"] == "stale_or_unverified"
    assert out["history_policy"] == "completed_bars_only"
    assert out["forming_candle_status"] == "none_detected"
    assert out["window"]["aligned_returns"] == 4


def test_the_short_answer_begins_with_the_result() -> None:
    """The result once stood behind 40 lines about settings and samples, and the answer had 74 lines."""
    out = _ask(_account(), **SHORT)
    assert list(out)[:2] == ["success", "summary"]
    assert list(out["summary"]) == [
        "var", "cvar", "currency", "var_pct_of_equity", "cvar_pct_of_equity", "equity", "confidence", "holding_period",
        "method", "worst_observed_pnl", "positions", "symbols", "gross_notional", "net_exposure", "observations",
        "data_start", "data_end", "sample_quality",
    ]
    assert out["summary"]["var"] == 14.29
    assert out["summary"]["worst_observed_pnl"] == -14.29
    assert out["summary"]["sample_quality"]["status"] == "insufficient"
    assert out["scope"] == "portfolio"
    assert not {"symbol_exposures", "positions", "worst_observations", "window", "mark_freshness"} & out.keys()


def test_the_first_and_last_bar_are_named_by_their_close() -> None:
    """On daily bars, the end of the data once was a whole day too early."""
    out = _ask(_account(first=0, step=86_400), timeframe="D1", **SHORT)
    assert out["summary"]["data_end"] == "1970-01-06T00:00:00Z"
    assert out["summary"]["data_start"] == "1970-01-03T00:00:00Z"
    full = _ask(_account(first=0, step=86_400), timeframe="D1", detail="full", **SHORT)
    assert full["window"]["aligned_return_start"] == "1970-01-02T00:00:00Z"
    assert full["worst_observations"][0]["time"] == "1970-01-05T00:00:00Z"


def test_run_trade_var_cvar_calculate_supports_multi_bar_horizon() -> None:
    out = _ask(_account(), **{**SHORT, "horizon_bars": 2, "min_observations": 3})
    assert out["success"] is True
    assert out["summary"]["holding_period"].startswith("2 H1 bars, 2h 0m until ")
    assert out["summary"]["observations"] == 3
    assert "usable_for_live_trading" not in out
    assert out["mark_usability_status"] == "not_live_ready"
    assert out["data_stale"] is True
    assert out["valuation_time"] == "1970-01-01T00:00:01Z"


def test_run_trade_var_cvar_compounds_multi_bar_returns() -> None:
    gateway = _account([100.0, 200.0, 50.0, 200.0], first=1_700_000_000, step=3600)
    out = _ask(
        gateway, lookback=4, horizon_bars=2, confidence=0.75, method="historical", min_observations=2, detail="full",
        include_incomplete=True,
    )
    assert out["summary"]["var"] == 50.0
    assert out["summary"]["cvar"] == 50.0
    assert [row["simulated_pnl"] for row in out["worst_observations"]] == [-50.0, 0.0]


def test_run_trade_var_cvar_excludes_forming_return_by_default(monkeypatch) -> None:
    requested = []
    gateway = _account((*FIVE, 1.0))
    rates = gateway.copy_rates_from_pos
    gateway.copy_rates_from_pos = lambda *args: requested.append(args[-1]) or rates(*args)
    monkeypatch.setattr("mtdata.services.data_service.candles._is_last_bar_forming", lambda *_args, **_kwargs: True)

    out = _ask(gateway, lookback=5, confidence=0.75, min_observations=4, detail="full")

    assert requested == [6]
    assert out["success"] is True
    assert out["summary"]["observations"] == 4
    assert out["forming_candle_status"] == "excluded"
    assert out["summary"]["data_end"] == "1970-01-01T01:00:05Z"


def test_compact_var_uses_bounded_unusable_mark_summary() -> None:
    out = _ask(_account(), lookback=5, confidence=0.75, min_observations=4)
    assert out["marks_evaluated"] == 1
    assert out["unusable_marks"][0]["symbol"] == "EURUSD"
    assert out["unusable_marks"][0]["reason"] in {"stale_age", "market_closed"}
    assert "mark_freshness" not in out


def test_run_trade_var_cvar_uses_account_currency_tick_sensitivity() -> None:
    gateway = _account(
        positions=[_position("USDJPY", price=110.0, opened=109.0)], equity=200_000.0,
        info=_symbol_info(trade_contract_size=100_000.0, trade_tick_size=0.001, trade_tick_value=0.91),
    )
    out = _ask(gateway, detail="full", **SHORT)
    assert out["positions"][0]["signed_notional"] == 100_100.0
    assert out["positions"][0]["contract_price_product"] == 11_000_000.0
    assert out["summary"]["var"] == 14_300.0
    assert out["summary"]["pnl_model"] == "tick_value_linear_sensitivity"


def test_run_trade_var_cvar_rejects_position_without_tick_economics() -> None:
    gateway = _account(
        positions=[_position("USDJPY", ticket=13)], info=_symbol_info(trade_tick_size=0.0, trade_tick_value=0.0),
    )
    out = _ask(gateway)
    assert out["success"] is False
    assert out["error_code"] == "portfolio_var_incomplete"
    assert out["error"] == (
        "Portfolio VaR/CVaR requires account-currency valuation for every open "
        "position; refusing a partial calculation."
    )
    assert out["valuation_failures"] == [
        {
            "ticket": 13,
            "symbol": "USDJPY",
            "error": "Symbol tick value/tick size is unavailable for account-currency VaR/CVaR.",
        }
    ]


def test_run_trade_var_cvar_rejects_mixed_portfolio_with_unvalued_position() -> None:
    gateway = _account(
        positions=[_position(), _position("BROKENCFD", ticket=12)],
        symbol_info=lambda symbol: _symbol_info(
            **({} if symbol == "EURUSD" else {"trade_tick_size": 0.0, "trade_tick_value": 0.0}),
        ),
        copy_rates_from_pos=lambda *args: pytest.fail("history must not be fetched for an incomplete valuation"),
    )
    out = _ask(gateway)
    assert out["success"] is False
    assert out["error_code"] == "portfolio_var_incomplete"
    assert out["omitted_symbols"] == ["BROKENCFD"]
    assert out["valuation_failures"][0]["ticket"] == 12
    assert out["valuation_failures"][0]["symbol"] == "BROKENCFD"


def test_run_trade_var_cvar_calculate_low_sample_error_mentions_override() -> None:
    gateway = _account([100.0 + index for index in range(49)], positions=[_position("BTCUSD")])
    out = _ask(gateway, symbol="BTCUSD", lookback=49)
    assert out["error"] == (
        "Not enough aligned return observations for VaR/CVaR calculation: "
        "lookback=49 yielded 48, need 50. Increase lookback or lower "
        "min_observations to <= 48."
    )
    assert out["available_observations"] == 48
    assert out["min_observations"] == 50
    assert out["lookback"] == 49


@pytest.mark.parametrize("symbol", [None, "EURUSD"])
def test_a_flat_book_has_no_value_at_risk(symbol) -> None:
    out = run_trade_var_cvar_calculate(TradeVarCvarRequest(symbol=symbol), gateway=_account(positions=[]))
    assert out["success"] is True
    assert out["empty"] is True
    assert out["status"] == "no_open_positions"
    assert out["message"] == (
        "No open positions found for symbol EURUSD" if symbol else "No open positions found for VaR/CVaR calculation."
    )
    assert out["summary"] == {
        "var": None, "cvar": None, "currency": "USD", "var_pct_of_equity": None, "cvar_pct_of_equity": None,
        "equity": 1000.0, "confidence": 0.95, "holding_period": "1 D1 bar", "method": "filtered_historical", "positions": 0,
    }
    assert out["scope"] == ("symbol" if symbol else "portfolio")
    assert ("portfolio_hint" in out) == bool(symbol)
    assert out["valuation_time"].endswith("Z")
    assert "symbol_exposures" not in out
    assert "worst_observations" not in out
    assert "usable_for_live_trading" not in out


def test_run_trade_var_cvar_rejects_failed_position_snapshot() -> None:
    out = _ask(_account(positions_get=lambda symbol=None: None))
    assert out["success"] is False
    assert out["error_code"] == "positions_snapshot_unavailable"


def test_run_trade_var_cvar_rejects_partial_symbol_history() -> None:
    gateway = _account([100.0 + index for index in range(6)], positions=[_position(), _position("GBPUSD", ticket=12)])
    rates = gateway.copy_rates_from_pos
    gateway.copy_rates_from_pos = lambda symbol, *args: rates(symbol, *args) if symbol == "EURUSD" else None
    out = _ask(gateway, lookback=6, min_observations=5)
    assert out["success"] is False
    assert out["error_code"] == "portfolio_var_incomplete"
    assert out["omitted_symbols"] == ["GBPUSD"]


def test_run_trade_var_cvar_calculate_reports_account_info_failure() -> None:
    def account_info():
        raise RuntimeError("MT5 disconnected")

    out = _ask(_account(account_info=account_info))
    assert out["error"] == "Failed to get account info for VaR/CVaR calculation: MT5 disconnected"


def test_run_trade_var_cvar_calculate_full_detail_keeps_empty_shape() -> None:
    out = _ask(_account(positions=[]), detail="full")
    assert out["success"] is True
    assert out["empty"] is True
    assert out["summary"]["positions"] == 0
    assert out["summary"]["var"] is None
    assert out["symbol_exposures"] == []
    assert out["positions"] == []
    assert out["worst_observations"] == []


def test_trade_var_cvar_request_rejects_median_confidence() -> None:
    with pytest.raises(ValidationError, match="greater than 0.5"):
        TradeVarCvarRequest(confidence=0.5)


def test_options_without_effect_are_refused() -> None:
    """ewma_decay once was accepted by all methods and changed nothing. Its default is, because some clients send it."""
    with pytest.raises(ValidationError, match="ewma_decay applies only to method=ewma"):
        TradeVarCvarRequest(ewma_decay=0.9)
    assert TradeVarCvarRequest(ewma_decay=0.997).method == "filtered_historical"
    assert TradeVarCvarRequest(method="ewma", ewma_decay=0.9).ewma_decay == 0.9
    with pytest.raises(ValidationError, match="Extra inputs"):
        TradeVarCvarRequest(transform="pct")


def test_trade_var_cvar_marks_unresolved_high_confidence_sample() -> None:
    out = _ask(_account(FIVE[:3]), lookback=3, min_observations=2, confidence=0.99, method="historical")
    assert out["success"] is True
    quality = out["summary"]["sample_quality"]
    assert quality["status"] == "insufficient"
    assert quality["tail_observations"] == 1
    assert quality["effective_tail_observations"] == 0.02
    assert quality["min_effective_tail_observations"] == 5.0
    assert quality["min_observations_for_confidence"] == 500
    assert any("insufficient" in str(item).lower() for item in out["warnings"])


@pytest.mark.parametrize(
    ("observations", "expected_status", "expected_discrete_tail"),
    [
        (21, "insufficient", 2),
        (99, "insufficient", 5),
        (100, "ok", 5),
    ],
)
def test_trade_var_cvar_historical_requires_effective_tail_support(
    observations: int,
    expected_status: str,
    expected_discrete_tail: int,
) -> None:
    gateway = _account([100.0 + (index % 7) - (index * 0.01) for index in range(observations + 1)])
    request = {"lookback": observations + 1, "min_observations": 2, "confidence": 0.95, "method": "historical"}
    out = _ask(gateway, detail="full", **request)

    quality = out["summary"]["sample_quality"]
    assert out["success"] is True
    assert quality["status"] == expected_status
    assert quality["tail_observations"] == expected_discrete_tail
    assert quality["effective_tail_observations"] == pytest.approx(observations * 0.05)
    assert quality["min_effective_tail_observations"] == 5.0
    assert quality["min_observations_for_confidence"] == 100
    assert quality["tail_observations_basis"] == "discrete_values_at_or_below_var_threshold"
    assert quality["effective_tail_observations_basis"] == "observations_times_one_minus_confidence"
    *about_the_sample, about_the_week = out["warnings"]
    assert "shorter than a week" in about_the_week
    if expected_status == "ok":
        assert about_the_sample == []
    else:
        assert "effective tail observations" in about_the_sample[0]
    assert ("sample_quality" in _ask(gateway, **request)["summary"]) == (expected_status != "ok")


def test_inverted_cornish_fisher_tail_uses_empirical_distribution():
    from mtdata.core.trading.use_cases.risk import _historical_var_cvar_tail

    pnl = [-1., 0., 1.] * 100 + [10.] * 20
    warnings = []
    result = _cornish_fisher_var_cvar_tail(pnl, .95, warnings_out=warnings)
    assert warnings and "historical" in warnings[0]
    assert result == _historical_var_cvar_tail(pnl, .95)
    assert result[1] >= result[0] >= 0


_HOUR = 3_600
_MONDAY = 1_704_067_200


def _book(prices, *, volumes=None, tick_value=1.0):
    """Gateway with one long position per symbol and the given {symbol: (times, closes)}."""
    requested = []

    def copy_rates(symbol, timeframe, start, count):
        requested.append((symbol, count))
        times, closes = prices[symbol]
        return [
            _bar(int(time), float(close)) for time, close in zip(times[-count:], closes[-count:])
        ]

    return SimpleNamespace(
        requested=requested,
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=10_000.0, currency="USD"),
        positions_get=lambda symbol=None: [
            SimpleNamespace(
                ticket=index, symbol=name, type=0, volume=(volumes or {}).get(name, 1.0),
                price_current=float(closes[-1]), price_open=float(closes[-1]), profit=0.0,
            )
            for index, (name, (_, closes)) in enumerate(prices.items())
        ],
        symbol_info=lambda symbol: _symbol_info(trade_tick_value=tick_value),
        symbol_info_tick=lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=1),
        copy_rates_from_pos=copy_rates,
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )


def _random_prices(seed, count, *, step=_HOUR, sigma=0.002):
    returns = np.random.default_rng(seed).normal(0, sigma, count - 1)
    return _MONDAY + np.arange(count) * step, 100 * np.exp(np.r_[0.0, returns.cumsum()])


def test_default_var_follows_current_volatility() -> None:
    times, _ = _random_prices(1, 1_500)
    returns = np.random.default_rng(1).normal(0, 0.001, times.size - 1)
    returns[-60:] *= 5
    gateway = _book({"EURUSD": (times, 100 * np.exp(np.r_[0.0, returns.cumsum()]))})

    def var(method):
        out = _ask(gateway, method=method, detail="full")
        assert out["success"] is True, out
        return out["summary"]

    filtered, historical = var("filtered_historical"), var("historical")
    # Recent bars are five times as volatile. The plain history has mostly forgotten that.
    assert filtered["var_pct_of_equity"] > 2 * historical["var_pct_of_equity"]
    assert filtered["scenario_generation"] == "filtered_historical_simulation"
    assert filtered["volatility_half_life_bars"] == 30
    assert "worst_simulated_pnl" in filtered and "worst_observed_pnl" not in filtered


def test_var_includes_the_overnight_gaps_of_every_symbol() -> None:
    crypto_times = _MONDAY + np.arange(24 * 7 * 40) * _HOUR
    weekday, hour = (crypto_times - _MONDAY) // 86_400 % 7, crypto_times % 86_400 // _HOUR
    trades = (weekday < 5) & (hour >= 14) & (hour < 21)
    stock_times = crypto_times[trades]
    opening = np.diff(stock_times) > _HOUR
    signs = np.where(np.arange(opening.size) % 13 < 7, 1.0, -1.0)
    stock = 100 * np.exp(np.r_[0.0, np.cumsum(np.where(opening, 0.03, 0.001) * signs)])
    gateway = _book({
        "STOCK": (stock_times, stock),
        "CRYPTO": (crypto_times, np.full(crypto_times.size, 100.0)),
    })

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(timeframe="H1", lookback=400, method="historical"), gateway=gateway,
    )
    # One bar in seven opens with a 3% gap, so it must show at 95%.
    assert out["summary"]["var"] == pytest.approx(0.03 * stock[-1], rel=0.05)
    # Bitcoin is loaded further back, so that all 400 stock bars find a match.
    assert out["summary"]["observations"] == 399
    assert max(count for symbol, count in gateway.requested if symbol == "CRYPTO") > 1_200
    # The 40 weeks end on a Sunday night, and the last shared bar is that of Friday.
    assert out["summary"]["holding_period"].startswith("1 H1 bar, 2d 18h until ")
    assert "CRYPTO also trades while others are closed" in out["warnings"][0]


def test_overlapping_windows_are_not_counted_as_independent_evidence() -> None:
    gateway = _book({"EURUSD": _random_prices(2, 501)})

    def quality(**fields):
        out = _ask(gateway, horizon_bars=24, lookback=501, detail="full", **fields)
        assert out["success"] is True, out
        return out["summary"]["sample_quality"], out.get("warnings", [])

    windows, warnings = quality(method="historical")
    assert windows["observations"] == 477
    assert windows["effective_observations"] == pytest.approx(477 / 24, abs=1e-3)
    assert windows["status"] == "insufficient"
    assert "at least 2424 bars" in warnings[0]

    simulated, warnings = quality()
    assert simulated["status"] == "ok"
    assert simulated["observations"] == 500
    assert warnings == []


def test_long_holding_period_reports_simulated_paths_repeatably() -> None:
    gateway = _book({"EURUSD": _random_prices(3, 900)})
    request = TradeVarCvarRequest(timeframe="H1", horizon_bars=10, detail="full")
    first, second = (run_trade_var_cvar_calculate(request, gateway=gateway) for _ in range(2))

    summary = first["summary"]
    assert summary["simulations"] == 20_000
    assert summary["observations"] == 899
    assert "tail_observations" not in summary
    assert all("time" not in row for row in first["worst_observations"])
    assert summary["var"] == second["summary"]["var"]
    # Ten bars of 0.2% volatility on a position worth about 100.
    assert summary["var"] == pytest.approx(1.645 * 0.002 * 10**0.5 * first["positions"][0]["mark_price"], rel=0.1)


def test_more_bars_are_learned_from_on_short_timeframes() -> None:
    gateway = _book({"EURUSD": _random_prices(4, 2_200, step=300)})
    out = _ask(gateway, timeframe="M5", detail="full")
    assert gateway.requested == [("EURUSD", 16_129)]
    assert out["summary"]["lookback"] == 16_128
    with pytest.raises(ValidationError, match="less than or equal to 20000"):
        TradeVarCvarRequest(lookback=20_001)


def test_a_history_that_is_much_shorter_than_wanted_is_named() -> None:
    """MetaTrader answers with the bars that it has so far. The estimate once used a fraction of them without a word."""
    gateway = _book({"EURUSD": _random_prices(2, 501)})
    warning, = _ask(gateway)["warnings"]
    assert warning.startswith("MT5 has only 501 H1 bars of EURUSD, not 2,000.")
    assert "warnings" not in _ask(gateway, lookback=550)


def test_default_history_supports_a_99_percent_estimate() -> None:
    out = _ask(_book({"EURUSD": _random_prices(4, 2_200)}), confidence=0.99, detail="full")
    assert out["summary"]["observations"] == 1_999
    assert out["summary"]["sample_quality"]["status"] == "ok"
    assert "warnings" not in out


def test_default_ewma_weights_support_a_99_percent_estimate() -> None:
    out = _ask(_book({"EURUSD": _random_prices(4, 2_200)}), method="ewma", confidence=0.99, detail="full")
    quality = out["summary"]["sample_quality"]
    assert out["summary"]["ewma_decay"] == 0.997
    assert quality["status"] == "ok"
    assert 600 < quality["effective_observations"] < 667


@pytest.mark.parametrize("excess", ["fat tails", "skew"])
def test_cornish_fisher_is_not_used_outside_its_valid_range(excess) -> None:
    normal = np.random.default_rng(5).normal(0, 1, 2_000)
    pnl = np.r_[normal, [-40, 40]] if excess == "fat tails" else np.exp(normal)
    warnings = []
    result = _cornish_fisher_var_cvar_tail(pnl, 0.95, warnings_out=warnings)
    assert result == _calculate_var_cvar_from_pnl(pnl, confidence=0.95, method="historical")
    assert "historical" in warnings[0]


@pytest.mark.parametrize("seed", [7, 15, 22])
def test_cornish_fisher_fits_normal_returns(seed) -> None:
    """Half of all such samples were refused as too skewed or fat-tailed, because their tails were a little thinner."""
    pnl, warnings = np.random.default_rng(seed).normal(0, 100, 2_000), []
    result = _cornish_fisher_var_cvar_tail(pnl, 0.99, warnings_out=warnings)
    assert warnings == []
    assert result == pytest.approx(_calculate_var_cvar_from_pnl(pnl, confidence=0.99, method="gaussian"), rel=0.1)


def test_var_waits_for_recent_bars_and_reports_missing_ones(monkeypatch) -> None:
    from mtdata.services.data_service import candles

    now = time.time()
    hours = int(now // _HOUR) * _HOUR + np.arange(-2_199, 1) * _HOUR
    closes = 100 * np.exp(np.random.default_rng(7).normal(0, 0.002, hours.size).cumsum())
    gateway = _book({"EURUSD": (hours, closes)})
    gateway.symbol_info_tick = lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=int(now))
    monkeypatch.setattr(candles, "HISTORY_SYNC_TIMEOUT", 0.1)
    complete = gateway.copy_rates_from_pos

    def late(answers_before_complete):
        asked = []

        def copy_rates(symbol, timeframe, start, count):
            asked.append(count)
            rows = complete(symbol, timeframe, start, count + 9)
            return rows[:-9] if len(asked) <= answers_before_complete else rows[9:]

        gateway.copy_rates_from_pos = copy_rates
        return run_trade_var_cvar_calculate(TradeVarCvarRequest(timeframe="H1"), gateway=gateway)

    loaded = late(1)
    assert loaded["summary"]["data_end"] == late(0)["summary"]["data_end"]
    assert "warnings" not in loaded
    # Bars that end nine hours ago describe the volatility of nine hours ago.
    missing = late(99)
    assert missing["summary"]["data_end"] < loaded["summary"]["data_end"]
    assert "still be loading" in missing["warnings"][0]


def test_both_risk_tools_agree_on_the_same_book() -> None:
    from mtdata.analytics import portfolio_risk
    from mtdata.analytics.requests import PortfolioRiskDecomposeRequest

    now = int(time.time()) // _HOUR * _HOUR
    returns = np.random.default_rng(6).standard_t(4, 700) * 0.002
    times, closes = now - np.arange(701, 0, -1) * _HOUR, 100 * np.exp(np.r_[0.0, returns.cumsum()])
    gateway = _book({"EURUSD": (times, closes)})
    price = float(closes[-1])
    gateway.symbol_info_tick = lambda symbol: SimpleNamespace(
        bid=price * 0.99999, ask=price * 1.00001, time=int(time.time()),
    )
    gateway.order_calc_profit = lambda side, symbol, volume, opened, closed: (closed - opened) * volume

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("mtdata.utils.market_metadata.closed_session_context", lambda *_, **kw: None)
        patch.setattr(
            portfolio_risk, "_rates",
            lambda gateway, symbol, timeframe, count: pd.DataFrame({"time": times, "close": closes}).tail(count),
        )
        decomposed = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(timeframe="H1", lookback=600, horizon_bars=[1, 5], confidence=[0.95]), gateway,
        )
    assert decomposed["success"] is True, decomposed
    for row in decomposed["risk"]:
        out = run_trade_var_cvar_calculate(
            TradeVarCvarRequest(timeframe="H1", lookback=601, horizon_bars=row["horizon_bars"]), gateway=gateway,
        )
        assert out["summary"]["var"] == pytest.approx(row["var"], abs=0.006)
        assert out["summary"]["cvar"] == pytest.approx(row["cvar"], abs=0.006)
