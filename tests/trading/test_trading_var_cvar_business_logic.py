from __future__ import annotations

from types import SimpleNamespace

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

    pnl = [18.0, -25.0, 7.0, -11.0, 9.0, -4.0, 3.0, -30.0, 16.0]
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


def test_trade_var_cvar_ewma_reports_effective_sample_and_decay() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(
            bid=99.0,
            ask=101.0,
            time=1_700_000_000,
        ),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": index + 1, "close": 100.0 + index * 0.1}
            for index in range(101)
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            lookback=100,
            min_observations=20,
            confidence=0.95,
            method="ewma",
            ewma_decay=0.94,
        ),
        gateway=gateway,
    )

    quality = out["summary"]["sample_quality"]
    assert out["success"] is True
    assert out["summary"]["ewma_decay"] == 0.94
    assert out["summary"]["ewma_half_life_bars"] == pytest.approx(11.2023)
    assert quality["effective_observations"] < quality["observations"]
    assert quality["effective_tail_observations"] < 2.0
    assert quality["status"] == "insufficient"


def test_run_trade_var_cvar_calculate_summarizes_open_position_portfolio() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(
            bid=99.0,
            ask=101.0,
            time=1,
        ),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=5,
            confidence=0.75,
            method="historical",
            transform="pct",
            min_observations=4,
            detail="full",
        ),
        gateway=gateway,
    )

    assert out["success"] is True
    assert out["summary"]["positions"] == 1
    assert out["summary"]["symbols"] == 1
    assert out["summary"]["observations"] == 4
    assert out["summary"]["horizon_bars"] == 1
    assert out["summary"]["holding_period"] == "1 H1 bar"
    assert out["summary"]["var_interpretation"] == (
        "One H1 bar loss on the current position snapshot."
    )
    assert out["summary"]["var"] == 14.29
    assert out["summary"]["cvar"] == 14.29
    assert out["summary"]["var_pct_of_equity"] == 1.4286
    assert out["symbol_exposures"][0]["symbol"] == "EURUSD"
    assert out["positions"][0]["signed_notional"] == 100.0
    assert out["worst_observations"][0]["simulated_pnl"] == -14.29
    assert out["mark_freshness_status"] == "stale_or_unverified"


def test_run_trade_var_cvar_calculate_supports_multi_bar_horizon() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(
            bid=99.0,
            ask=101.0,
            time=1,
        ),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=5,
            horizon_bars=2,
            confidence=0.75,
            method="historical",
            transform="pct",
            min_observations=3,
            detail="compact",
        ),
        gateway=gateway,
    )

    assert out["success"] is True
    assert out["summary"]["horizon_bars"] == 2
    assert out["summary"]["holding_period"] == "2 H1 bars"
    assert out["summary"]["observations"] == 3
    assert "usable_for_live_trading" not in out
    assert out["mark_usability_status"] == "not_live_ready"
    assert out["data_stale"] is True
    assert out["valuation_time"] == "1970-01-01T00:00:01Z"
    assert out["history_policy"] == "completed_bars_only"
    assert out["forming_candle_status"] == "none_detected"


@pytest.mark.parametrize("transform", ["pct", "log_return"])
def test_run_trade_var_cvar_compounds_multi_bar_returns(transform: str) -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=100.0,
        profit=0.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(
            bid=99.99,
            ask=100.01,
            time=1_700_000_000,
        ),
        copy_rates_from_pos=lambda *args: [
            {"time": 1_700_000_000 + index * 3600, "close": close}
            for index, close in enumerate([100.0, 200.0, 50.0, 200.0])
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=4,
            horizon_bars=2,
            confidence=0.75,
            method="historical",
            transform=transform,
            min_observations=2,
            detail="full",
            include_incomplete=True,
        ),
        gateway=gateway,
    )

    assert out["summary"]["var"] == 50.0
    assert out["summary"]["cvar"] == 50.0
    assert [row["simulated_pnl"] for row in out["worst_observations"]] == [
        -50.0,
        0.0,
    ]


def test_run_trade_var_cvar_excludes_forming_return_by_default(monkeypatch) -> None:
    position = SimpleNamespace(
        ticket=21,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    requested_counts = []
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=1),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: requested_counts.append(count)
        or [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
            {"time": 6, "close": 1.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )
    monkeypatch.setattr(
        "mtdata.core.trading.use_cases.risk._is_last_bar_forming",
        lambda *_args, **_kwargs: True,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            lookback=5,
            confidence=0.75,
            transform="pct",
            min_observations=4,
            detail="full",
        ),
        gateway=gateway,
    )

    assert requested_counts == [6]
    assert out["success"] is True
    assert out["summary"]["observations"] == 4
    assert out["forming_candle_status"] == "excluded"
    assert out["worst_observations"][0]["time"] != "1970-01-01T00:00:06Z"


def test_compact_var_uses_bounded_unusable_mark_summary() -> None:
    position = SimpleNamespace(
        ticket=21,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=1),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            lookback=5,
            confidence=0.75,
            transform="pct",
            min_observations=4,
        ),
        gateway=gateway,
    )

    assert out["marks_evaluated"] == 1
    assert out["unusable_marks"][0]["symbol"] == "EURUSD"
    assert out["unusable_marks"][0]["reason"] in {"stale_age", "market_closed"}
    assert "mark_freshness" not in out


def test_run_trade_var_cvar_uses_account_currency_tick_sensitivity() -> None:
    position = SimpleNamespace(
        ticket=12,
        symbol="USDJPY",
        type=0,
        volume=1.0,
        price_current=110.0,
        price_open=109.0,
        profit=0.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=200_000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(
            trade_contract_size=100_000.0,
            trade_tick_size=0.001,
            trade_tick_value=0.91,
        ),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=5,
            confidence=0.75,
            method="historical",
            transform="pct",
            min_observations=4,
            detail="full",
        ),
        gateway=gateway,
    )

    assert out["positions"][0]["signed_notional"] == 100_100.0
    assert out["positions"][0]["contract_price_product"] == 11_000_000.0
    assert out["summary"]["var"] == 14_300.0
    assert out["summary"]["pnl_model"] == "tick_value_linear_sensitivity"
    assert out["summary"]["pnl_unit"] == "account_currency"


def test_run_trade_var_cvar_rejects_position_without_tick_economics() -> None:
    position = SimpleNamespace(
        ticket=13,
        symbol="USDJPY",
        type=0,
        volume=1.0,
        price_current=110.0,
        price_open=109.0,
        profit=0.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=200_000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(
            trade_tick_size=0.0,
            trade_tick_value=0.0,
        ),
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(),
        gateway=gateway,
    )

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
            "error": (
                "Symbol tick value/tick size is unavailable for account-currency "
                "VaR/CVaR."
            ),
        }
    ]


def test_run_trade_var_cvar_rejects_mixed_portfolio_with_unvalued_position() -> None:
    positions = [
        SimpleNamespace(
            ticket=11,
            symbol="EURUSD",
            type=0,
            volume=1.0,
            price_current=100.0,
            price_open=99.0,
            profit=1.0,
        ),
        SimpleNamespace(
            ticket=12,
            symbol="BROKENCFD",
            type=0,
            volume=2.0,
            price_current=50.0,
            price_open=49.0,
            profit=1.0,
        ),
    ]
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=10_000.0, currency="USD"),
        positions_get=lambda symbol=None: positions,
        symbol_info=lambda symbol: (
            _symbol_info()
            if symbol == "EURUSD"
            else _symbol_info(trade_tick_size=0.0, trade_tick_value=0.0)
        ),
        copy_rates_from_pos=lambda *args: pytest.fail(
            "history must not be fetched for an incomplete valuation"
        ),
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(TradeVarCvarRequest(), gateway=gateway)

    assert out["success"] is False
    assert out["error_code"] == "portfolio_var_incomplete"
    assert out["omitted_symbols"] == ["BROKENCFD"]
    assert out["valuation_failures"][0]["ticket"] == 12
    assert out["valuation_failures"][0]["symbol"] == "BROKENCFD"


def test_run_trade_var_cvar_calculate_converts_log_returns_to_price_changes() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )
    request_args = {
        "timeframe": "H1",
        "lookback": 5,
        "confidence": 0.75,
        "method": "historical",
        "min_observations": 4,
        "detail": "full",
    }

    log_out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(**request_args),
        gateway=gateway,
    )
    pct_out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(**request_args, transform="pct"),
        gateway=gateway,
    )

    assert log_out["summary"]["transform"] == "log_return"
    assert log_out["summary"]["var"] == pct_out["summary"]["var"] == 14.29
    assert log_out["summary"]["cvar"] == pct_out["summary"]["cvar"] == 14.29
    assert log_out["worst_observations"] == pct_out["worst_observations"]


def test_run_trade_var_cvar_calculate_compacts_non_empty_portfolio() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
            {"time": 4, "close": 90.0},
            {"time": 5, "close": 110.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=5,
            confidence=0.75,
            method="historical",
            transform="pct",
            min_observations=4,
        ),
        gateway=gateway,
    )

    assert out["success"] is True
    assert out["scope"] == "portfolio"
    assert out["summary"]["var"] == 14.29
    assert "symbol_exposures" not in out
    assert "positions" not in out
    assert "worst_observations" not in out


def test_run_trade_var_cvar_calculate_low_sample_error_mentions_override() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="BTCUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    rates = [
        {"time": index + 1, "close": 100.0 + index}
        for index in range(49)
    ]
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: rates[:count],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            symbol="BTCUSD",
            timeframe="H1",
            lookback=49,
            transform="pct",
        ),
        gateway=gateway,
    )

    assert out["error"] == (
        "Not enough aligned return observations for VaR/CVaR calculation: "
        "lookback=49 yielded 48, need 50. Increase lookback or lower "
        "min_observations to <= 48."
    )
    assert out["available_observations"] == 48
    assert out["min_observations"] == 50
    assert out["lookback"] == 49


def test_run_trade_var_cvar_calculate_returns_empty_when_no_open_positions() -> None:
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [],
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(),
        gateway=gateway,
    )

    assert out["success"] is True
    assert out["empty"] is True
    assert out["status"] == "no_open_positions"
    assert out["portfolio_status"] == "no_open_positions"
    assert out["actionability"] == "informational_no_exposure"
    assert out["message"] == "No open positions found for VaR/CVaR calculation."
    assert out["positions"] == 0
    assert out["summary"]["method"] == "historical"
    assert out["summary"]["confidence"] == 0.95
    assert out["summary"]["horizon_bars"] == 1
    assert out["summary"]["holding_period"] == "1 H1 bar"
    assert out["summary"]["lookback"] == 500
    assert out["equity"] == 1000.0
    assert out["currency"] == "USD"
    assert out["summary"]["var"] is None
    assert out["summary"]["cvar"] is None
    assert out["summary"]["var_pct_of_equity"] is None
    assert out["summary"]["cvar_pct_of_equity"] is None
    assert out["valuation_time"].endswith("Z")
    assert "symbol_exposures" not in out
    assert "worst_observations" not in out
    assert "usable_for_live_trading" not in out


def test_run_trade_var_cvar_rejects_failed_position_snapshot() -> None:
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: None,
    )

    out = run_trade_var_cvar_calculate(TradeVarCvarRequest(), gateway=gateway)

    assert out["success"] is False
    assert out["error_code"] == "positions_snapshot_unavailable"


def test_run_trade_var_cvar_rejects_partial_symbol_history() -> None:
    positions = [
        SimpleNamespace(
            ticket=1,
            symbol=symbol,
            type=0,
            volume=1.0,
            price_current=100.0,
            price_open=99.0,
            profit=1.0,
        )
        for symbol in ("EURUSD", "GBPUSD")
    ]
    rates = [
        {"time": index + 1, "close": 100.0 + index}
        for index in range(6)
    ]
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: positions,
        symbol_info=lambda symbol: _symbol_info(),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: (
            rates if symbol == "EURUSD" else None
        ),
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(lookback=6, min_observations=5),
        gateway=gateway,
    )

    assert out["success"] is False
    assert out["error_code"] == "portfolio_var_incomplete"
    assert out["omitted_symbols"] == ["GBPUSD"]


def test_run_trade_var_cvar_calculate_reports_account_info_failure() -> None:
    def account_info():
        raise RuntimeError("MT5 disconnected")

    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=account_info,
        positions_get=lambda symbol=None: [],
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(),
        gateway=gateway,
    )

    assert out["error"] == (
        "Failed to get account info for VaR/CVaR calculation: MT5 disconnected"
    )


def test_run_trade_var_cvar_calculate_full_detail_keeps_empty_shape() -> None:
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [],
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(detail="full"),
        gateway=gateway,
    )

    assert out["success"] is True
    assert out["empty"] is True
    assert out["message"] == "No open positions found for VaR/CVaR calculation."
    assert "reason" not in out
    assert "no_action" not in out
    assert out["summary"]["positions"] == 0
    assert out["summary"]["horizon_bars"] == 1
    assert out["summary"]["holding_period"] == "1 H1 bar"
    assert out["summary"]["var"] is None
    assert out["summary"]["cvar"] is None
    assert out["symbol_exposures"] == []
    assert out["positions"] == []
    assert out["worst_observations"] == []
    assert out["message"] == "No open positions found for VaR/CVaR calculation."


def test_trade_var_cvar_request_rejects_median_confidence() -> None:
    with pytest.raises(ValidationError, match="greater than 0.5"):
        TradeVarCvarRequest(confidence=0.5)


def test_trade_var_cvar_marks_unresolved_high_confidence_sample() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=1),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": 1, "close": 100.0},
            {"time": 2, "close": 95.0},
            {"time": 3, "close": 105.0},
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=3,
            min_observations=2,
            confidence=0.99,
            method="historical",
            transform="pct",
            detail="compact",
        ),
        gateway=gateway,
    )

    assert out["success"] is True
    quality = out["summary"]["sample_quality"]
    assert quality["status"] == "insufficient"
    assert quality["tail_observations"] == 1
    assert quality["effective_tail_observations"] == 0.02
    assert quality["min_effective_tail_observations"] == 5.0
    assert quality["min_observations_for_confidence"] == 500
    assert out["summary"]["tail_observations"] == 1
    assert out["scenario_generation"] == "empirical_observed_pnl"
    assert "data_start" not in out
    assert "data_end" not in out
    assert "as_of" not in out
    assert "sample_quality" not in out
    assert out["window"]["data_start"]
    assert out["window"]["data_end"]
    assert out["window"]["as_of"] == out["window"]["data_end"]
    assert out["window"]["timezone"] == "UTC"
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
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    rates = [
        {
            "time": index + 1,
            "close": 100.0 + (index % 7) - (index * 0.01),
        }
        for index in range(observations + 1)
    ]
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(
            bid=99.0,
            ask=101.0,
            time=1,
        ),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: rates,
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=observations + 1,
            min_observations=2,
            confidence=0.95,
            method="historical",
            transform="pct",
            detail="compact",
        ),
        gateway=gateway,
    )

    quality = out["summary"]["sample_quality"]
    assert out["success"] is True
    assert quality["status"] == expected_status
    assert quality["tail_observations"] == expected_discrete_tail
    assert quality["effective_tail_observations"] == pytest.approx(
        observations * 0.05
    )
    assert quality["min_effective_tail_observations"] == 5.0
    assert quality["min_observations_for_confidence"] == 100
    assert quality["tail_observations_basis"] == (
        "discrete_values_at_or_below_var_threshold"
    )
    assert quality["effective_tail_observations_basis"] == (
        "observations_times_one_minus_confidence"
    )
    if expected_status == "ok":
        assert "warnings" not in out
    else:
        assert any(
            "effective tail observations" in warning
            for warning in out["warnings"]
        )


def test_trade_var_cvar_compact_keeps_history_window() -> None:
    position = SimpleNamespace(
        ticket=11,
        symbol="EURUSD",
        type=0,
        volume=1.0,
        price_current=100.0,
        price_open=99.0,
        profit=1.0,
    )
    gateway = SimpleNamespace(
        ensure_connection=lambda: None,
        account_info=lambda: SimpleNamespace(equity=1000.0, currency="USD"),
        positions_get=lambda symbol=None: [position],
        symbol_info=lambda symbol: _symbol_info(),
        symbol_info_tick=lambda symbol: SimpleNamespace(bid=99.0, ask=101.0, time=1_700_000_000),
        copy_rates_from_pos=lambda symbol, timeframe, start, count: [
            {"time": index + 1, "close": 100.0 + index}
            for index in range(6)
        ],
        POSITION_TYPE_BUY=0,
        POSITION_TYPE_SELL=1,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
    )

    out = run_trade_var_cvar_calculate(
        TradeVarCvarRequest(
            timeframe="H1",
            lookback=5,
            min_observations=4,
            confidence=0.75,
            method="historical",
            transform="pct",
        ),
        gateway=gateway,
    )

    assert out["success"] is True
    assert "data_start" not in out
    assert "sample_quality" not in out
    assert out["window"]["data_start"].endswith("Z")
    assert out["window"]["data_end"].endswith("Z")
    assert out["window"]["as_of"] == out["window"]["data_end"]
    assert out["window"]["aligned_returns"] >= out["summary"]["observations"]


def test_inverted_cornish_fisher_tail_uses_empirical_distribution():
    from mtdata.core.trading.use_cases.risk import _historical_var_cvar_tail

    pnl = [-1., 0., 1.] * 100 + [10.] * 20
    warnings = []
    result = _cornish_fisher_var_cvar_tail(pnl, .95, warnings_out=warnings)
    assert warnings and "historical" in warnings[0]
    assert result == _historical_var_cvar_tail(pnl, .95)
    assert result[1] >= result[0] >= 0
