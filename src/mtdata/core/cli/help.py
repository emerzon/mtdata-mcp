"""Examples of the commands."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

# What stands after the command. A test runs these lines, so that each works as it is.
EXAMPLES: Dict[str, Tuple[str, ...]] = {
    "asset_performance": ("--universe forex",),
    "calendar": ("--kind economic --impact high",),
    "causal_discover_signals": ("EURUSD GBPUSD", r'--group "Forex\Majors"'),
    "cointegration_test": ("EURUSD GBPUSD",),
    "confluence_levels": ("EURUSD --min-source-families 2",),
    "correlation_matrix": ("EURUSD GBPUSD USDJPY",),
    "cross_correlation": ("EURUSD GBPUSD --max-lag 12",),
    "denoise_describe": ("kalman",),
    "equity_profile": ("AAPL",),
    "forecast_backtest_run": ("EURUSD --methods theta,holt --horizon 8 --steps 20",),
    "forecast_barrier_backtest": ("EURUSD --barrier kind=tp_sl,unit=pct,take_profit=0.2,stop_loss=0.1 --horizon 8",),
    "forecast_barrier_optimize": ("EURUSD --horizon 8 --commission-bps-per-side 0.3 --slippage-bps 0.2",),
    "forecast_barrier_prob": (
        "EURUSD --barrier kind=tp_sl,unit=pct,take_profit=0.2,stop_loss=0.1 --horizon 8",
        "EURUSD --barrier kind=single_price,level=1.1 --horizon 8",
    ),
    "forecast_generate": (
        "EURUSD --horizon 8",
        "EURUSD --method analog --params window_size=64,top_k=20",
        "EURUSD --method mlf_lightgbm --features future_covariates=hour,dow",
        "EURUSD --denoise ema --set denoise.params.span=20",
    ),
    "forecast_optimize_hints": ("EURUSD --timeframes H1 H4 --quantity volatility",),
    "forecast_train": ("EURUSD --method skt_naive",),
    "forecast_tune_genetic": ("EURUSD --methods fourier_ols",),
    "forecast_tune_optuna": (
        """EURUSD --methods fourier_ols --search-space '{"seasonality": {"min": 8, "max": 48}}'""",
    ),
    "forecast_volatility_estimate": ("EURUSD --method yang_zhang --horizon 24",),
    "indicators_describe": ("rsi",),
    "labels_triple_barrier": ("EURUSD --barrier kind=tp_sl,unit=pct,take_profit=0.1,stop_loss=0.1",),
    "market_radar": ("--symbols EURUSD,GBPUSD,XAUUSD",),
    "market_relative_strength": ("EURUSD GBPUSD USDJPY",),
    "market_status": ("--symbol EURUSD", "--venue NYSE"),
    "news": ("AAPL --limit 5",),
    "options_barrier_price": ("150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25",),
    "options_chain": ("AAPL --limit 5",),
    "options_expirations": ("AAPL",),
    "options_heston_calibrate": ("AAPL",),
    "outliers_detect": ("EURUSD --method mad", "EURUSD --method zscore --threshold 3"),
    "patterns_detect": ("BTCUSD --timeframe H1 --mode candlestick", "BTCUSD --timeframe H1 --mode fractal --lookback 300"),
    "pivot_compute_points": ("BTCUSD --timeframe D1",),
    "portfolio_risk_decompose": ("--method bootstrap_historical", "--method filtered_historical --lookback 1000"),
    "regime_detect": ("BTCUSD --timeframe H1 --method hmm", "BTCUSD --timeframe H1 --method hmm --detail full"),
    "report_generate": ("EURUSD --template minimal", "EURUSD --template basic --detail standard"),
    "screener": ("--list-filters",),
    "strategy_validate": (
        "EURUSD --strategy ema_cross",
        """EURUSD --candidates '[{"id":"cross","type":"builtin_strategy","strategy":"ema_cross"}]'""",
    ),
    "trade_close": ("--ticket 123456789", "--ticket 123456789 --volume 0.05"),
    "trade_idea_compose": (
        "EURUSD --timeframe H1 --horizon 12 --template quick",
        "EURUSD --direction long --template standard --risk-pct 0.5",
    ),
    "trade_modify": ("--ticket 123456789 --price 1.065", "--ticket 123456789 --stop-loss 1.05 --take-profit 1.15"),
    "trade_place": (
        "EURUSD --volume 0.01 --order-type BUY --stop-loss 1.00 --take-profit 2.00 --dry-run true",
        "EURUSD --volume 0.01 --order-type SELL --stop-loss 2.00 --take-profit 1.00 --dry-run true",
    ),
    "trade_risk_analyze": (
        "--symbol BTCUSD --direction long --sizing method=fixed_fraction,risk_pct=1 --entry 66317 --stop-loss 65000",
        "--symbol BTCUSD --direction long --sizing method=fixed_fraction,risk_pct=1 --entry 66317 --stop-loss 65000 "
        "--take-profit 69000",
    ),
    "trade_stress_test": ("--shocks EURUSD=-1", "--shocks EURUSD=-1,XAUUSD=-3"),
    "wait_event": (
        "--max-wait-seconds 10",
        "EURUSD --timeframe H1",
        "EURUSD --max-wait-seconds 30 --watch-for order_filled",
        "--max-wait-seconds 30 --watch-for type=price_touch_level,symbol=EURUSD,level=1.16",
    ),
}


def example_lines(program: str, command: str, params: Sequence[Mapping[str, Any]]) -> List[str]:
    """Command lines to copy. What nobody can know before, such as the ID of a task, stands in <angle brackets>."""
    needed = " ".join(
        "EURUSD" if param["name"] == "symbol" else f"<{param['name']}>" for param in params if param["required"]
    )
    return [f"{program} {command} {words}".rstrip() for words in EXAMPLES.get(command, (needed,))]
