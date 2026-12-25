"""Trading risk analysis."""

from __future__ import annotations

import logging

from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ...utils.mt5 import ensure_mt5_connection_or_raise, mt5_adapter
from .._mcp_instance import mcp
from .gateway import create_trading_gateway
from .requests import (
    TradeRiskAnalyzeRequest,
    TradeStressTestRequest,
    TradeVarCvarRequest,
)
from .use_cases import (
    run_trade_risk_analyze,
    run_trade_stress_test,
    run_trade_var_cvar_calculate,
)

logger = logging.getLogger(__name__)


@mcp.tool()
def trade_risk_analyze(request: TradeRiskAnalyzeRequest) -> dict:
    """Find the volume of a new trade, and show what open positions and pending orders can lose at their stops.

    For the volume, pass `symbol`, `stop_loss` and `sizing`: fixed_fraction with
    `risk_pct`, or kelly, which derives the risk from win rate and average win and
    loss. Pass direction='long' or direction='short' as well, so that stop and
    target are checked against it. When `entry` is omitted, the live quote counts:
    ask for long, bid for short.

    The loss at the stop includes the commission that this account has paid
    before, or commission_bps_per_side. The volume keeps the limits of mtdata, of the broker and of the margin.
    strict_risk=True refuses the trade if the broker's smallest volume risks more
    than wanted.
    Stops say nothing about how likely a loss is. For that, use
    `trade_var_cvar_calculate`.
    """
    return run_mt5_logged_operation(
        logger,
        operation="trade_risk_analyze",
        symbol=request.symbol,
        func=lambda: run_trade_risk_analyze(
            request,
            gateway=create_trading_gateway(
                adapter=mt5_adapter,
                ensure_connection_impl=ensure_mt5_connection_or_raise,
            ),
        ),
    )


@mcp.tool()
def trade_var_cvar_calculate(request: TradeVarCvarRequest) -> dict:
    """Estimate how much the open positions can lose in a day (VaR and CVaR).

    By default this covers all open positions until the end of the next daily bar.
    Pass `symbol` for the positions in one symbol, and `timeframe` with
    `horizon_bars` for another holding period. Stop losses are not considered.
    For stop-loss exposure and new-trade lot sizing rather than statistical
    return-distribution risk, use `trade_risk_analyze`. For a lightweight
    execution snapshot that includes account, quote, open positions, and pending
    orders, use `trade_session_context`.
    """
    return run_mt5_logged_operation(
        logger,
        operation="trade_var_cvar_calculate",
        symbol=request.symbol,
        timeframe=request.timeframe,
        func=lambda: run_trade_var_cvar_calculate(
            request,
            gateway=create_trading_gateway(
                adapter=mt5_adapter,
                ensure_connection_impl=ensure_mt5_connection_or_raise,
            ),
        ),
    )


@mcp.tool()
def trade_stress_test(request: TradeStressTestRequest) -> dict:
    """Show what price changes that you choose would do to the open positions.

    This tool is read-only. It gives the profit or loss of each position and of all
    together, priced by MetaTrader's own calculator at the changed prices.
    """
    return run_mt5_logged_operation(
        logger,
        operation="trade_stress_test",
        shocks=request.shocks,
        func=lambda: run_trade_stress_test(
            request,
            gateway=create_trading_gateway(
                adapter=mt5_adapter,
                ensure_connection_impl=ensure_mt5_connection_or_raise,
            ),
        ),
    )
