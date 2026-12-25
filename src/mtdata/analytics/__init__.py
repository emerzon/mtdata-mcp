"""Read-only trading analytics engines built from MT5-native data.

Implementation is split by engine:

- ``engine_common`` — shared frames, windows, ticks, rates
- ``microstructure`` — ``analyze_microstructure``
- ``execution_quality`` — ``analyze_execution_quality``
- ``strategy_backtest`` — ``strategy_backtest``, one rule trade by trade
- ``strategy_validate`` — ``validate_strategies``, does a rule beat chance
- ``strategy_signals``, ``trade_costs``, ``trade_performance`` — shared by both
- ``trade_plan`` — costs and odds of a planned trade, for ``trade_idea_compose``
- ``portfolio_risk`` — ``decompose_portfolio_risk``
- ``relative_strength`` — ``rank_relative_strength``
- ``market_scan`` — ``scan_symbols`` and ``rank_symbols``, for all tools that scan the market
- ``time_groups`` — what happens at each hour, session, weekday or month, and what of it is more than chance
- ``cycles``, ``bar_outliers``, ``volatility_cones`` — the statistics of the diagnostic tools
- ``barrier_labels`` — what came first after each past bar, the target or the stop
- ``market_state`` — how volatile a market is now, and whether its price goes somewhere
- ``volatility_changes`` — when the volatility of a market changed
- ``volatility_phases``, ``rolling_features`` — calm and volatile phases of a market

``engines`` re-exports the public functions and the helpers tests import.
"""

