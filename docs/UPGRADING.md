# Move from an older version

<!-- For a new row: names that are no longer valid belong in the columns "Gone" and "Before", and no others.
     tests/docs/test_upgrading.py then checks the row by itself. -->

**Audience:** Operator

**Plain English:** this page is for you if a program, a script, or a prompt of yours uses mtdata,
and you update from the version of 15 December 2026 or an older one. All 84 tools have kept their
names. But answers are shorter, some parameters are gone, some defaults are different, and orders
are checked more strictly. If you only use the website, or type a command now and then, skip this
page and go on with the [docs index](README.md).

**Related:** [Env vars](ENV_VARS.md) · [Trading safety](TRADING_SAFETY.md) · [Output contract](OUTPUT.md) · [CLI](CLI.md) · [AI assistant](MCP.md) · [Web API](WEB_API.md)

## Where to begin

Both versions call themselves 0.1.0. This tells them apart: only the new one shows
`--require-stop-loss` in `mtdata-cli trade_place --help`.

1. **Stop programs that send orders.** Read [Orders](#orders) before you start them again, and let
   them run on a demo account first.
2. **Install again** after `git pull`, for example with `pip install -e .`, because mtdata needs new
   packages. If you use the website, [build it again](WEB_API.md#start-api--open-ui).
3. **Compare your `.env`** with [Settings](#settings), and restart servers and AI assistants. If you
   have copied texts from [prompts/](../prompts), copy them again.
4. **Call each of your tools once.** A parameter that is gone is refused with `invalid_input` before
   anything runs, and the text often says what to write instead. The MCP server used to drop unknown
   names without a word, so a call can fail now that only seemed to work.
5. **Search this page** for the names that you use. Old ones are in the columns "Gone" and "Before".

## Settings

These are gone and have no effect any more:

| Gone | Instead |
|------|---------|
| `MTDATA_TRADE_GUARDRAILS_ENABLED` | Nothing. Each limit counts as soon as it is set, and it did before. `trade_account_info` lists yours in `guardrail_rules`. If that list is empty, nothing is limited. |
| `MCP_TRANSPORT` | Start the program for your way to connect: `mtdata-stdio`, `mtdata-streamable-http`, or `mtdata-sse`. |
| `FINVIZ_SCREENER_MAX_ROWS`, `MTDATA_TRAIN_TIMEOUT_INSTANT_SECONDS`, `MTDATA_FORECAST_HEARTBEAT_SECONDS`, `MTDATA_FORECAST_ORPHAN_STALE_SECONDS`, `MTDATA_FORECAST_CANCEL_GRACE_SECONDS`, `MTDATA_FORECAST_SWEEPER_SECONDS` | Nothing. |

These are new, or mean something else:

| Setting | What is different | What to do |
|---------|-------------------|------------|
| `MT5_SERVER_TZ` | It takes `America/New_York+7`, the clock of most forex brokers. `Europe/Athens`, the example of the old guide, is an hour off for about four weeks a year. Without a value, mtdata now looks for the clock in the stored bars. | Set `America/New_York+7` if your daily candles end at 17:00 in New York ([how to tell](TIMESTAMPS.md#the-brokers-clock)). |
| `MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT` | It is compared with the margin level that an order leaves behind. Before, it was the level without the order, so the first one passed whatever its size. | Orders can be refused now that went out before. |
| Limits for orders, and `MTDATA_ORDER_MAGIC` | A negative limit, a number that cannot be read, a line without `=`, or one with two settings blocks all new orders. Before, a negative limit did not count, and a wrong magic number became 234000. Servers that run already notice a change in the file before the next order. | Look at `warnings` of `trade_account_info`. They name the setting. |
| `MT5_LOGIN`, `MT5_SERVER`, `MT5_PASSWORD` | Without the password, mtdata works on this account only, and never logs in. Before, that was an error. With the password, a server no longer logs in again if you have changed the account by hand. It refuses everything until yours is back. | If you also trade by hand in the same terminal, [leave the password out](ENV_VARS.md#mt5-connection). |
| `MTDATA_TRADE_IDEMPOTENCY_DB` | A relative path starts in `~/.mtdata`. Before, it started where each program was started. | Move your file there, or write the full path. |
| `MT5_LOGIN`, `MT5_TIME_OFFSET_MINUTES` | With a wrong value in `.env`, programs stop. Before, they went on with the account that was open, or without the offset. | Correct the value. |
| `MTDATA_ENV_FILE` | New: it names your settings file. Without it, an installed package now also finds a `.env` in the folder where you start it, or above. From that one, it takes only the account, the clock, the limits for orders, and hosts, ports, and tokens. | Check in the log of the server which file it reads, and which lines do not count. |
| `MCP_AUTH_TOKEN`, `WEBAPI_AUTH_TOKEN` | If other computers can reach a server, also through a proxy, it needs a token of at least 24 characters that is no example from the guides. Otherwise it does not start, or refuses what comes through the proxy. | [Create a new token](ENV_VARS.md#mcp-server). |
| `MTDATA_OPTIONS_PROVIDER` | The default is `auto` instead of `yahoo`. With a key for Tradier, option chains now come from there. | Set `yahoo` to stay with Yahoo. |
| `MTDATA_ENABLE_MARKET_DEPTH_FETCH`, `MTDATA_MCP_TOOLS` | MCP servers offer `market_depth_fetch` only if the first is `1`. The second is new, and [offers fewer tools](MCP.md#fewer-tools-more-room) if you want that. | Set the first one if you use the tool. |

## Orders

Does a program trade for you? Then read all of this part. It only says what is different; the guide on
[trading safety](TRADING_SAFETY.md) explains the rest. As before, nothing is sent without `dry_run=false`.

### Sent now, but not before

| Request | Good to know |
|---------|--------------|
| An order with a stop loss, but without a take profit | `require_stop_loss` replaces `require_sl_tp` and asks for the stop loss only. If your program must never send an order without a target, let it look for the warning `no_take_profit` in the preview. |
| An order when the last quote is 10 to 60 seconds old, or when bid and ask are equal | Such orders failed in quiet markets. |
| A close, however old the quote is, and also while the market is closed | The broker decides. After 10 seconds without a quote, you get the warning `quote_stale`. |
| The same request with the same `idempotency_key`, if the broker had clearly refused the first one | Before, you got the old refusal again. Now the order can be filled. |
| An order without levels that adds to a position or makes it smaller, on [accounts with one position per symbol](TRADING_SAFETY.md#accounts-with-one-position-per-symbol) | The position keeps its stop and target. With `require_sl_tp=false`, an order that added to it went out before, too, but removed both. |
| A close of more lots than your broker takes in one order | mtdata sends several orders. |

### Refused now, but not before

| Request | `error_code` |
|---------|--------------|
| A name that the tool does not have, such as `sl` instead of `stop_loss`. Over MCP, such names were dropped, and an order could go out without its stop. | `invalid_input` |
| A stop loss below a fifth of the price, or above five times the price, in `trade_modify` as well. Most likely it is a distance and not a price. | `stop_loss_too_far` |
| A stop loss at which you would lose more than your equity. This also counts for `trade_modify`, if the stop loss is new or further away than the old one. | `stop_loss_exceeds_equity` |
| A take profit between bid and ask | `invalid_take_profit` |
| A new price from the broker that is further from your first quote than `deviation` allows. Before, each new price got the full distance again. | `price_moved_beyond_deviation` |
| An order with levels of its own that adds to a position, on accounts with one position per symbol. Move the levels with `trade_modify`. | `netting_position_protection_conflict` |
| A pending order on such an account that breaks your limits through what its fill does to the position, and any other order that does so while it waits | `trade_guardrail_blocked` |
| A new price, limit, or end of a pending order that your limits would refuse as a new order, for example with trading switched off. You can still cancel it, or move its stop closer. | `trade_guardrail_blocked` |
| An order, a change that raises the risk, or a close without a ticket, after somebody has logged in to another account in MetaTrader. It goes out once a preview has shown the new account. | `account_changed` |
| A time or date without a time zone as `expiration`, over MCP and the Web API. It counted on the clock of the PC. Write 2027-01-15T18:00Z for UTC, or set `CLIENT_TZ`. | `invalid_pending_expiration` |
| A pending order that ends in less than a minute | `invalid_pending_expiration` |
| `trade_modify` without a new value. Over MCP, that was a success. | `no_modification_fields` |
| `trade_close` with `target=pending` and a `deviation` or `close_priority`, which are only for positions | `invalid_close_target_options` |
| An order, or a change that raises the risk or moves a waiting order, if it had to wait for more than 30 seconds because MetaTrader or the server was busy. Check the price, and call again if you still want it. | `cancelled_before_send` |
| Over MCP also a close that had to wait so long, and any live request that your client has cancelled | `cancelled_before_send` |
| An option that stands in a command twice. Before, the last one counted, also with `--dry-run`. | `invalid_input` |

### Sent differently

| What | Before | Now |
|------|--------|-----|
| Slippage that is allowed without a `deviation` | 20 points | twice the spread, and at least 20 points |
| Your `comment` | signs such as brackets were removed | it goes out as you write it. A program that finds positions by it may have to look for another text. |
| The comment of mtdata, if you give none | "mtdata order" | with a mark at the end, such as "mtdata order 3f9a1c2b" |
| The comment of what stays open if you close a part | "mtdata close" | that of the position |
| A date as `expiration`, such as "31 Dec 2026" | some spellings meant the start of the day | always its end. `DAY` works, too, and ends are rounded up to a full minute. |
| No `expiration`, at a broker that takes only orders for the day | refused by the broker | the order ends today, with the warning `order_ends_today` |
| A pending order that the broker stores without its stop loss | it waited like that | mtdata sets the stop. If that fails, it cancels the order and answers `protection_not_applied`. |
| `trade_close` with `target=all_exposure` | closed the positions first | cancels the pending orders first, so that none is filled meanwhile |
| `pnl_filter` and `close_priority` | without swap | with swap, so they can choose other positions |

**Keys against double orders.** An `idempotency_key` still keeps an order from being sent twice, now for
each account by itself. The answer to a repeated request has `order_sent=false` next to `duplicate=true`,
and `message` tells how things are at present. The first answer is in `original_outcome` of `detail=full`.

### Fields of the order tools

| Tool | Before | Now |
|------|--------|-----|
| `trade_place` | `position_ticket`; `order` for a pending order | `ticket` |
| `trade_place` | `filled_volume`, `remaining_volume`; `requested_price`, `requested_sl`, `requested_tp`, `requested_expiration` | `volume`, and `unfilled_volume` if something is missing; `price`, `stop_loss`, `take_profit`, `expiration` |
| `trade_place` | `execution_status`, `retcode`, `broker_message` | only after a failure, or with `detail=full` |
| `trade_place` as a preview | `validation_passed`, `margin_sufficient`, `validation` | `preview_ok`; `blockers` with the codes of all reasons |
| `trade_modify` | `position_ticket`, `pending_order_ticket`; `applied_sl`, `applied_tp`, `applied_price` | `ticket`; `new_stop_loss`, `new_take_profit`, `new_price`, each with its old value, such as `previous_stop_loss` |
| `trade_close` | `execution_status` | `result`: `closed`; `reduced` if only a part was to be closed; `cancelled`, `partly_closed`, `not_closed`, [and others](TRADING_SAFETY.md#what-became-of-a-live-close) |
| `trade_close` | `filled_volume`, `close_price`, `position_volume_remaining_estimate`, `pnl` | `closed_volume`, `price`, `position_volume_left`, and `net_pnl` with swap and commission |
| `trade_close` of several, or as a preview | `closed_positions.results`; `total_volume`, `total_profit` | `closed_positions` is the list itself; `close_volume`, `close_net_profit` |
| `trade_get_open`, `trade_get_pending` | `items.time`; `total_count` and other fields for paging at the top | `items.open_time` of positions, `items.placed_time` of orders; `pagination.total` and so on |
| `trade_history` | `items.attributed_magic`; times on the clock of `CLIENT_TZ` | `items.magic`; times in UTC |
| `trade_journal_analyze` | `sample_size`, `sample_quality`; averages of closing deals | `summary.closed_deals`, `assessment`; averages of positions, so that one that is closed in three parts counts once |
| `trade_account_info` | `account_risk_status=healthy` | `account_risk_status=normal` |
| `trade_session_context` | `open_positions.time`; nothing if a position has no stop loss | `open_positions.open_time`, `side`, `entry_price`; `sl` is `null` then |
| `trade_risk_analyze` | a volume of 0 if even the smallest one risks too much | `success=false` with `error_code=risk_too_small_for_min_lot` |
| `trade_idea_compose` | `idea_eligible`, `action`, `gates`, `geometry`, `sizing` | `order_ready`, `decision`, `blockers`, and `order` with the arguments for `trade_place` |
| `wait_event` | `matched_event`, `boundary_event`, `next_candle_close_utc` | `event`, with its details beside it; `closed_candle`; `boundary_utc` |

`account` is new in each preview and live answer of `trade_place`, `trade_modify`, and `trade_close`. It names the
kind of the account and its server, such as "demo, ICMarketsSC-Demo". Let your program compare it with the one that
you mean ([why](TRADING_SAFETY.md#if-another-account-is-logged-in)).

`wait_event` also behaves differently. The end of a candle is a success, even if you watch for something
else: `status=boundary_reached` and `matched=false`. If only a part of a position is closed, the event is
`position_reduced`, not `position_closed`. `stop_threat` and `pending_near_fill` need a `distance`,
`price_change` a `threshold_mode`. If somebody logs in to another account, a wait for orders or positions ends with
`account_changed`. An MCP server refuses a 17th wait at the same time (`too_many_waits`).

### Error codes of orders

One code used to stand for nearly everything. Now it names the reason, and `remediation` says what to do.
After [some of them](TRADING_SAFETY.md#what-became-of-a-live-order) you must not simply repeat the order.

| Before | Now |
|--------|-----|
| `trade_place_error`, `preview_blocked` | for example `missing_stop_loss`, `quote_stale`, `market_closed`, `not_enough_money`, `symbol_close_only`; `trade_guardrail_blocked` for your own limits |
| `trade_modify_error` | for example `invalid_stop_loss`, `invalid_take_profit`, `invalid_pending_price`, `order_frozen` |
| `trade_close_error`, `tick_stale` | for example `market_closed`, `position_changed`, `ticket_changed` |
| `ticket_not_found` for something that has ended | `position_closed`, `order_already_filled`, `order_gone` |
| no code, if an order was filled only in part, or not yet | `partially_filled`, `order_queued` |
| `idempotency_conflict=true`, `idempotency_in_progress=true` | `idempotency_key_conflict`, `idempotency_request_in_progress` |
| `market_not_open_for_new_positions` in `trade_session_context` | for example `market_closed_weekend`, `symbol_close_only`, or by your own settings `trading_disabled` and `max_floating_loss` |

**Over the Web API,** read `success` after a live order also if the status is 200. That is the status of
every request that the broker has taken, whatever went wrong after it. A lost reply was a 400 before, and
a program that repeats after an error could trade twice. 502, 503, and 504 mean that nothing was sent.

## Parameters that are gone

| Gone | Tools | Instead |
|------|-------|---------|
| `require_sl_tp` | `trade_place` | `require_stop_loss`. It is true by default, so leave it out unless you want no stop loss. |
| `as_of` | `forecast_tune_optuna`, `forecast_tune_genetic`, `forecast_optimize_hints` | `end` |
| `timeout` | `forecast_tune_optuna` | `max_search_time_seconds` |
| `fitness_metric` | `forecast_optimize_hints` | `metric` |
| `population`, `generations`, `crossover_rate`, `mutation_rate` | `forecast_optimize_hints` | `n_trials`, the number of settings to try |
| `last_n_bars`, `fetch_limit` | `patterns_detect`, `regime_detect` | `lookback` |
| `cost_model` | `strategy_backtest`, `strategy_validate` | nothing for the real spreads of the broker, or `spread_bps` for a fixed one |
| `cost_bps` | `forecast_barrier_backtest` | `spread_bps`, `slippage_bps`, `commission_bps_per_side` |
| `template` | `trade_idea_compose` | nothing, or `stop_loss_pct` and `take_profit_pct` |
| `page` | `equity_profile` | `offset` |

Simply leave these out:

| Gone | Tools |
|------|-------|
| `mode`, `fitness_weights`, `trade_threshold`, `spread_bps`, `slippage_bps`, `commission_bps_per_side` | `forecast_tune_optuna`, `forecast_tune_genetic`, `forecast_optimize_hints`: they look for small errors, not for profit |
| `n_jobs`, `storage`, `study_name` | `forecast_tune_optuna` |
| `denoise`, `allow_noncausal_denoise` | `forecast_barrier_prob`, `forecast_barrier_optimize`, `labels_triple_barrier` |
| `purge_bars`, `embargo_bars`, `bootstrap_samples`, `seed` | `strategy_validate`, `cross_correlation` |
| `min_strength`, `min_gap`, `ensemble_weights`, `target`, `threshold` | `patterns_detect`, `regime_detect` |
| `volume_weighting`, `reaction_bars`, `adx_period`, `decay_half_life_bars`, `reference_price` | `support_resistance_levels`, `confluence_levels`, `volume_profile_levels` |
| `valuation_date`, `calendar`, `maturity_basis` | `options_heston_calibrate` |
| `transform`, `column_style`, `return_basis` | one each, in this order: `trade_var_cvar_calculate`, `trade_history`, `temporal_analyze` |
| `normalize` | `causal_discover_signals` |
| `lookback` | `market_scan` |

Some values are gone, too:

| Gone | Parameter | Tools | Instead |
|------|-----------|-------|---------|
| `buy`, `sell` | `side` | `trade_journal_analyze` | `short` instead of buy, and `long` instead of sell: it counts positions, and a purchase closes a short one. |
| `ensemble`, `wavelet` | `method` | `regime_detect` | `hmm`, `garch` |
| `sf_garch`, `sf_historicaverage`, and 17 other methods of StatsForecast | `method` | `forecast_generate` | The error says why, and what fits. |
| `FhPlexForecaster`, `ChronosForecaster`, and all others of sktime that load models or run a text from their settings | `method` | `forecast_generate` | For Chronos and TimesFM, the methods of mtdata itself. The tool forecast_list_library_models lists what is left of sktime. |
| `vmd`, `eemd`, `ceemdan`, `lms`, `rls`, `preaverage` | `denoise` | `data_fetch_candles`, and all others that take it | `butterworth`, `emd`, `kalman`, `ema` |
| `umap`, `tsne`, `laplacian` | `dimred` | `forecast_generate`, and all others that take it | `pca` |
| `win_rate`, `sharpe_ratio`, `avg_directional_accuracy`, and all others that do not measure errors | `metric` | `forecast_tune_optuna`, `forecast_tune_genetic` | `avg_rmse` |

With `library=sktime`, an unknown name is an error now. Before, the forecaster with the most similar name
ran. In `indicators`, the helper functions fibonacci, lag, max, min, sum, and cdl are unknown; rolling_max,
rolling_min, and rolling_sum still work. The barrier tools take at most 1,000,000 for `n_sims`.

Some settings inside `params` are gone as well; the error `unknown_parameter` lists those that a method
takes. On the command line, `--precision` only knows `auto` and `full`, and `--print-config` is gone.

With `quantity=volatility`, `forecast_generate` refuses `target_spec`, `features`, `model_id`, `async_mode=true`,
and any `model_cache` but the default. Without it, `proxy` is refused. They never had an effect there, and
nothing said so.

## Defaults that have changed

The same call gives another result here. The last column brings the old one back.

| Tool | Before | Now | For the old way |
|------|--------|-----|-----------------|
| `data_fetch_candles` | the first 20 candles after a `start`; 5 bars for the indicator `bbands` | up to 300 candles; 20 bars | `limit=20`, `indicators=bbands(5,2)` |
| `forecast_generate` | `theta` on 300 bars without a range; stored each model that it trained | the average of three methods on 1,000 bars, with a 90% range, or `adaptive` for volatility; stores none | `method=theta`, `lookback=300`, `ci_alpha=0`, `model_cache=reuse` |
| `forecast_volatility_estimate` | `ewma` | `adaptive` | `method=ewma` |
| `forecast_conformal_intervals` | 95% range of `theta`, tested on 50 past forecasts | 90% range of the average, tested on up to 200 | `method=theta`, `ci_alpha=0.05`, `steps=50`, `spacing=20` |
| `forecast_backtest_run` | 5 past forecasts, each of them traded, without costs | 50, at all hours of the day; only those that can pay for a trade are traded, with the real costs of your broker | `steps=5`, `spacing=20`, `trade_threshold=0`, `spread_bps=0`, `slippage_bps=0`, `commission_bps_per_side=0`, `include_financing=false` |
| `strategy_backtest` | averages of 10 and 30 bars, on 500 bars | 20 and 50, on 2,000 bars | `fast_period=10`, `slow_period=30`, `lookback=500` |
| `strategy_backtest`, `strategy_validate` | spread, and 1 bp of slippage | spread, 0.2 bp, your own commission, and overnight interest | `slippage_bps=1`, `commission_bps_per_side=0`, `include_financing=false` |
| `strategy_validate` | the RSI rule left at a target, a stop, or after some bars; a gain counted up to a p-value of 0.05 | `rsi_reversion` holds a trade as long as the RSI stays in its zone, as in `strategy_backtest`; up to 0.025 | `strategy=rsi_reversion_event`, `significance_alpha=0.05` |
| `forecast_barrier_backtest` | learned from 250 bars, no costs | learns from as many as the live tools, with real costs | `lookback=250`, `spread_bps=0`, `slippage_bps=0`, `commission_bps_per_side=0` |
| `forecast_barrier_optimize` | tried fixed distances | tries distances that fit the market | `grid_style=fixed` |
| `forecast_barrier_prob`, `forecast_barrier_optimize` | the spread as the only cost; your `sigma` unchanged | also the commission of your past deals, and 0.2 bp of slippage; your `sigma` scaled to the coming hours | `commission_bps_per_side=0`, `slippage_bps=0` |
| `market_snapshot` | a forecast of 8 bars; the regime by `method=hmm` | 12 bars; the regime that `regime_detect` names by default | `horizon=8` |
| `labels_triple_barrier` | 50 bars, no spread | 2,000 bars, and each trade pays the spread | `lookback=50`, `spread_bps=0` |
| `trade_var_cvar_calculate` | loss of an hour, by past moves as they were | loss of a day, by past moves at the present volatility: several times as much | `timeframe=H1`, `method=historical`, `lookback=500` |
| `portfolio_risk_decompose` | 1 and 5 hours | 1 and 5 days | `timeframe=H1` |
| `trade_risk_analyze` | no commission | the average of your past deals. The volume also respects your limits and leaves enough margin. | `commission_bps_per_side=0` |
| `strategy_validate` | `rsi_reversion` left at a target, a stop, or after 12 bars | it holds its signal, as in `strategy_backtest` | `strategy=rsi_reversion_event` |
| `trade_idea_compose` | target 2 and stop 3 usual moves away | both 1 usual move away, so the volume is about three times as large | `take_profit_pct`, `stop_loss_pct` |
| `trade_journal_analyze` | the last 7 days | the last 30 days | `minutes_back=10080` |
| `support_resistance_levels`, `confluence_levels` | 200 bars, levels within 5% | 500 bars, at any distance | `lookback=200`, `max_distance_pct=5` |
| `temporal_analyze` | weekdays | hours, on bars below D1 | `group_by=dow` |
| `forecast_models_cleanup` | 10 models at once | all that match, up to 500 | `limit=10` |

**Dates.** A `start` without an `end` reaches until now. Many tools, such as `forecast_generate` and
`regime_detect`, used to take the first bars after it, which could be months old. An `end` includes the whole
day, month, or year that it names; "Dec 4" used to be its first moment. Dates with dots put the day first.

## Answers

- **The default is short.** `detail=compact` has the result and what is unusual. What is normal is
  left out, so an answer without `warnings` is good news. For more, ask for `detail=standard` or
  `detail=full`, or name a field in [`output_fields`](OUTPUT.md#field-selection-output_fields).
- **The schema of a tool lists the levels of `detail`** that change its answer. The others still work, and mean
  `compact`.
- **Numbers** have as many digits as they are worth, and a missing one is `null`. The first candles
  without enough bars for an indicator have `null`, too; they were left out before.
- **Times** in UTC end in `Z`. Others name their distance from UTC, such as `-06:00`, so read them as times
  and not as texts. Without `CLIENT_TZ`, answers are in UTC; before, `temporal_analyze`, `pivot_compute_points`,
  and a few others took the clock of the PC. `data_as_of` of scans, and `period_end` of correlation and
  cointegration, are now the end of the last bar, as in all other tools, and no longer its beginning.
  **Units** are in the names: `_pct` means percent, and 1.0 is 1%.
- **Warnings** have a `code` only if a program may have to react, or may want to leave them out, such as
  `indicators_include_forming_bar` for a candle that has not closed. "data_warning" is gone.
- **Quotes** are usable for 60 seconds instead of 10; `usable_for_live_trading` follows that.
- **Failures** can be told apart. Over MCP, `isError` is true whenever `success` is false, also for a
  blocked preview. On the command line, status 2 means that the command itself is wrong, and 1
  [everything else](CLI.md#exit-codes). The Web API gives a wrong request 422, an unknown symbol 404,
  and [so on](WEB_API.md#response-style). Before, MCP marked few failures, and most had status 1 or 400.

| Before | Now |
|--------|-----|
| `cli_invalid_arguments`, `cli_missing_required`, `tool_param_error`, `web_api_validation_error` | `invalid_input` |
| `tool_error`, `data_fetch_candles_invalid_date`, `data_fetch_ticks_invalid_date` for a date that cannot be read | `invalid_datetime` |
| `forecast_as_of_in_future`, `report_end_in_future`, `trade_idea_as_of_in_future`, `invalid_input` for a time in the future | `future_date_range` |
| `history_unavailable`, `insufficient_data`, `no_data_for_range`, `tool_error` for a period without bars | `no_data`. If MetaTrader is still loading the bars, it is `stale_data`: try again in a few seconds. |
| `market_ticker_mt5_connection`, `MT5_CONNECTION`; `trade_session_context` called it a success | `mt5_connection_error` if no terminal answers. If the terminal has lost its broker, it is `mt5_broker_connection_error`: an error for orders, and a warning next to prices. |
| `portfolio_mark_unusable` because a market is closed, for example on weekends | no error any more: the last quotes count, with the warning `market_closed` |

**Fields.** `market_ticker`, `data_fetch_ticks`, `symbols_list`, and `market_depth_fetch` have the same as
before, except for `quality` in the short answer of `data_fetch_ticks`: it was a text or an object, and is always an
object with `status` now. Those of the order tools are [above](#fields-of-the-order-tools).

| Tool | Before | Now |
|------|--------|-----|
| `symbols_describe` | `details.price_change_pct` | `details.day_change_pct` |
| `market_status` | `data_age_seconds`, `usable_for_live_trading` | `quote_age_seconds`, `can_open_new_positions` |
| `market_microstructure_analyze` | `summary.spread`, in pips or points | `summary.spread_pips` for forex, `summary.spread_points` for all others |
| `market_scan`, `symbols_top_markets`, `market_radar` | the live change counted from the close before the last one, to the middle of the quote | `live_price_change_pct` counts from the last close, to the bid |
| `data_fetch_candles` | `data.spread`, `data.spread_points`; `truncated`, `limit_reached` | `data.spread_low`, `data.spread_low_points`, because it is the lowest spread inside the bar; `range_complete`, `pagination.has_more` |
| `forecast_generate` | the forecast went on from the last close, `last_price`; `forecast_vs_last_price.direction_status`, `forecast_vs_last_price.horizon_delta` | it goes on from `current_price`, the price of the running bar; `forecast_vs_last_price.direction_actionable`, `forecast_vs_last_price.horizon_delta_pct` |
| `forecast_volatility_estimate` | `data_window`, `bars_per_year`, `last_bar_open` | only with `detail=standard`. New is `expected_move`, in units of the price. |
| `forecast_conformal_intervals` | `empirical_coverage`, such as 0.95 | `range_check.inside_pct`, such as 95 |
| `forecast_backtest_run` | `results`, by the name of the method | `ranked_methods`; `recommendation` says whether one beat the simplest forecast |
| `strategy_backtest` | `last_signal`, `summary.metrics_reliability` | `last_historical_signal`; `evidence` says whether the trades gained more than luck explains |
| `strategy_validate` | fractions: `net_expectancy`, `expectancy_ci_95`, `win_rate`, `max_drawdown`; `holm_adjusted_p_value`, `evidence.criteria` | percent: `avg_return_per_trade_pct`, `confidence_interval_95_pct`, `win_rate_pct`, `max_drawdown_pct`; `p_value`; `verdict` and `evidence.explanation` say it in words |
| `forecast_tune_optuna`, `forecast_tune_genetic` | `best_method`, `best_params`, `best_score` | `recommendation`, `params_per_method`, `ranked_settings` |
| `strategy_backtest` | `is_signal`, `signal_status`; `summary.net_return`, `summary.gross_return`, `metrics.cumulative_return` as fractions | `evidence` with the verdict; `summary.net_return_pct`, `summary.gross_return_pct` |
| `strategy_validate` | `rankings.net_expectancy`, `rankings.win_rate`, `rankings.max_drawdown` as fractions; `rankings.expectancy_ci_95`; `rankings.holm_adjusted_p_value`, `rankings.sharpe`, and other figures on chance | `rankings.avg_return_per_trade_pct`, `rankings.win_rate_pct`, `rankings.max_drawdown_pct`; `rankings.confidence_interval_95_pct`; one `rankings.p_value` |
| `forecast_barrier_prob` | `probability_edge`; `barrier_unit=percent` | `ev_pct`, what a trade brings on average, and `recommendation`; `barrier_unit=pct` |
| `forecast_barrier_optimize` | no pair at all if none pays | `best` is then the pair that loses least, so look at `best.viable` |
| `support_resistance_levels`, `confluence_levels` | `score`, and rows in its order; distances from the middle of the quote | no score, and the nearest row comes first; distances from the bid, like the prices of candles |
| `pivot_compute_points` | `pivot`, `levels.PP`, `levels.R1` | rows of `levels` with `level` and `price` |
| `volume_profile_levels` | `poc.price`, `vah.price`, `val.price` | `poc`, `vah`, `val` |
| `patterns_detect` | `top_patterns`, `highlights`, or one section for each mode; `match_score`, `confidence`, `bias` | one list, `patterns`; `direction`, and no score. For all modes together, `detail=full` has the first 20 rows of each; `top_k` asks for more. |
| `regime_detect` | labels such as `ranging`, `bullish`, or `low_vol`; `regime_confidence`, `trend_strength` | `current_regime.label` is `calm`, `normal`, or `volatile`; `trend.direction` tells where the price went |
| `temporal_analyze` | `best.group_label`; weekdays and hours as numbers | `best` is a name such as "08:00", or `null` |
| `trade_var_cvar_calculate` | `summary.horizon_bars`, `summary.timeframe` | `summary.holding_period`; `summary.var` and `summary.cvar` have kept their names |
| `news` | `returned`; `bucket_truncation` with true or false | `pagination.returned`; the number of rows that are left out |
| `calendar` | a total for every list | `pagination.total` can be `null` for economic releases; then look at `total_lower_bound` |
| `options_chain`, `options_barrier_price` | `contract_as_of`; `theta`; `vega` | `last_trade_at`; `theta_per_day`; `vega_per_vol_point`, in `options_barrier_price` a hundredth of the old number |

**Routes of the Web API.** The headlines of `GET /api/session-strip` have a route of their own,
`GET /api/news`. `GET /api/pivots` takes D1 without a `timeframe`, not H1. Names that a route does not
know are refused, and so is a forecast with `async_mode=true` or `model_cache=reuse` without your token. If
you have not set one, the API answers only [requests that name this computer](WEB_API.md#authentication),
and nothing that another website links to or shows as an image. `/ready` says 503 while MetaTrader is closed,
and no longer starts it. A request of more than 4 MB gets 413, and other websites cannot show `/app` in a frame.
`GET /health` also names the version now, so let a monitor look for `"status":"ok"` and not for the whole answer.

## Once after the update

- **Stored models** are trained again. `forecast_models_list` marks the old ones with a `problem`,
  and a forecast with an old `model_id` ends with `forecast_model_unusable`.
- **Settings from an older search** were found with few tests and belong to other defaults.
  [Search again](forecast/TUNING.md), or go on without them.
- **Do not repeat an order across the update.** An `idempotency_key` of the old version still keeps
  it from being sent twice, but the answer is `idempotency_key_conflict`.
- **Numbers that you have saved** do not compare with new ones: VaR, odds of the barrier tools, levels,
  smoothed prices, and the indicators `ad`, `adosc`, `cmf`, and `psl`, whose formulas were wrong.
- **Extras:** leave `pattern-search-hnsw` and `dimred-ext` out of `pip install`. They are gone.
