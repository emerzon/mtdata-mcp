# MT5-native advanced analytics

**Audience:** User

Five **read-only** tools for when the basic chart is not enough: how tight the quote is, how your fills behaved, whether a rule held up out of sample, how portfolio risk splits, and which names led.

You do not need a second data vendor — these read the connected MetaTrader 5 terminal. Skip this page until [SAMPLE-TRADE.md](SAMPLE-TRADE.md) feels comfortable.

**Dense terms:** [Microstructure](GLOSSARY.md#microstructure) · [Execution quality](GLOSSARY.md#execution-quality) · [Relative strength](GLOSSARY.md#relative-strength) · [VaR / CVaR](GLOSSARY.md#var-value-at-risk) · [Spread](GLOSSARY.md#spread)

**Related:** [Trading risk](TRADING_RISK.md) · [CLI](CLI.md) · [Example workflow](EXAMPLE.md) · [Glossary](GLOSSARY.md)

## Tick microstructure

`market_microstructure_analyze` says how wide the spread of a symbol is, how often
its quotes change, how long they pause, and how much its price moves:

```bash
mtdata-cli market_microstructure_analyze EURUSD --minutes-back 60 --json
```

`spread_pips` in the summary has these numbers for forex pairs. For other symbols it is
`spread_points`:

| Field | Meaning |
|-------|---------|
| `latest`, `recent_5m_median` | The spread now, and the usual one of the last five minutes. |
| `window_median`, `window_p95` | Half and 95% of all quotes in the window had this spread or a smaller one. |
| `window_mean` | The average over all quotes. Busy minutes have many, so this is close to what you pay in busy hours. |
| `window_mean_by_time` | The average over the time, in which each quote counts for as long as it lasted, but a minute at most. This is what you pay at a random moment. Over a whole day it can be several times as high, because spreads widen when little happens. |
| `regime` | `wider_than_window` or `tighter_than_window` if the latest spread is at least twice or at most half the median, and at least a point away from it. |

A spread of zero is a normal quote on accounts with raw spreads, so it counts. Quotes
without a bid or an ask, or with an ask below the bid, are left out;
`quote_coverage` tells how many are left.

With `--detail standard` you also get `liquidity_events`: up to ten minutes (or pieces
of `--bucket-seconds`) in which the median spread was at least twice as wide as usual,
and by a point or more. The list is empty if there were none.

The short summary marks one-sided and inverted latest quotes as
unsafe rather than treating them as unusually tight execution spreads. For the
default live window, a non-executable final stream update is reconciled with the
same current-quote policy used by `market_ticker`. The summary keeps that raw
event in `raw_update_quality` and `data_quality.latest_raw_update_quality` so a
valid carried quote does not hide feed diagnostics. Explicit historical windows
continue to report their final historical update without live reconciliation.
When a window has fewer than 20 usable ticks, the error reports the requested
window and observed count. Increase `--minutes-back` for a relative request,
or move/widen an explicit window with `--start` and `--end`; bar counts and
timeframes are not controls for this tick-based tool.

The window can be as long as you like: MetaTrader only has to load its newest
`--max-ticks` ticks (50,000 by default, 200,000 at most). An hour of most symbols
has far fewer. If a window has more, such as a busy hour of Bitcoin,
`data_quality.truncated` is true and a warning says since when the numbers count.

The result identifies the feed as `quote_only`, `trade_ticks`, or
`trade_volume`. With `trade_volume`, the longer answers add the volume-weighted
average price `vwap` and the balance of bought and sold volume. Quote pressure is a
proxy, not centralized FX order flow.

MT5 tick rows are complete snapshots. The analyzer uses the `flags` bitmask to
identify trade events, so a quote update that repeats the last price and volume
is not counted as another trade.

Volatility fields are deliberately distinct. The summary's
`mid_log_return_realized_volatility_observed_window` is the square root of
summed squared tick-to-tick log returns over the observed window. Bucket rows'
`mid_log_return_std_per_quote_update` is the population standard deviation of
tick-to-tick log returns inside that bucket. Both are decimal log-return
statistics over irregular quote updates and are not annualized. They are not
directly comparable with each other or across different window lengths;
`mid_return_observations`, duration fields, `units`, and
`estimator_scope.volatility_metrics` state the applicable basis.

## Execution quality

What did it cost you to get in and out of your trades? `trade_execution_quality` adds it up for
your past fills: the [spread](GLOSSARY.md#spread), the [slippage](GLOSSARY.md#slippage), which is
the difference between the price that you saw and the price that you got, and the fees of your
broker.

```bash
mtdata-cli trade_execution_quality
mtdata-cli trade_execution_quality --symbol EURUSD --days 30 --detail standard
```

Without a period, the answer covers the last seven days. It looks like this, with made-up numbers:

```
currency: USD
fills: 82
costs[4]{part,fills,amount,bps}:
  spread,82,56,0.31
  slippage,82,19.4,0.107
  commission_and_fees,82,57.4,0.318
  total,82,132.8,0.736
slippage[3]{kind,fills,amount,mean_bps,mean_range_95,median_bps,p90_bps,worst_bps}:
  market,60,15.8,0.12,"0.06|0.18",0.091,0.364,0.909
  stop,12,3.6,0.136,"0.046|0.227",0.136,0.273,0.273
  target,10,0,0,"0|0",0,0,0
price_improvement_pct: 21.7
market_order_latency_ms:
  median: 216
  p90: 275
  max: 300
markouts[3]{seconds,fills,mean_bps,mean_range_95,median_bps}:
  1,82,-0.33,"-0.424|-0.236",-0.364
  5,82,-0.325,"-0.42|-0.23",-0.364
  30,82,-0.477,"-0.634|-0.319",-0.409
```

Here, 82 fills cost 132.80 USD in all. That is 0.736 basis points (`bps`) of the value that was
traded; 100 basis points are one percent. Every fill pays half of the spread, so a trade pays it
once in full.

`slippage` says how much worse the prices were than they should have been, in money and in basis
points. Below zero they were better. What a fill is compared with depends on its `kind`:

| `kind` | What it is | Compared with |
|---|---|---|
| `market` | Your own orders at the market price | The quote when the order reached the broker |
| `pending` | Limit and stop orders that were filled | The price of the order |
| `stop`, `target` | Positions closed by their stop loss or take profit | The level that you had set |
| `forced` | Positions that the broker closed, for example in a stop-out | The quote at that moment |
| `unknown` | Fills whose order is missing in the history | Nothing |

The mean of few fills says little. `mean_range_95` shows where the true mean probably lies: if the
range contains zero, your slippage may be chance. It counts every fill as a new piece of evidence,
so it is too narrow if you often send many orders within a minute.

`price_improvement_pct` is the share of your market orders that got a better price than quoted.
`market_order_latency_ms` starts when an order arrives at the broker, so the way from your
computer is not in it.

`markouts` show where the price was some seconds after your fills. Above zero it went the way of
the trade. A fill starts with half of the spread as a loss, so the first seconds are nearly always
a little below zero. If later ones are far below, prices tend to go against you after you trade.

### Fills without a quote

Your terminal must still have the quote from the moment of an order. A quote counts until the
next one, and the tool accepts it up to 60 seconds later; `--quote-window-seconds` allows up to 300.
Brokers keep quotes for a limited time, so old fills may have none. Their fees count all the same.
Their spread stays unknown, and so does the slippage of market orders. The answer says how many
there are in `fills_without_quote`, and shows no `total` then.

### Choose what is examined

- `--magic 3001` keeps one strategy. A fill belongs to the strategy that opened its position, even if
  you closed it by hand. `trade_history` counts the same way.
- `--limit` is the number of fills, the newest first: 200 by default, at most 1,000.
- `--markout-seconds 1,60,900` looks at other moments, up to an hour after a fill.
- `--benchmark order_price` compares market orders with the price that they asked for. Many brokers
  do not store it.
- `--detail standard` adds tables of your market orders by symbol and side, by hour, and for currencies by
  trading session. Further tables show your pending orders by type, and the fees by symbol and per lot.
- `--detail full` adds every single fill, and what the fields mean.

Two positions that were closed by each other never met the market, so they are left out and counted
in `skipped`. The answer also does not say what you gained by waiting with a limit order. Orders that were
never filled would be missing from such a figure, so waiting would always look good.

## Did a trading rule beat chance?

`strategy_validate` trades one or more fixed rules on past bars, charges your broker's real
costs and says whether the result is more than luck:

```bash
mtdata-cli strategy_validate EURUSD --strategy ema_cross
```

[Test a trading rule on past prices](STRATEGY_TESTING.md) explains the answer, the costs and
how to compare several rules or forecasts.

## Fractions and percentages

Some tools report fractions of the price and others percentages. Convert before you copy a
number from one to the other:

| Source | Example value | Meaning | Convert for `unit=pct` barriers |
|--------|---------------|---------|----------------------------------|
| `forecast_volatility_estimate`, `volatility_horizon_pct` | `0.34` | 0.34% over the horizon | already percent-points |
| `labels_triple_barrier` / `forecast_barrier_prob` | `0.5` | 0.5% | already percent-points |
| `strategy_validate` barrier `tp_pct` / `sl_pct` | `0.5` | 0.5% | already percent-points |
| `strategy_validate` forecast thresholds | `0.005` | 0.5% | `0.5` percent-points |

## Portfolio risk decomposition

`portfolio_risk_decompose` shows which positions drive your portfolio's risk. It
returns VaR/CVaR for several holding periods, by default a day and a week (one and
five daily bars), each symbol's share of CVaR, concentration, prescribed stresses,
and optional proposed-trade incremental CVaR and margin.

It uses the same scenarios as
[`trade_var_cvar_calculate`](TRADING_RISK.md#trade_var_cvar_calculate). Both tools
agree on the same book, apart from differences of a few percent between simulated
paths:

- `method=filtered_historical` (default) replays past moves at the volatility
  expected now. `ewma_half_life` (default 30 bars) sets how quickly that volatility
  follows recent bars. For more than one bar it simulates `simulations` paths
  (default 20,000), and `seed` makes them repeatable.
- `method=bootstrap_historical` uses every past window once, exactly as it was, like
  `method=historical` in the other tool. `horizon_windows_available` says how many
  windows there are. It ignores `simulations` and `seed`, and rejects a non-default
  `ewma_half_life`.

By default, `lookback` covers eight weeks, but at least 2,000 and at most 20,000
shared returns. That supports estimates at 99%. Each symbol needs at least 100 usable
returns, which takes at least 101 completed candles. Returns must share both their
start and end times across symbols, so a symbol that trades around the clock is loaded
further back until it covers the same period as the others.
`data_quality.aligned_coverage` compares the shared returns with the symbol that has
the fewest bars. A warning appears when a tail contains fewer than five independent
observations.

`holding_periods` says how long the coming bars of each horizon are
[likely to last](TRADING_RISK.md#how-long-the-holding-period-really-is), because a
night or weekend can be part of them.

Exposures come from MT5's profit calculator. They are exact for the smallest
volumes, and pairs that start with your account currency, such as USDJPY in a USD
account, are converted at the new price.

At 95% confidence, CVaR averages the worst 5% of simulated outcomes. When
several scenarios tie at the cutoff, they share the remaining weight equally.
This keeps component contributions independent of scenario order. If that
average is a gain, reported loss and component CVaR are both zero.

When `proposed_trade` is supplied, its symbol is resolved against the broker
catalog and its volume is validated against that symbol's minimum, maximum, and
lot step before any scenarios run. Invalid requests return the constraints and
the nearest valid volume instead of modeling a trade the broker would reject.
`side` accepts `buy`/`sell` or `long`/`short` and is echoed as canonical
`buy`/`sell`. The proposed trade is marked from one frozen quote snapshot
(`ask` for buy, `bid` for sell) and the response includes `mark_price`,
`mark_price_basis`, and `quote_time`. `proposed_trade.model_status` says whether
the trade entered the scenario matrix. Only a `modeled` proposal emits
`before_cvar` and `incremental_cvar`. With partial completion, a proposal that
lacks sufficient returns is `unmodeled` with
`model_status_reason=insufficient_return_history`; incremental CVaR is omitted,
not reported as zero.

```bash
mtdata-cli portfolio_risk_decompose --horizon-bars 1,5 --confidence 0.95,0.99 --json
```

On weekends and outside the trading hours of a symbol, its positions are valued at the
last quote before the close, as in `trade_var_cvar_calculate`, and the warning
`market_closed` says so. The price gap at the next opening is part of the estimate. This
also works while the terminal has no connection to the broker, as on many weekends.

The default fails closed if a material position cannot be priced safely, for example
with an old quote although the market is open. Use
`--allow-partial true` only when an explicitly partial portfolio result is
acceptable. Fail-closed coverage includes both live sensitivity pricing and
the completed return history required by the scenario model, which a symbol
without bars for weeks no longer has. Partial results
set `partial_failure=true` and list omissions in `data_quality`. A missing
margin estimate is `null`; a reported zero is a broker observation.

The perfect-positive-correlation stress applies a common one-sigma factor to
horizon marginal volatilities. Opposing sensitivities therefore offset.

## Relative strength

Which currency pair is really strong, and which one only follows the dollar? `market_relative_strength` takes away the
move that all symbols have in common, and ranks them by what is left.

```bash
# Rank currency pairs over the last 5, 20 and 60 hourly bars
mtdata-cli market_relative_strength EURUSD,GBPUSD,AUDUSD,USDJPY,USDCHF,USDCAD --timeframe H1 --json

# Compare a stock with its index
mtdata-cli market_relative_strength TSLA.NAS --benchmark US500 --timeframe H1 --json

# Rank a group of the broker, or without any argument everything in Market Watch
mtdata-cli market_relative_strength --group "Forex\\Majors" --limit 10 --json
```

A row looks like this:

```json
{"symbol": "GBPUSD", "rank": 1, "score": 1.04,
 "momentum_pct": {"5": 0.365, "20": 1.681, "60": 2.093},
 "residual_momentum_pct": {"5": 0.201, "20": 0.216, "60": 0.321}}
```

| Field | Meaning |
|-------|---------|
| `momentum_pct` | How far the price moved over the last 5, 20 and 60 bars, in percent |
| `residual_momentum_pct` | What is left of it without the common move, or without that of the benchmark |
| `score` | The same in units of what is usual for this symbol over such a time, averaged with `--weights`. 2 is a lot, 0 is nothing special |
| `leaders`, `laggards` | The strongest and the weakest symbols. `--limit` is split between them |
| `window` | When the last bar closed that all symbols share, and since when each horizon counts |
| `breadth` | Which share of the symbols rose, and which stands above its average of 20 and 50 bars. Left out for currency pairs: if the dollar rises, half of them rise and half fall |

GBPUSD rose by 2.1% in this example, but the dollar fell against everything. Only 0.3% of that was the pound itself.

**The ranking describes the past.** In our test on 14 markets, the order had nothing to do with that of the next 5, 20
or 60 bars. So it is no reason to buy the leaders.

**Deeper detail**

- **The common move** is the first principal component of all other symbols, each in units of its usual move. It finds
  what they share even if half of them move the other way. In the 60 hourly bars after the fit, it explained 49% of the
  moves of nine pairs, where a plain average explained nothing.
- **Only shared bars count.** A stock has 7 hourly bars per day and forex 24. Compared with each other, both count at
  the times at which both have a bar, and nights and weekends are part of the move. Then 60 bars are almost two weeks,
  as `window.since` shows.
- **Closed markets are left out.** At night and on weekends, only the symbols with the newest bars are ranked, if there
  are at least two. On daily charts, all are ranked by their bars up to Friday then. A warning names what was left out,
  also for too few bars, too little time in common or an unknown name.
- `--max-spread-pct` and `--min-tick-volume` filter by the live spread and by the number of ticks in the last bar.
- `--as-of` ranks at a moment in the past. It needs a list of symbols, because nobody knows what was in Market Watch
  then, and knows no spreads. The broker may have revised its bars since.
- `--detail full` adds how good each quote is, and why symbols were left out. With a benchmark, `beta` says how far the
  symbol moves if the benchmark moves by 1%.

## Data caveats

- Historical tick and candle availability is controlled by the broker and the
  terminal's local history.
- FX `tick_volume` is a broker tick count, not traded lots.
- `last` and `volume_real` are commonly zero for OTC instruments.
- DOM is not required by these tools and remains a separate, gated live
  snapshot through `market_depth_fetch`.
- Volume-impact estimates describe only the connected broker's tick feed,
  even when `volume_real` is present.
- The focused FastAPI/Web UI does not expose these tools in v1; use MCP or the
  dynamic CLI.
