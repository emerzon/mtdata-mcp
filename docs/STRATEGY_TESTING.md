# Test a trading rule on past prices

**Audience:** User

Would "buy when the short average crosses above the long one" have made money? Two
**read-only** tools answer questions like this. They trade the rule on past prices, one
trade at a time, and charge what each trade would have cost at your broker. Neither of
them sends an order.

| Your question | Tool |
|---------------|------|
| What would this rule have returned, trade by trade? | `strategy_backtest` |
| Was that skill or luck, and which of my rules is better? | `strategy_validate` |

**Dense terms:** [Backtest figures](GLOSSARY.md#backtesting-metrics) · [Spread](GLOSSARY.md#spread) · [Slippage](GLOSSARY.md#slippage) · [Drawdown](GLOSSARY.md#drawdown) · [RSI](GLOSSARY.md#rsi-relative-strength-index)

**Related:** [Forecast backtests](forecast/BACKTESTING.md) · [Barriers](BARRIER_FUNCTIONS.md) · [Trading risk](TRADING_RISK.md) · [Limitations](LIMITATIONS.md)

---

## Quick start

```bash
mtdata-cli strategy_backtest USDJPY --strategy ema_cross
```

This trades the last 2,000 complete H1 (one-hour) bars, at the prices and costs of the
broker that your terminal is connected to.

Three rules are built in:

| `--strategy` | Rule |
|--------------|------|
| `sma_cross` | Long (betting on a rise) while the average of the last 20 closes is above that of the last 50, short (betting on a fall) while it is below |
| `ema_cross` | The same with averages that give recent closes more weight |
| `rsi_reversion` | Long while the price has fallen unusually fast (RSI below 30), short while it has risen unusually fast (RSI above 70), otherwise no position |

A signal is read when a bar is complete and traded at the opening price of the next bar,
because that is the first price you could really have had.

---

## Read the answer

**`evidence` comes first, because it is the honest part.** Its `classification` says what the
average trade proves, and `explanation` says why:

- `positive`: it gained more than chance explains.
- `negative`: it lost more than chance explains.
- `inconclusive`: the result could easily be luck. This is the most common answer, even
  for tests that show a nice profit.

A verdict needs at least 30 trades. At least five of them have to go the other way: a rule
with a close target and a far stop can win 30 times in a row without any skill, and then lose
all of it in one trade.

After the verdict come the figures:

| Field | Meaning |
|-------|---------|
| `evidence.confidence_interval_95_pct` | The average trade lies between these two values, if the future is like the past. The more trades, the closer they are. |
| `summary.net_return_pct` | Result after costs, in percent, if each trade had used the whole account |
| `summary.gross_return_pct` | The same before costs. The difference is what trading cost you. |
| `summary.buy_and_hold_return_pct` | What simply buying at the start and holding would have returned |
| `summary.num_trades` | Number of trades |
| `metrics.max_drawdown_pct` | Largest loss from a high of the account to a later low, measured at every close, so losses of trades that were still open count |

`metrics` describes a typical trade and a typical year. It is left out if there are fewer than
30 trades. Add `--detail full` for the list of trades, the account after each trade, the
deepest drawdowns, the results by month and all other figures.

---

## What the trades cost

Costs decide most tests of short-term rules, so both tools look them up for you:

| Cost | Default | Change it with |
|------|---------|----------------|
| Spread, the gap between the buying and the selling price | The real spread at the moment of each trade, from the broker's stored quotes. They are read for 8 seconds, newest first, and older trades get the average spread. So two runs can differ a little; `trades_at_average_spread` counts these trades | `--spread-bps 1.2` charges a fixed one per round trip |
| Slippage, the price moving while your order travels | 0.2 bps per fill | `--slippage-bps` |
| Commission | The average of your own past deals in the symbol. If you have none, nothing is charged and a warning says so. | `--commission-bps-per-side` |
| Overnight financing (swap) | The broker's current rates for each night a trade is held | `--include-financing false` |

One bps (basis point) is 0.01%. On EURUSD, 1 bps is a little more than one pip.

`cost_model` in the answer shows what was charged and where it came from. Brokers keep
quotes for a limited time. Trades from before that time pay the average spread of the other
trades, and `cost_quality` changes from `observed` to `mixed`. If there are only a few
quotes or none, `cost_quality` is `estimated` and a warning says what was charged instead.

> **Daily bars trade at the most expensive moment of the day.** They open right after the
> broker's midnight, when few banks quote prices. On our broker the EURUSD spread was
> typically 2.6 bps then, compared with 0.1 bps at the start of other hours, and for USDSEK it was
> over 40 bps. If you would trade at a better time, set `--spread-bps` yourself.

---

## Was it skill or luck?

```bash
mtdata-cli strategy_validate USDJPY --strategy ema_cross
```

`strategy_validate` tests the rule on 3,000 bars, split into five consecutive periods. It
calls the evidence `positive` only if all of these hold:

1. Every kind of cost is known. If you have never traded the symbol, set the commission
   yourself with `--commission-bps-per-side`, or to 0 if your broker charges none.
2. There are at least 30 trades, and at least five of them lost money.
3. The average trade gained more than chance explains, also after correcting for the number of
   rules you compared. A worthless rule passes in about 2.5% of tests. Change this with
   `--significance-alpha`.
4. At least four of the five periods made money. Change this with `--min-positive-fold-share`.

`verdict` sums it up in one sentence, and the `evidence` of each rule says why it passed or
did not.

Compare several rules in one call. They are traded on exactly the same bars:

```bash
mtdata-cli strategy_validate EURUSD --candidates '[{"id":"slow","type":"builtin_strategy","strategy":"ema_cross"},{"id":"fast","type":"builtin_strategy","strategy":"ema_cross","params":{"fast_period":10,"slow_period":30}}]'
```

### Why the best setting usually disappoints

The more settings you try, the better the best one looks, even if none of them works. We
measured this on 14 markets and four timeframes: for each block of 2,000 bars we picked the
best of 16 pairs of averages and then traded it on the next 2,000 bars.

| | On the bars used for choosing | On the next bars |
|---|---|---|
| Best of 16 settings | clearly profitable | no profit at all |

Even before costs, crossing averages did no better than chance. Slower averages lose less,
simply because they trade less often, which is why 20 and 50 are the defaults here.
`rsi_reversion` did gain a little before costs, but less than the costs took.

So decide on a rule first, test it once, and be suspicious of a result that needed many
attempts. `strategy_validate` corrects for the candidates of one call, but it cannot know
about your earlier calls.

---

## Fixed targets and stops

The three rules above hold a trade as long as their signal lasts. To leave at a profit target
or a stop loss instead, use `sma_cross_event`, `ema_cross_event` or `rsi_reversion_event` in
`strategy_validate`. They enter once, when the signal begins:

```bash
mtdata-cli strategy_validate EURUSD --strategy ema_cross_event --barrier '{"horizon":12}'
```

A trade ends at the target, at the stop, or after `horizon` bars, whichever comes first.
Without distances, target and stop are one typical move away from the entry: the usual size
of a move over `horizon` bars, measured on the bars before the trade. That suits quiet and
wild markets alike. Set your own with `tp_pct` and `sl_pct`, where `0.5` means 0.5%.

---

## Forecasts as rules

A candidate can also trade a [forecast](FORECAST.md): long if the forecast return is above
`long_above`, short if it is below `short_below`.

```bash
mtdata-cli strategy_validate EURUSD --candidates '[{"id":"theta","type":"forecast_threshold","method":"theta","long_above":0.0005,"short_below":-0.0005}]'
```

These two limits are fractions, so `0.0005` means 0.05%. The targets and stops of `barrier`
are percentages, so `0.05` means 0.05% there.

Each forecast sees only the bars before it. By default it looks `barrier.horizon` bars ahead
and learns from as much history as a live forecast does. Set `horizon` or
`params.lookback` in the candidate to change that.

---

## Deeper detail

- **Bars.** `--lookback` counts the bars that are traded. The tools load extra bars before
  them, so that the indicators are ready at the first one. With `--start` the test runs from
  that time to `--end`, or to the latest complete bar. If your broker's history begins too late
  for that, a warning says so. One test can use at most 100,000 bars.
- **Who pays the spread.** Charts of most brokers show bid prices, at which you sell. A long
  trade therefore pays the spread when it opens and a short trade when it closes, and
  the tools read the spread at that moment.
- **Exits inside a bar.** If one bar reaches both target and stop, the stop counts
  (`same_bar_policy` in `barrier` changes that). If a bar opens beyond the stop, the trade
  ends at that opening price, which is worse. If it opens beyond the target, the trade ends at
  the target, although a real order might have got the better price.
- **Yearly figures** such as `annual_return_pct` and `sharpe_ratio` need at least 30 trades,
  and the yearly return also a quarter of a year of data.
- **Financing** uses today's rates for past nights, because brokers do not store old rates. A
  rate in points or money counts as the share of today's price that it is.
- **Time limits.** A validation makes at most 500 forecasts for a quick method, 50 for a slow
  one such as `sf_autoarima`, and 200 for others. They are spread over the whole period and
  over the hours of the day. `spacing` in `effective_parameters` says how many bars lie from
  one forecast to the next.
- **Failed candidates.** `evaluation_status` is `failed` if a forecast or a price was
  missing and `insufficient_data` if there were too few trades. The other candidates are
  still judged. The call fails only if no candidate could be judged.
- **Statistics.** `p_value` is the chance that a worthless rule looks this good. It is raised
  for the number of candidates (Holm's method), and left out for a rule that lost more than
  chance explains. If fewer than five trades went the other way, the interval is missing, too,
  because both would look certain and are not. A plain *t* test would be wrong here, because
  results of trades are lopsided: it called worthless rules with many small gains and few large
  losses `positive` in up to 7% of tests on random prices. So the interval and `p_value` allow
  for that (they are those of the *probabilistic Sharpe ratio*), and 2 to 4% passed.
