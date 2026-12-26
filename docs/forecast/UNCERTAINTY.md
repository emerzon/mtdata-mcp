# How sure is a forecast?

**Audience:** User

A forecast is one price per bar, and the market almost never ends exactly there. What helps
you more is the range around it: how far off may the price end? This page explains that
range, how well it holds, and how to look at past outcomes instead of forecasts.

**Related:** [Forecasting](../FORECAST.md) · [Barriers](../BARRIER_FUNCTIONS.md) · [Volatility](VOLATILITY.md) · [Glossary](../GLOSSARY.md)

---

## The range around a forecast

Every price or return forecast comes with a 90% range. On average, nine out of ten prices
end inside it and one ends outside.

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 4
```

```
current_price: 1.08268
forecast[4]{time,bar_state,value,lower_price,upper_price}:
  "2026-12-04T18:00Z",forming,1.08267,1.08181,1.08354
  "2026-12-04T19:00Z",future,1.08267,1.08124,1.0841
  "2026-12-04T20:00Z",future,1.08266,1.08103,1.08429
  "2026-12-04T21:00Z",future,1.08265,1.08082,1.08449
```

**How to read it**

- The last hour closes between 1.0808 and 1.0845 in nine out of ten cases. It is about
  as likely to end above the range as below it.
- The range gets wider with every bar, because more can happen until then.
- The present price is well inside. So this forecast does **not** say whether the price will
  rise or fall, although its values go down a little. That is the normal case.

**Choose another range** with `--ci-alpha`, the chance that a price ends outside:
`0.05` gives a 95% range, `0.5` a 50% range, and `0` turns the range off.

### Where the range comes from

It is built from how much the price moved lately, for every method alike:

- Recent bars count most, so the range widens soon after the market gets wild.
- On charts below D1, the time of day counts as well. A range that reaches from a quiet night
  into a busy session widens there, and so does one that reaches over a weekend. To know the
  hours, the range looks at four weeks of bars (two weeks on M1), even if the method learns from
  fewer. If there is less than a week, a warning says that the range ignores the time of day.
- Large moves are more frequent than in a bell curve, and the range allows for that.
- A single extreme move, such as a wrong price, counts only in part. If it matters, a warning
  names it.
- A live forecast starts at the present price. Its first range covers the rest of the running bar, and
  the move of that bar so far counts like the other recent moves.
- A forecast far from the price that it starts from gets a wider range, because it claims more.

Many methods come with a range of their own. We compared them on past prices of 15 markets
from M15 to D1, and none was as good. Those of the ARIMA and theta models were 13% and 23%
worse, measured by how narrow a range is and how far prices end outside.

### How well it holds

| You ask for | Prices that ended inside |
|---|---|
| 50% | 51% |
| 80% | 80% |
| 90% | 90% |
| 95% | 95% |
| 99% | 99% |

These are past prices of 15 markets from M1 to D1, up to 12 bars ahead. The 90% range also held
100 bars ahead, in 88 to 91% of the cases, and on weekly and monthly bars in 89 and 90%. With only
100 bars of history it was 88%, and with 20 bars 86%. Below that, there is no range.

The first bar after a weekend is the hardest one. On charts from M5 to H1, 85 to 88% of them
ended inside the 90% range, because a few past weekends hardly show how large a gap can get.

This is about the price at the **close** of a bar. On the way there, the price touches the end of
the range about twice as often: over 12 bars, 6% of the last closes lay below a 90% range, but the
price had been there before in 12% of the cases.

> [!CAUTION]
> The range knows past moves, not the calendar. A central bank decision or company results
> can move the price much further than usual, and stops may be filled beyond any range.

### When a range comes from the method itself

`interval_method` tells you where a range comes from: `recent_volatility`, `method`, or
`past_errors` if you had it [corrected](#did-the-range-hold-in-the-past-forecast_conformal_intervals).

- `analog` shows the spread of what followed similar past stretches, because that spread is what the
  method is for. As a range, it was 4 to 6% worse than the usual one.
- `mc_gbm` uses the volatility that you assume with `sigma`.
- With `--denoise`, `analog` gets the usual range instead, because smoothed prices move less than real
  ones.
- A custom target, such as `--target-spec column=tick_volume`, gets a range only if you ask
  for it with `--ci-alpha`. The method then has to estimate it. The
  [foundation models](METHODS.md#foundation-models-pretrained) do that well: on volume, the 90%
  range of `timestral` held in 91% of the cases, and that of `chronos3` in 94%.
  `mtdata-cli forecast_list_methods --supports-ci true` shows all methods that can.

### Direction

`forecast_generate` calls a forecast bullish or bearish only if the whole range at the last
bar lies above or below the price that the forecast starts from. Otherwise `direction_actionable`
is `false`.

With the usual 90% range from recent volatility, that never happens. A forecast far from that price
is less certain, so its range grows with it and still contains the price. Only methods
[with a range of their own](#when-a-range-comes-from-the-method-itself), such as `analog`, can
confirm a direction. So do not wait for one: in tests on 15 markets, no method forecast prices
better than simply repeating the last one. A flat line with a good range is an honest answer.

A narrow range can leave the price behind, but that tells you nothing. With `--ci-alpha 0.5`,
`seasonal_naive` named a direction in 371 of 900 forecasts, and half of them were wrong.

---

## Did the range hold in the past? (`forecast_conformal_intervals`)

This tool makes 200 forecasts from past points in time and looks at the prices that followed.
Then it gives the new forecast a range that is as wide as it should have been.

```bash
mtdata-cli forecast_conformal_intervals EURUSD --timeframe H1 --method seasonal_naive --horizon 12
```

The answer is a normal forecast plus this block:

```
interval_method: past_errors
range_check:
  past_forecasts: 200
  past_prices: 2400
  inside_pct: 92.9
  expected_pct: 90
  width_factor: 0.91
```

- `inside_pct` says how many of the past prices ended inside the usual range. Compare it with
  `expected_pct`, but do not expect the same number, because prices that follow each other move
  together. For a range that is right, 87 to 92% are normal with 200 past forecasts, and 84 to
  94% with 50.
- `width_factor` is the correction: with 0.91, the new range is 9% narrower than usual.

**When it helps.** Use it for a method that errs much more or less than the market moves, such
as `seasonal_naive`, where the corrected 90% ranges were 1 to 11% better on past prices of 15
markets. For ordinary methods, the usual range is at least as good and needs no test: the
correction made it up to 0.6% worse, because past forecasts always contain some chance. With 50
of them instead of 200, it was 1 to 2.5%.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--method` | Forecasting method | `ensemble` |
| `--horizon` | Bars to forecast | 12 |
| `--steps` | Past forecasts. With fewer than 20, the range is tested but not corrected | 200 with a fast method and 50 with others, fewer for horizons above 50 bars or a short history |
| `--spacing` | Bars between two past forecasts, at least the horizon | a few more than `--horizon`, so that they start at all hours of the day, or spread over the whole period after `--start` |
| `--start`, `--end` | Period of the past forecasts. The new one starts at its end and learns from the bars right before it, like each of them | the newest bars |
| `--ci-alpha` | Chance that a price ends outside the range | 0.1 |

The name comes from *conformal prediction*, the idea of learning a range from past errors. In
its strict form it guarantees how often a range holds. Prices do not meet the conditions for
that, so take the numbers as experience, not as a guarantee.

---

## What came after each past bar

`labels_triple_barrier` looks back instead of ahead. For every past bar it buys at the close and notes what came first:
the take-profit, the stop-loss, or the end of the time limit. These three ways out are the "barriers" in its name.

```bash
mtdata-cli labels_triple_barrier EURUSD --timeframe H1
```

```
verdict: "The average trade brought -0.019% after the lowest spread of each bar (95% range -0.036% to -0.0026%). Real costs are higher. Without a direction, it would be -0.0013%, so the price moved against these trades in this period."
summary:
  labels: 2000
  independent_outcomes: 285
  counts:
    tp: 639
    sl: 861
    timeout: 500
  tp_rate: 0.32
  tp_rate_range[2]: 0.272,0.367
  tp_rate_without_direction: 0.372
  avg_result_pct: -0.0193
  avg_result_without_direction_pct: -0.0013
  usual_move_pct: 0.239
data[10]{entry_bar_open_time,entry_price_available_at,label,outcome,result_pct,holding_bars,...}:
  "2026-12-22T07:00Z","2026-12-22T08:00Z",1,tp,0.1918,1,...
  "2026-12-22T08:00Z","2026-12-22T09:00Z",-1,sl,-0.1979,5,...
  "2026-12-22T10:00Z","2026-12-22T11:00Z",0,timeout,-0.0336,12,...
```

**How to read it**

- Each row is one trade. Its **label** is `1` if the target came first, `-1` for the stop, and `0` if the price reached
  neither within 12 bars (`--horizon`). `result_pct` says what it brought.
- **Do not expect 50% winners.** Some trades run out of time, and the nearer level is reached more often. Compare
  `tp_rate` with `tp_rate_without_direction`, which a market without a trend would give. With a target of 0.5% and a stop
  of 0.3%, that was only 6.5% here.
- `avg_result_pct` counts everything, also trades that ran out of time. Compare it with
  `avg_result_without_direction_pct`. That is a small loss: the spread, stops that a price jump skips, and bars that touch
  both levels, where the stop counts.
- Labels of neighbouring bars share most of their future. These 2,000 are worth about 285 separate trades
  (`independent_outcomes`), and the ranges allow for that.

### Choose the levels

Without `--barrier`, both levels lie at 0.75 times the usual move over the horizon. It is learned from the bars before
each entry, so it fits calm and wild markets alike. About three in ten trades then run out of time. Set your own levels
like this:

```bash
mtdata-cli labels_triple_barrier EURUSD --timeframe H1 --barrier unit=pips,take_profit=20,stop_loss=10
```

`--direction short` labels sales instead of purchases, and `--horizon 24` gives each trade 24 bars. Other units are `pct`,
`ticks` and `price`, as for the [odds of a target and a stop](../BARRIER_FUNCTIONS.md).
Compare your levels with `usual_move_pct`: those far beyond it are hardly ever reached.

### Judge your own entries

The tool labels every bar, not only those at which you would trade. That makes it a yardstick:

1. List all labels with `--detail full --limit 2000 --json`.
2. Pick the rows of your entries by `entry_bar_open_time`, and take the average of their `result_pct`.
3. Your entries are worth something if they beat the `avg_result_pct` of all bars, and do so again in a later period.

If you can write your entries down as a rule, [test the rule](../STRATEGY_TESTING.md) instead. That is less work, and it
includes all costs.

### Train a model

The labels are what a model learns to predict, never what it learns from, because they know the bars after the entry.
Give it only facts that were known at `entry_price_available_at`, when the bar had closed. Leave at least `--horizon` bars
between the data that you train on and those that you test on, or the model knows part of the answers.

### Deeper detail

- **Which bars:** the newest 2,000 with a full horizon after them. `--lookback` changes the number. `--start` and `--end`
  choose a period, and `--as-of` ends it at a past moment. The summary covers all labels, and `--limit` says how many of the
  newest are listed.
- **Spread:** charts show the [bid](../GLOSSARY.md#spread), at which you sell. A long trade buys at the close plus the
  spread, and a short one buys back with the spread on top. Bars hold only their lowest spread, so real costs are higher.
  On four-hour and daily bars it is often zero, and a warning says so. `--spread-bps 1` charges a fixed one of 0.01%, and
  `0` none. Commission and slippage are not included. Entries whose stop is closer than the spread have no label.
- **Fills:** a target is filled at its level, and a stop at its level or at the open of a bar that starts beyond it. With
  `--label-on close` only closes count, and a trade ends at the close that lies beyond a level.
- **Both levels in one bar:** the bar does not tell which came first. The stop counts, unless the bar opened beyond the
  target. `--same-bar-policy tp_first` is the kind choice, and `neutral` gives the label `0` with the outcome `tie`. Such rows
  have `same_bar: true`.

---

## Practical Applications

### Conservative Position Sizing

Size a position so that you can afford the far end of the range. A stop there is hit as soon as the
price touches it, which happens about twice as often as a close beyond it.
[`forecast_barrier_prob`](../BARRIER_FUNCTIONS.md) tells how often a stop and a target are reached.

```bash
mtdata-cli forecast_generate EURUSD --horizon 12 --ci-alpha 0.05
```

### Comparing Forecast Methods

Use [`forecast_backtest_run`](BACKTESTING.md), which compares the errors of several methods with
those of the simplest forecast and tells you whether a difference is more than chance.

---

## Quick Reference

| Task | Command |
|------|---------|
| Forecast with a 90% range | `mtdata-cli forecast_generate EURUSD --horizon 12` |
| Forecast with a 95% range | `mtdata-cli forecast_generate EURUSD --horizon 12 --ci-alpha 0.05` |
| Test and correct the range | `mtdata-cli forecast_conformal_intervals EURUSD --method theta --horizon 12` |
| What came after each past bar | `mtdata-cli labels_triple_barrier EURUSD --horizon 12` |

---

## See Also

- [FORECAST.md](../FORECAST.md) — Price forecasting
- [BARRIER_FUNCTIONS.md](../BARRIER_FUNCTIONS.md) — TP/SL probability analysis
- [GLOSSARY.md](../GLOSSARY.md) — Term definitions
