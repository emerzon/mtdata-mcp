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
forecast[4]{time,bar_state,value,lower_price,upper_price}:
  "2026-12-24T01:00Z",forming,1.06752,1.06669,1.06835
  "2026-12-24T02:00Z",future,1.06749,1.06637,1.06861
  "2026-12-24T03:00Z",future,1.06746,1.06619,1.06874
  "2026-12-24T04:00Z",future,1.06743,1.06603,1.06884
```

**How to read it**

- The last hour closes between 1.0660 and 1.0688 in nine out of ten cases. It is about
  as likely to end above the range as below it.
- The range gets wider with every bar, because more can happen until then.
- The last price, 1.06755, is well inside. So this forecast does **not** say whether the
  price will rise or fall, although its values go down a little. That is the normal case.

**Choose another range** with `--ci-alpha`, the chance that a price ends outside:
`0.05` gives a 95% range, `0.5` a 50% range, and `0` turns the range off.

### Where the range comes from

It is built from how much the price moved lately, for every method alike:

- Recent bars count most, so the range widens soon after the market gets wild.
- On charts below D1, the time of day counts as well. A range that reaches from a quiet night
  into a busy session widens there, and so does one that reaches over a weekend.
- Large moves are more frequent than in a bell curve, and the range allows for that.
- A single extreme move, such as a stock split, counts only in part. If it matters, a warning
  names it.
- A forecast far from the last price gets a wider range, because it claims more.

Many methods come with a range of their own. We compared them on past prices of 15 markets
from M15 to D1, and none was as good. Those of the ARIMA and theta models were 13% and 23%
worse, measured by how narrow a range is and how far prices end outside.

### How well it holds

| You ask for | Prices that ended inside |
|---|---|
| 50% | 51% |
| 80% | 81% |
| 90% | 91% |
| 95% | 95% |
| 99% | 99% |

These are past prices of 15 markets from M1 to D1, up to 12 bars ahead, with the usual 1,000
bars of history. With 100 bars, a 90% range held in 88% of the cases, and with 20 bars in
86%. Below that, there is no range.

> [!CAUTION]
> The range knows past moves, not the calendar. A central bank decision or company results
> can move the price much further than usual, and stops may be filled beyond any range.

### When a range comes from the method itself

`interval_method` tells you where a range comes from: `recent_volatility`, `method`, or
`past_errors` if you had it [corrected](#did-the-range-hold-in-the-past-forecast_conformal_intervals).

- `analog` shows the spread of what followed similar past stretches, and `hmm_mc` the spread
  of its simulated paths. That spread is what these methods are for.
- `mc_gbm` uses the volatility that you assume with `sigma`.
- A custom target, such as `--target-spec column=tick_volume`, gets a range only if you ask
  for it with `--ci-alpha`. The method then has to estimate it. The
  [foundation models](METHODS.md#foundation-models-pretrained) do that well: on volume, the 90%
  range of `timestral` held in 91% of the cases, and that of `chronos3` in 94%.
  `mtdata-cli forecast_list_methods --supports-ci true` shows all methods that can.

### Direction

`forecast_generate` calls a forecast bullish or bearish only if the whole range at the last
bar lies above or below the last price. Otherwise `direction_actionable` is `false`.

With the usual range from recent volatility, that never happens. A forecast far from the last
price is less certain, so its range grows with it and still contains the last price. Only methods
[with a range of their own](#when-a-range-comes-from-the-method-itself), such as `analog`, can
confirm a direction. So do not wait for one: in tests on 15 markets, no method forecast prices
better than simply repeating the last one. A flat line with a good range is an honest answer.

---

## Did the range hold in the past? (`forecast_conformal_intervals`)

This tool makes 50 forecasts from past points in time and looks at the prices that followed.
Then it gives the new forecast a range that is as wide as it should have been.

```bash
mtdata-cli forecast_conformal_intervals EURUSD --timeframe H1 --method theta --horizon 12
```

The answer is a normal forecast plus this block:

```
interval_method: past_errors
range_check:
  past_forecasts: 50
  past_prices: 600
  inside_pct: 91.2
  expected_pct: 90.0
  width_factor: 0.97
```

- `inside_pct` says how many of the past prices ended inside the usual range. Compare it with
  `expected_pct`. A few points of difference are normal, because prices that follow each other
  move together.
- `width_factor` is the correction: with 0.97, the new range is 3% narrower than usual.

**When it helps.** Use it for a method that errs much more or less than the market moves, such
as `seasonal_naive`, where the corrected 90% ranges were 2 to 8% better on past prices of 15
markets. For ordinary methods, the usual range is at least as good and needs no test: the
correction made it 1 to 2% worse, because 50 forecasts always contain some chance.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--method` | Forecasting method | theta |
| `--horizon` | Bars to forecast | 12 |
| `--steps` | Past forecasts. With fewer than 20, the range is tested but not corrected | 50 |
| `--spacing` | Bars between two past forecasts, at least the horizon | same as `--horizon` |
| `--ci-alpha` | Chance that a price ends outside the range | 0.1 |

The name comes from *conformal prediction*, the idea of learning a range from past errors. In
its strict form it guarantees how often a range holds. Prices do not meet the conditions for
that, so take the numbers as experience, not as a guarantee.

---

## Triple-Barrier Labeling (`labels_triple_barrier`)

A different approach to uncertainty: instead of predicting *where* price goes, label *what happened* historically.

### Concept

For each historical bar, ask: "Within the next N bars, did price hit the take-profit level, stop-loss level, or neither?"

**Labels:**
- `+1` (Win): TP hit first
- `-1` (Loss): SL hit first
- `0` (Neutral): Neither hit within horizon

In `high_low` mode, `same_bar_policy` resolves a bar that touches both
barriers. The default is conservatively `sl_first`; `tp_first` and `neutral`
are explicit alternatives.

When denoising is enabled, the resolved close series anchors each barrier.
`high_low` still uses raw intrabar highs and lows so an observed tradable touch
is not smoothed away; `labeling_spec.hit_price_source` reports this as
`raw_high_low`. Choose `label_on=close` to use only the resolved close series
for both anchors and hits.

Label preprocessing is causal by default. `zero_phase` filters use future bars
and are rejected unless `--allow-noncausal-denoise` is supplied. That override
is for exploratory offline analysis only: the response sets
`denoise_lookahead_bias=true`, `suitable_as_training_target=false`, and records
the effective method, causality, parameters, and entry column under
`preprocessing.denoise`.

Every triple-barrier outcome uses later bars by design. Responses therefore set
`label_uses_future_path=true`, `suitable_as_live_feature=false`, and separately
state whether the result remains a valid historical training target. Join these
labels as targets, never as same-timestamp live features.

The label row is keyed by `entry_bar_open_time`, but its `entry_price` is the
source bar's close. Use `entry_price_available_at` as the earliest decision time
and only join features that were available by that instant. For example, an H1
row opened at `05:00Z` has a close-derived entry price available at `06:00Z`.
`tp_hit_bar_open_time` and `sl_hit_bar_open_time` identify the candle containing
the first observed touch; OHLC data cannot reveal the exact intrabar touch time.
The machine-readable `timestamp_contract` carries the same rules in compact and
full responses. Daily, weekly, and monthly availability uses broker-calendar
bar boundaries, including configured daylight-saving changes.

Compact and summary responses lead with outcome counts, rates, holding period,
and sample quality. Safety flags stay at the top level, timing rules stay in
`timestamp_contract`, and `labeling_spec` keeps the effective barrier settings.
Inactive preprocessing is omitted. `history_bars_used` is the canonical count;
requested and fetched counts appear separately when they differ. Full detail
retains the complete diagnostics and all labeled rows.

### Usage

```bash
mtdata-cli labels_triple_barrier EURUSD --timeframe H1 --horizon 12 --barrier '{"unit":"pct","take_profit":0.5,"stop_loss":0.3}' --json
```

**Parameters:**
| Parameter | Description |
|-----------|-------------|
| `--horizon` | Maximum bars to wait |
| `--barrier` | JSON object with `unit`, `take_profit`, and `stop_loss`. `ticks` is the broker trade tick/point, not FX pips; use `unit=pips` for forex pips. |
| `--allow-noncausal-denoise` | Explicitly permit look-ahead-contaminated zero-phase labels for offline exploration |

A conventional FX pip is not the same unit as an MT5 tick. Use `unit=pips` for
forex pip distances. `unit=ticks` remains the broker trade tick/point (for many
five-digit FX quotes, one pip is 10 ticks).

### Output

```json
{
  "data": [
    {
      "entry_bar_open_time": "2025-12-18T17:00Z",
      "entry_price_available_at": "2025-12-18T18:00Z",
      "label": 1,
      "outcome": "tp_first",
      "holding_bars": 5,
      "tp_hit_bar_open_time": "2025-12-18T22:00Z"
    }
  ],
  "summary": {
    "counts": {"tp": 45, "sl": 32, "neutral": 123}
  }
}
```

Compact output keeps at most 10 representative rows in `data`; summary counts
cover the full requested lookback. Use `--detail full` when you need the
parallel `entry_bar_open_times`, `entry_price_available_at`, `labels`, and
`holding_bars` arrays for model training.

**Interpretation:**
- Label distribution shows historical win/loss rates for these barrier levels
- Use this to evaluate signal quality or train ML models

---

## Practical Applications

### Conservative Position Sizing

Size a position so that you can afford the far end of the range:

```bash
mtdata-cli forecast_generate EURUSD --horizon 12 --ci-alpha 0.05
```

### Validating Signal Quality

Use triple-barrier labels to evaluate entry signals:

```bash
# Label historical entry points
mtdata-cli labels_triple_barrier EURUSD --horizon 12 --barrier '{"unit":"pct","take_profit":0.5,"stop_loss":0.3}'

# Check resolved win rate: counts.tp / (counts.tp + counts.sl)
# If win rate < 50%, signal needs improvement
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
| Triple-barrier labels | `mtdata-cli labels_triple_barrier EURUSD --horizon 12 --barrier '{"unit":"pct","take_profit":0.5,"stop_loss":0.3}'` |

---

## See Also

- [FORECAST.md](../FORECAST.md) — Price forecasting
- [BARRIER_FUNCTIONS.md](../BARRIER_FUNCTIONS.md) — TP/SL probability analysis
- [GLOSSARY.md](../GLOSSARY.md) — Term definitions
