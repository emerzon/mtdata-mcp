# Find better settings for a forecast method

**Audience:** User

Many forecast methods have settings, such as the number of bars after which a price pattern
repeats. This page shows how to let mtdata look for better ones, how to read the answer, and
why that answer is often "keep the default settings".

**Dense terms:** [Horizon](../GLOSSARY.md#horizon) · [RMSE](../GLOSSARY.md#rmse-root-mean-squared-error) · [p-value](../GLOSSARY.md#p-value) · [Overfitting](../GLOSSARY.md#overfitting)

**Related:** [Forecasting](../FORECAST.md) · [Test a forecast method](BACKTESTING.md) · [Methods and their settings](METHODS.md) · [Volatility](VOLATILITY.md)

---

## Quick start

```bash
mtdata-cli forecast_tune_optuna EURUSD
```

This only reads prices and takes about 15 seconds. It has two rounds:

1. **The search.** Four simple methods forecast the next 12 hours from 50 past moments, each
   of them with up to 20 different settings.
2. **The check.** The five best settings of each method, and its default ones, forecast from
   the next 50 moments, which the search has not seen.

Only the second round decides. If you try enough settings, some of them suit any stretch of
prices by luck, and stop working when it is over.

To tune other methods, name them:

```bash
mtdata-cli forecast_tune_optuna EURUSD --methods "ets arima"
```

---

## Read the answer

**`recommendation` comes first, because it is the answer.** It names the method with the
smallest errors in the check, and the settings to use. A typical `explanation`:

> Keep the default settings of fourier_ols, because the best of 18 others (seasonality=38)
> made only 2.12% smaller errors at 50 later test points, and luck can explain that (p-value 0.89).
> With them, fourier_ols was not reliably better than assuming that the price stays where it is,
> so it gives no direction worth trading.

| Field | Meaning |
|-------|---------|
| `settings` | `tuned` if other settings were reliably better than the default ones, otherwise `default` |
| `params` | The settings to use. It is empty for the default ones. |
| `beats_benchmark` | Whether the method was then reliably better than the simplest forecast: that the price stays where it is. If not, don't trade its direction, however well it is tuned. |
| `params_per_method` | The settings to use for each method, if you tuned several |

If other settings are recommended, pass them on to a live forecast, with everything else as in the
search:

```bash
mtdata-cli forecast_generate EURUSD --method fourier_ols --timeframe M15 --lookback 300 --params "seasonality=16"
```

**`ranked_settings` shows what the choice is based on**: the default settings of each method and
the best others, with the smallest error in the check first.

| Column | Meaning |
|--------|---------|
| `settings` | The settings, in the form that `--params` takes |
| `tuning_avg_rmse`, `avg_rmse` | The average error in the search and in the check |
| `error_vs_default_pct`, `p_value_vs_default` | How much larger the errors were than with the default settings, and how often luck alone gives such a lead |
| `error_vs_benchmark_pct`, `p_value`, `verdict` | The same in comparison with the simplest forecast |

Other settings replace the default ones only if their errors in the check were at least 1%
smaller, and if luck rarely explains that (a p-value of at most 0.05).

### Why so strict?

Because we tried it the easy way first. We ran this search on 15 markets, with bars from
15 minutes to one day, and followed the chosen settings over the next 100 forecasts.

When any lead of 1% was enough, one method in five got other settings. These had made 2.6%
smaller errors in the check, and then made 0.5% **larger** ones than the default settings. With
the strict rule, the default settings stayed in 156 of 158 searches.

So most settings that look better are not. The default settings come from tests on all of these
markets, and the prices of a single one rarely tell more.

---

## When a search pays off

When the default settings don't fit your case. They were chosen for forecasts of about 12 bars
that learn from 1,000 bars, on currencies, crypto, indexes and shares.

An example is a short history on 15-minute bars. `fourier_ols` looks for a daily pattern there,
which is 96 bars long, and 300 bars show it only three times:

```bash
mtdata-cli forecast_tune_optuna EURUSD --methods fourier_ols --timeframe M15 --lookback 300
```

> At 50 later test points, the errors of fourier_ols were 7.68% smaller with these settings than
> with the default ones. Chance rarely explains that (p-value 0.0318). But fourier_ols was still not
> reliably better than assuming that the price stays where it is, so it gives no direction worth
> trading.

In our tests of this case, one search in four proved other settings to be better, and they stayed
better in 95% of them. Expect less than the check shows, though: the proven settings made 13%
smaller errors in the check, and 4% smaller ones afterwards. The best result of many always has
some luck in it.

Whatever the search finds, `beats_benchmark` tells you whether the forecast is worth anything. A
method that is a little less wrong than before can still be worse than no forecast at all.

---

## Compare timeframes

```bash
mtdata-cli forecast_optimize_hints EURUSD
```

This runs the same search on one-hour, four-hour and daily bars, which takes about half a
minute, and names the best timeframe, method and settings. Prices move further on longer
timeframes, so errors in price units can't be compared. The ranking therefore uses the error in
relation to the simplest forecast.

Choose other timeframes with `--timeframes M15 H1`, and the number of rows with `--top-n`.

---

## Volatility

```bash
mtdata-cli forecast_tune_optuna EURUSD --quantity volatility
```

This tunes three methods that estimate [how much prices move](VOLATILITY.md), and compares them
with `adaptive`, the default method, which needs no tuning. In 86 searches on 15 markets, no
tuned method was reliably better than `adaptive`.

---

## Common changes

| You want to | Add |
|-------------|-----|
| forecast further ahead | `--horizon 24` |
| try your own values | `--search-space '{"seasonality": [12, 24, 48]}'` |
| get a clearer result | `--steps 200` (half of them for the check) |
| use a certain period | `--start 2026-01-01 --end 2026-06-30` |
| stop the search in time | `--max-search-time-seconds 60` (the check follows) |
| judge by the average miss, and not mostly by the largest ones | `--metric avg_mae` |
| see everything that was tried | `--detail full` |

---

## Deeper detail

### What is tried

| Method | Settings |
|--------|----------|
| `fourier_ols` | `seasonality` from 8 to 96 bars |
| `seasonal_naive` | `seasonality` from 2 to 96 bars |
| `ses` | `alpha` from 0.05 to 1 |
| `holt` | `damped=false` |
| `holt_winters_add`, `holt_winters_mul` | `seasonality` of 5, 6, 8, 12, 24 or 48 bars, and `damped` |
| `ets`, most `sf_*` methods | a season of 5, 6, 8, 12 or 24 bars, or none |
| `arima` | `p` and `q` up to 2, `d` up to 1 |
| `sarima` | the same, `P` and `Q` up to 1, `seasonality` of 4, 6 or 12 bars |
| `analog` | `window_size` from 16 to 64, `top_k` from 50 to 400 |
| `hmm_mc` | `n_states` from 2 to 4 |
| `mlf_lightgbm` | `n_estimators` from 50 to 500, `learning_rate` from 0.01 to 0.2, `num_leaves` from 7 to 63 |
| `mlf_rf` | `n_estimators` from 100 to 500, `max_depth` |
| neural networks | length of the input, epochs, batch size, learning rate |
| `ewma` (volatility) | `lambda_` from 0.9 to 0.995 |
| `yang_zhang` and other window methods (volatility) | `window` from 10 to 500 bars |
| `garch` and its relatives (volatility) | `p` and `q` of 1 or 2, `fit_bars` of 500, 1,000 or 2,000 |

`theta`, `naive` and `drift` have no settings. The ranges are narrow on purpose: in our tests, a
search over the one setting that matters found better values than a search over everything.

### Try your own settings

`--search-space` takes a list of values, or limits, for each setting:

```bash
mtdata-cli forecast_tune_optuna EURUSD --methods "ses fourier_ols" \
  --search-space '{"ses": {"alpha": {"min": 0.5, "max": 1}}, "fourier_ols": {"seasonality": [24, 120], "terms": 2}}'
```

- With several methods, write the settings below the name of each method. Methods that you leave
  out keep the ranges above. Without method names, the settings apply to all methods.
- Limits that are whole numbers give whole numbers. Add `"type": "float"` for values in between.
- `"log": true` tries small and large values equally often, which suits learning rates.
- A single value, such as `"terms": 2`, stays fixed.

### How the search chooses

If a method has at most `--n-trials` combinations (20 by default), all of them are tried.
Otherwise `--sampler tpe` learns from the errors so far where better settings are likely, and
`--sampler random` does not. Both found equally good settings in our tests, and 10, 20 or 40
tries made no clear difference.

`forecast_tune_genetic` lets the best settings of each generation produce the next one. With the
same number of tries it found slightly worse settings, so prefer `forecast_tune_optuna`.

The same `--seed` repeats the same search.

### Why you cannot search for the highest profit

The tools only look for smaller forecast errors, and not for the highest past profit, win rate or
share of right directions. In our tests, a search for those found lucky trades, and not better
settings:

- Settings chosen for their direction were right in 63% of the forecasts of the search, and in
  50% afterwards, like the default settings.
- Settings chosen for their profit then lost about as much per trade as the default ones.

Errors tell more, because each forecast shows how far off it was, while the profit of a test often
hangs on a few large moves. To see what trading on a method would have earned after costs, use the
[backtest](BACKTESTING.md#would-trading-on-it-have-paid).

### Slow methods

For methods that need about half a second or more for a forecast, such as LightGBM, the default is
20 test points instead of 100. Ten of them check the settings, so only a large lead counts.
Raise `--steps` if you have the time.

### If something fails

| What you see | Meaning |
|--------------|---------|
| "… tried settings of … failed" | The search went on without them. The warning quotes the first problem. |
| "The time limit ended the search …" | The best settings so far were checked. |
| `forecast_tuning_no_successful_settings` | No settings made a usable forecast. `error` quotes the first problem. |
| `forecast_tuning_insufficient_history` | There is no room for two test points. Move `--start` earlier, or reduce `--horizon`. |
| `invalid_search_space`, `unknown_parameter` | `error` says which setting cannot be read, or is unknown to the method. |
| `unsupported_metric` | `avg_qlike` only measures volatility forecasts. |

---

## See also

- [BACKTESTING.md](BACKTESTING.md): test a method on past prices
- [METHODS.md](METHODS.md): all methods, their settings and default values
- [VOLATILITY.md](VOLATILITY.md): how much price tends to move
- [GLOSSARY.md](../GLOSSARY.md#backtesting-metrics): how the errors are defined
