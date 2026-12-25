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

This only reads prices and takes about 20 seconds. It has two rounds:

1. **The search.** Four simple methods forecast the next 12 hours from 50 past moments, with
   their default settings and up to 20 others.
2. **The check.** The five best settings of each method, and its default ones, forecast from
   the next 50 moments, which the search has not seen.

Only the second round decides. If you try enough settings, some of them suit any stretch of
prices by luck, and stop working when it is over.

To tune other methods, name them:

```bash
mtdata-cli forecast_tune_optuna EURUSD --methods "analog sf_arima"
```

---

## Read the answer

**`recommendation` comes first, because it is the answer.** On EURUSD it usually says:

> No method was reliably better than assuming that the price stays where it is, so none of them
> gives a direction worth trading. Keep the default settings of all methods, because no others
> were reliably better.

`method` is then `naive`, which stands for that simplest forecast, as in a
[backtest](BACKTESTING.md#read-the-answer).

| Field | Meaning |
|-------|---------|
| `method`, `params` | What to forecast with. A method is named only if it beat the simplest forecast. `params` is empty for the default settings. |
| `settings` | `tuned` if `params` has other settings than the default ones, otherwise `default` |
| `beats_benchmark` | Whether the method was reliably better than the simplest forecast. If not, don't trade its direction, however well it is tuned. |
| `params_per_method` | The settings to use for each method that you tuned, whether it beat the simplest forecast or not. Methods that keep the default ones are left out, or have `{}` with `--json`. |

If other settings are recommended, pass them on to a live forecast with `--params`, and keep
everything else as in the search: timeframe, horizon and lookback.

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

Expect less than the check shows, because it picks the best of up to five settings. In six cases
with such a proof, the errors of the next 100 forecasts were 5% smaller on average, and not 11%.
In half of them, they were not smaller at all.

### Why so strict?

Because we tried it the easy way first. We ran this search on 15 markets, with bars from
15 minutes to one day, and followed the chosen settings over the next 100 forecasts.

When any lead of 1% was enough, one method in five got other settings. These had made 2.6%
smaller errors in the check, and then made 0.5% **larger** ones than the default settings.

So most settings that look better are not. The default settings come from tests on all of these
markets, and the prices of a single one rarely tell more.

---

## When a search pays off

For prices, so far never. We ran 145 searches on 15 markets, with bars from 5 minutes to one day.
Only one of them found better settings, a season of 8 hours for `theta` on NZDUSD, and these were
no better over the next 100 forecasts. That did not change when the methods learned from only 300
bars instead of 1,000. And no method was reliably better than repeating the last price, with any
settings.

So use the default settings, and spend your time elsewhere. A search is still useful to

- **check an idea of your own**, such as a pattern of 8 hours, before you rely on it
  (`--search-space`, see [below](#try-your-own-settings)),
- **find out that a tip is worthless**: name the method and the settings that somebody
  recommended, and look at the `verdict`.

---

## Compare timeframes

```bash
mtdata-cli forecast_optimize_hints EURUSD
```

This runs the same search on one-hour, four-hour and daily bars, which takes about 45
seconds, and ranks timeframes, methods and settings. Prices move further on longer timeframes, so
errors in price units can't be compared. The ranking therefore uses the error in relation to the
simplest forecast. `recommendation` names a timeframe only if a method beat that forecast on it.

Choose other timeframes with `--timeframes M15 H1`, and the number of rows with `--top-n`.

---

## Volatility

```bash
mtdata-cli forecast_tune_optuna EURUSD --quantity volatility
```

This tunes three methods that estimate [how much prices move](VOLATILITY.md), and compares them
with `adaptive`, the default method, which needs no tuning. It takes about 45 seconds. In 86 searches
on 15 markets, no tuned method was reliably better than `adaptive`.

---

## Common changes

| You want to | Add |
|-------------|-----|
| forecast further ahead | `--horizon 24` |
| try your own values | `--methods "theta fourier_ols" --search-space '{"seasonality": [12, 24, 48]}'` |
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
| `fourier_ols` | `seasonality` of 5, 6, 8, 12, 24, 48 or 96 bars: a day on charts from 15 minutes to four hours, and a week on daily ones |
| `seasonal_naive` | `seasonality` from 2 to 96 bars |
| `ses` | `alpha` from 0.05 to 1 |
| `holt` | `damped=false` |
| `holt_winters_add`, `holt_winters_mul` | `seasonality` of 5, 6, 8, 12, 24 or 48 bars, and `damped` |
| `arima` | `p` and `q` up to 2, `d` up to 1 |
| `sarima` | the same, `P` and `Q` up to 1, `seasonality` of 4, 6 or 12 bars |
| `sf_arima` | an `order` of (0,1,1), (1,1,0), (2,1,1) or (2,1,2) |
| `analog` | `window_size` from 16 to 64, `top_k` from 50 to 400 |
| `mlf_lightgbm` | `n_estimators` from 25 to 400, `num_leaves` from 3 to 31, `min_child_samples` from 20 to 200 |
| `mlf_rf` | `min_samples_leaf` from 0.01 to 0.2 |
| `sf_theta`, `sf_autoarima` and most other `sf_*` methods, `skt_theta`, `skt_naive` | a season of 5, 6, 8, 12 or 24 bars, or none |
| `chronos3`, `timestral` and other pretrained models | `context_length` from 250 to 4,000 bars |
| `ewma` (volatility) | `lambda_` from 0.9 to 0.995 |
| `yang_zhang` and other window methods (volatility) | `window` from 10 to 500 bars |
| `garch` and its relatives (volatility) | `p` and `q` of 1 or 2, `fit_bars` of 500, 1,000 or 2,000 |

The ranges are narrow on purpose: in our tests, a search over the one setting that matters found
better values than a search over everything.

Some methods get no search unless you [give the settings yourself](#try-your-own-settings).
`naive` and `drift` have none. `ets`, `sf_ets`, `sf_autoets` and `skt_autoets` decide themselves
about a season, and nearly always leave out the one that they are given. For `theta` and
`ensemble`, trying seasons never paid off.

### Try your own settings

`--search-space` takes a list of values, or limits, for each setting:

```bash
mtdata-cli forecast_tune_optuna EURUSD --methods "ses fourier_ols" \
  --search-space '{"ses": {"alpha": {"min": 0.5, "max": 1}}, "fourier_ols": {"seasonality": [24, 120], "terms": 2}}'
```

- With several methods, write the settings below the name of each method. Methods that you leave
  out keep the ranges above.
- Settings without a method name apply to all methods that you tune. If you leave out `--methods`,
  too, those default methods are tuned that have all of these settings, and a warning names the others.
- Limits give whole numbers for settings that count something, such as bars, and numbers with decimals
  for weights such as `alpha`. `"type": "float"` or `"type": "int"` decides it yourself.
- `"log": true` tries small and large values equally often, which suits learning rates.
- A single value, such as `"terms": 2`, stays fixed.

### How the search chooses

Each method gets up to `--n-trials` tries: 20 in `forecast_tune_optuna`, and 10 on each timeframe
in `forecast_optimize_hints`. In our tests, 10, 20 or 40 tries made no clear difference.

- If a method has no more combinations than that, all of them are tried.
- If a single number varies, as for `ses`, it is tried at even distances between its limits.
- If several numbers vary, as for `analog`, a *sampler* chooses. `--sampler tpe` draws ten settings at
  random and then learns from their errors where better ones are likely. `--sampler random` does not
  learn. Both found equally good settings in our tests.

`forecast_tune_genetic` lets the best settings of each generation produce the next one. With the
same number of tries it found slightly worse settings, so prefer `forecast_tune_optuna`.

`tuning_plan` in the answer has the number of test points and of settings that were tried. If a
sampler chose them, it names the sampler and its `seed`, which repeats the same search.
`analysis_time_window` shows the period of the test points.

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

For methods that need about half a second or more for a forecast, such as `sarima` and
`sf_autoarima`, the default is 20 test points instead of 100. Ten of them check the settings, so
only a large lead counts. Raise `--steps` if you have the time. For volatility, only `sarima` is slow,
and only with a season of more than 12 bars. The search tries one of 24 by default.

### If something fails

| What you see | Meaning |
|--------------|---------|
| "… tried settings of … failed" | The search went on without them. The warning quotes the first problem. |
| "… forecasts with the default settings of … failed" | The comparisons leave out these test points. If more than one in ten fails, the default settings count as failed, too. |
| "used less history than recommended" | The oldest test points have few bars before them, so settings that did well there may not suit a live forecast. Move `--start` later, or use fewer `--steps`. |
| "The time limit ended the search …" | The best settings so far were checked. |
| `forecast_tuning_no_successful_settings` | No settings made a usable forecast. `error` quotes the first problem. |
| `forecast_tuning_insufficient_history` | There is no room for two test points. Move `--start` earlier, or reduce `--horizon`. |
| `invalid_search_space`, `unknown_parameter` | `error` says which setting cannot be read, or is unknown to the method. |
| `history_request_too_large` | `har_rv` measures with short bars, and so many test points would need more than 150,000 of them. On daily charts, `--steps 80` still fits. |
| `unsupported_metric` | `avg_qlike` only measures volatility forecasts. |

---

## See also

- [BACKTESTING.md](BACKTESTING.md): test a method on past prices
- [METHODS.md](METHODS.md): all methods, their settings and default values
- [VOLATILITY.md](VOLATILITY.md): how much price tends to move
- [GLOSSARY.md](../GLOSSARY.md#backtesting-metrics): how the errors are defined
