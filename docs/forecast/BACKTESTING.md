# Test a forecast method on past prices

**Audience:** User

Before you act on a forecast, find out what the same method would have said in the past,
and how that turned out. This page shows how to run such a test, how to read the answer,
and why the usual answer is "this method gives you no direction to trade".

**Dense terms:** [Horizon](../GLOSSARY.md#horizon) · [RMSE](../GLOSSARY.md#rmse-root-mean-squared-error) · [Directional accuracy](../GLOSSARY.md#directional-accuracy) · [Spread](../GLOSSARY.md#spread) · [Drawdown](../GLOSSARY.md#drawdown)

**Related:** [Forecasting](../FORECAST.md) · [Find better settings](TUNING.md) · [Test a trading rule](../STRATEGY_TESTING.md) · [Volatility](VOLATILITY.md) · [Methods](METHODS.md) · [Limitations](../LIMITATIONS.md)

---

## Quick start

```bash
mtdata-cli forecast_backtest_run EURUSD
```

This only reads prices and takes a few seconds. It goes back to 50 past moments, lets three
simple methods forecast the next 12 hours from each of them, and compares every forecast
with what the price really did. No method sees anything that came later.

To test other methods, or a longer forecast, add them:

```bash
mtdata-cli forecast_backtest_run EURUSD --methods theta,holt,sf_autoarima --horizon 24
```

---

## Read the answer

**`recommendation` comes first, because it is the answer.** On EURUSD it often says:

> No method was reliably better than assuming that the price stays where it is, so none of
> them gives a direction worth trading.

That is not a fault of the test. Prices over hours and days are close to unpredictable. We
ran this test 360 times with six fast methods, on 15 markets and bars from 15 minutes to one
day, and not once was a method reliably better. If `beats_benchmark` is `true`, one was in
your test, and it is named.

**`ranked_methods` has one row for each method**, with the smallest error first. A typical
answer for EURUSD on H1 (one-hour) bars, with the most important columns:

| `method` | `error_vs_benchmark_pct` | `verdict` | `avg_directional_accuracy` | `forecasts_not_traded` | `avg_return_per_trade_pct` |
|----------|------|------|------|------|------|
| theta | −0.99 | no_clear_difference | 0.58 (0.44 to 0.71) | 0 | +0.041 |
| ensemble | −0.38 | no_clear_difference | 0.58 (0.44 to 0.71) | 26 | |
| ses | +0.02 | no_clear_difference | 0.46 (0.33 to 0.60) | 50 | |

Theta looks good here: smaller errors, 58% right directions and a profit. But its `p_value` was
0.33, so luck gives such a lead in one of three tests. The verdict tells you that.

| Column | Meaning |
|--------|---------|
| `error_vs_benchmark_pct` | How much larger the errors were than those of the simplest possible forecast: the price stays at the last close. Negative is better. |
| `verdict` | `better` or `worse` than the simplest forecast, or `no_clear_difference` if the test cannot tell |
| `p_value` | The chance of such a lead if the method were no better. It is raised for the number of methods you tried, because one of many always looks good. A `worse` method has none. |
| `avg_directional_accuracy` | Share of forecasts that got the direction right. Guessing gets half of them right. |
| `directional_accuracy_low_95`, `…_high_95` | The range that this many forecasts leave open. If it includes 0.5, guessing explains the result. If you test many methods, one of them lies above 0.5 by luck: with eight that only guess, in every fourth test. |
| `forecasts_not_traded` | Forecasts that expect less than a trade costs, [so they are not traded](#would-trading-on-it-have-paid) |
| `avg_return_per_trade_pct` | Average result of trading the others, after costs. It is left out if there were fewer than 30 trades. |
| `avg_rmse`, `avg_mae` | The errors themselves, in the unit of the price |
| `successful_tests`, `status` | Methods that missed a test point are `partial` and get no rank, because the others had a harder task |
| `training_bars` | How many bars each forecast learned from |

A method is called `better` only if its errors at the same test points were at least 1%
smaller *and* luck rarely explains that (a p-value of at most 0.05).

### Why not simply take the best row?

Because the best row is often there by luck. We let the test choose a method, and then
watched how that method did on the next prices, compared with the last price as forecast:

| Test points | Chosen method was worse later | Its later errors |
|-------------|------|------|
| 5 | in 68% of cases | 10.7% larger |
| 20 | in 56% | 1.7% larger |
| 50 (default) | in 44% | 0.4% larger |
| 100 | in 37% | 0.2% larger |

So use at least 50 test points, and follow the `recommendation` instead of the first row.

---

## Would trading on it have paid?

The test also trades the forecasts. `trade_rule` says how, for example:

> Buy at the next bar's open if the forecast ends above the last close by more than 0.0062%,
> sell if it ends below by more than 0.0062%, and close the trade after 12 bars. Trading every
> forecast would cost that much on average, so smaller moves cannot pay.

Nearly half of the forecasts of the default methods expect less than that, and nine of ten of
`ses`. `forecasts_not_traded` counts them. To choose the smallest move yourself, set
`--trade-threshold 0.001` for 0.1%, or 0 to trade every forecast.

Every trade pays what it would have cost at your broker: the real spread at that moment,
slippage, your usual commission and overnight financing.
[Test a trading rule](../STRATEGY_TESTING.md#what-the-trades-cost) explains these costs and
how to change them. `cost_model` in the answer lists what was charged.

`trading_result` says what the average trade proves:

- `positive`: it gained more than chance explains.
- `negative`: it lost more than chance explains.
- `inconclusive`: it could be luck, or there were fewer than 30 trades.

The more methods you test at once, the clearer a result has to be.

There is no stop loss in these trades. To test targets and stops, use
[`strategy_validate`](../STRATEGY_TESTING.md#fixed-targets-and-stops) or the
[barrier tools](../BARRIER_FUNCTIONS.md#validate-probabilities-on-history).

---

## Common changes

| You want to | Add |
|-------------|-----|
| forecast further ahead | `--horizon 24` |
| test a certain period | `--start 2026-01-01 --end 2026-06-30` |
| get a clearer result | `--steps 100` (at most 200) |
| change the settings of one method | `--params-per-method '{"ses": {"alpha": 0.5}}'` |
| change a setting that all tested methods know | `--methods "ses holt" --params "alpha=0.5"` |
| let every method learn from the last 1,000 bars | `--lookback 1000` |
| see each forecast and trade | `--detail full --json` |
| forecast how far the price moves, not where | [`--quantity volatility`](#volatility) |

`--start` is the first bar to forecast. The methods learn from the bars before it, and the
test points are spread over the whole period. If your broker has too few bars before it, the
test begins later, and a warning says so.

### What is chosen for you

| Setting | Automatic choice |
|---------|------------------|
| `--methods` | `ensemble`, `theta` and `ses` for prices, `ensemble` and `theta` for returns, `adaptive` and `ewma` for volatility |
| `--steps` | 50 test points, or more, but fewer than 100, to cover the whole period after `--start`. 10 if a method needs about half a second or more per forecast, such as `sf_autoarima`, with a warning. Fewer if the history is too short, also with a warning. |
| `--spacing` | A few bars more than the horizon, so that no bar is forecast twice and the tests start at all hours of the day |
| `--lookback` | The history that a live forecast with the method would use |
| Costs | The real ones of your broker |

If you set `--steps` or `--spacing` yourself and they don't fit into the available history,
the test is refused and says how many bars are missing.

---

## Volatility

```bash
mtdata-cli forecast_backtest_run EURUSD --quantity volatility --methods adaptive,har_rv,garch
```

Here the question is how far the price moves, in either direction. Methods can answer it
much better than the question of direction. They are compared with `adaptive`, the default
of [`forecast_volatility_estimate`](VOLATILITY.md), so use another method only if the
`recommendation` names it.

The rank follows `avg_qlike`, a score that is 0 for perfect forecasts. It punishes a
forecast that was too low more than one that was too high, and the few wildest days don't
decide it alone. No trades are simulated.

`--lookback` applies to all methods except `har_rv`, which takes its own setting:
`--params-per-method '{"har_rv": {"days": 120}}'`.

---

## Deeper detail

### How the test points are chosen

```text
[----- history that the method may see -----][ next bars: forecast and reality ]
                                            ^
                                       test point
```

A test point is a completed bar, and in the answer it is called an *anchor*. The last
forecast ends with the newest completed bar, or at `--end`. The others lie `--spacing` bars
apart before it. `analysis_time_window` shows the first and last anchor and the first and
last forecast bar. All times are the UTC opening times of bars.

With 12 hourly bars from one test point to the next, all tests would start at the same two
hours of the day. That matters, because spreads are widest right after the broker's midnight:
on EURUSD, the same test was charged between 0 and 1.5 basis points per trade, depending on
the hour at which it was run. So the automatic distance is 13 bars there, and the tests
move through the whole day. `backtest_plan.starts_at_hours_utc` lists the hours.

### Exact test points

Researchers who have to repeat a fixed list of moments can pass 1 to 200 of them, oldest
first:

```bash
mtdata-cli forecast_backtest_run BTCUSD --horizon 24 --lookback 720 --methods mlf_lightgbm --quantity return --detail full --anchors '["2026-07-06T00:00:00Z","2026-07-13T00:00:00Z"]'
```

Each value is the opening time of the last bar that the forecast may see. A bar that opened
at 00:00 on H1 is complete at 01:00, so the forecast is made then, and the trade starts at
the next bar's open.

To repeat a test, take the values of `anchor` from its answer with `--detail full`.

`--steps`, `--spacing` and `--start` have no effect with `--anchors`. The test never
replaces a missing bar by a neighbour. If a bar is missing, a forecast window is incomplete,
or two windows overlap, the whole test is refused before any forecast. The answer then lists
each problem in `anchor_resolution_issues`.

### Returns instead of prices

`--quantity return` forecasts the logarithmic change of each bar instead of the price
itself. The simplest forecast is then a change of zero, which means the same as an unchanged
price.

### Features

Some methods can learn from more than past prices. The test needs a method whose row in
`forecast_list_methods` has `supports_historical_exog` and `supports_future_exog`:

```bash
mtdata-cli forecast_backtest_run EURUSD --methods mlf_lightgbm --detail full --features '{"indicators":"rsi(14),roc(12)","future_covariates":["hour","dow"]}'
```

Indicators are one bar late, so that they contain nothing from the future. For the bars to
forecast they are unknown, so their latest value stands in for all of them.
A forecast counts only if the method confirms that it used the features. With
`--detail full`, `feature_usage` shows which ones, and `anchors_verified` for how many test
points.

### Smoothed prices

`--denoise ema` smooths the prices before each forecast. Run the same test without it to
see whether that helps. Each forecast smooths only the bars up to its test point, as a live
forecast does. So the test is fair for filters with `causality=zero_phase`, too, although they
[look ahead](../DENOISING.md#avoiding-look-ahead-bias) on a chart.

### All fields with `--detail full`

| Field | Meaning |
|-------|---------|
| `results.<method>.details` | One entry for each test point: `anchor`, `forecast`, `actual`, `actual_timestamps`, `mae`, `rmse`, `expected_return`, `direction_correct`, the settings in `params_used`, and the trade with its `entry_price`, `exit_price`, `cost_bps` and `trade_return` |
| `results.<method>.metrics` | All trading figures. Yearly ones need at least 30 trades. |
| `results.<method>.evidence` | The 95% range of the average trade |
| `history_quality` | Bars that were removed from the history, and why |

Volatility entries have `forecast_sigma` and `realized_sigma` instead of the two paths, and
the evidence that the method gives about its inputs. A forecast that the method itself calls
unusable is not scored.

### If a method fails

| What you see | Meaning |
|--------------|---------|
| `status: partial` and a warning | Some forecasts of a method failed or ended early. It gets no rank, and the warning quotes the first problem. |
| `status: failed`, `forecast_backtest_no_successful_methods` | No method made a usable forecast. `error` quotes the first problem. |
| `forecast_backtest_insufficient_history` | The wanted test points don't fit. `history_shortfall_bars` says how many bars are missing, and `steps_possible` how many points would fit. |
| `history_request_too_large` | `har_rv` measures with short bars, and the test would need more than 150,000 of them. Use fewer `--steps`, a smaller `--spacing`, or a longer `rv_timeframe`, as in `--params-per-method '{"har_rv": {"rv_timeframe": "H1"}}'`. |
| `unsupported_method` | The method does not exist. The message suggests a similar name. |
| "used less history than recommended" | The forecasts are less reliable. Move `--start` later or raise `--lookback`. |

---

## See also

- [FORECAST.md](../FORECAST.md): forecasting overview
- [TUNING.md](TUNING.md): find better settings for a method
- [STRATEGY_TESTING.md](../STRATEGY_TESTING.md): test trading rules at real costs
- [METHODS.md](METHODS.md): all methods and their settings
- [DENOISING.md](../DENOISING.md): smoothing filters
- [GLOSSARY.md](../GLOSSARY.md#backtesting-metrics): how the errors are defined
