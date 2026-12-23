# Test a forecast method on past prices

**Audience:** User

Before you act on a forecast, find out what the same method would have said in the past,
and how that turned out. This page shows how to run such a test, how to read the answer,
and why the usual answer is "this method gives you no direction to trade".

**Dense terms:** [Horizon](../GLOSSARY.md#horizon) · [RMSE](../GLOSSARY.md#rmse-root-mean-squared-error) · [Directional accuracy](../GLOSSARY.md#directional-accuracy) · [Spread](../GLOSSARY.md#spread) · [Drawdown](../GLOSSARY.md#drawdown)

**Related:** [Forecasting](../FORECAST.md) · [Test a trading rule](../STRATEGY_TESTING.md) · [Volatility](VOLATILITY.md) · [Methods](METHODS.md) · [Limitations](../LIMITATIONS.md)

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

| `method` | `error_vs_benchmark_pct` | `verdict` | `avg_directional_accuracy` | `avg_return_per_trade_pct` |
|----------|------|------|------|------|
| ses | +0.47 | no_clear_difference | 0.52 (0.39 to 0.65) | −0.040 |
| theta | +3.47 | no_clear_difference | 0.54 (0.40 to 0.67) | −0.019 |
| drift | +4.19 | no_clear_difference | 0.50 (0.37 to 0.63) | −0.019 |

| Column | Meaning |
|--------|---------|
| `error_vs_benchmark_pct` | How much larger the errors were than those of the simplest possible forecast: the price stays at the last close. Negative is better. |
| `verdict` | `better` or `worse` than the simplest forecast, or `no_clear_difference` if the test cannot tell |
| `p_value` | The chance of such a lead if the method were no better. It is raised for the number of methods you tried, because one of many always looks good. |
| `avg_directional_accuracy` | Share of forecasts that got the direction right. Guessing gets half of them right. |
| `directional_accuracy_low_95`, `…_high_95` | The range that this many forecasts leave open. If it includes 0.5, guessing explains the result. |
| `avg_return_per_trade_pct` | Average result of trading each forecast, [after costs](#would-trading-on-it-have-paid) |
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

The test also trades each forecast. `trade_rule` says how, for example:

> Buy at the next bar's open if the forecast ends above the last close, sell if it ends
> below, and close the trade after 12 bars.

Every trade pays what it would have cost at your broker: the real spread at that moment,
slippage, your usual commission and overnight financing.
[Test a trading rule](../STRATEGY_TESTING.md#what-the-trades-cost) explains these costs and
how to change them. `cost_model` in the answer lists what was charged.

`trading_result` says what the average trade proves:

- `positive`: it gained more than chance explains.
- `negative`: it lost more than chance explains.
- `inconclusive`: it could be luck, or there were fewer than 30 trades.

Many forecasts expect only a tiny move, and trading them costs more than they can earn. To
trade only forecasts of more than 0.1%, add `--trade-threshold 0.001`.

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
| change the settings of one method | `--params-per-method '{"fourier_ols": {"terms": 2}}'` |
| change a setting that all tested methods know | `--methods "ses holt" --params "alpha=0.5"` |
| let every method learn from the last 1,000 bars | `--lookback 1000` |
| see each forecast and trade | `--detail full --json` |
| forecast how far the price moves, not where | [`--quantity volatility`](#volatility) |

`--start` is the first bar to forecast. The methods learn from the bars before it, and the
test points are spread over the whole period.

### What is chosen for you

| Setting | Automatic choice |
|---------|------------------|
| `--methods` | `drift`, `theta` and `ses` for prices, `theta` and `ses` for returns, `adaptive` and `ewma` for volatility |
| `--steps` | 50 test points. 10 if a method needs about half a second or more per forecast, such as `sf_autoarima`, with a warning. Fewer if the history is too short, also with a warning. |
| `--spacing` | As many bars as the horizon, so that no bar is forecast twice |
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

### Exact test points

Researchers who have to repeat a fixed list of moments can pass 1 to 200 of them, oldest
first:

```bash
mtdata-cli forecast_backtest_run BTCUSD --horizon 24 --lookback 720 --methods mlf_lightgbm --quantity return --detail full --anchors '["2026-07-06T00:00:00Z","2026-07-13T00:00:00Z"]'
```

Each value is the opening time of the last bar that the forecast may see. A bar that opened
at 00:00 on H1 is complete at 01:00, so the forecast is made then, and the trade starts at
the next bar's open.

`--steps`, `--spacing` and `--start` have no effect with `--anchors`. The test never
replaces a missing bar by a neighbour. If a bar is missing, a forecast window is incomplete,
two windows overlap, or the following bars are not those that a live forecast would name, the
whole test is refused before any forecast. The answer then lists each problem in
`anchor_resolution_issues`.

### Returns instead of prices

`--quantity return` forecasts the logarithmic change of each bar instead of the price
itself. The simplest forecast is then a change of zero, which means the same as an unchanged
price.

### Features

Some methods can learn from more than past prices. The test needs a method whose row in
`forecast_list_methods` has `supports_historical_exog` and `supports_future_exog`:

```bash
mtdata-cli forecast_backtest_run EURUSD --methods mlf_lightgbm --detail full --features '{"indicators":"rsi(14),roc(12)","future_covariates":["hour","dow"],"observed_future_policy":"carry_forward"}'
```

Indicators are one bar late, so that they contain nothing from the future. For a horizon of
more than one bar, `carry_forward` keeps their last value, because their future is unknown.
A forecast counts only if the method confirms that it used the features. With
`--detail full`, `feature_usage` shows which ones, and `anchors_verified` for how many test
points.

### Smoothed prices

`--denoise ema` smooths the prices before each forecast. Run the same test without it to
see whether that helps. A filter with `causality=zero_phase` looks at later prices, which a
live forecast cannot do. Its results are marked as research only, and there is no
recommendation.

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
| `unsupported_method` | The method does not exist. The message suggests a similar name. |
| "used less history than recommended" | The forecasts are less reliable. Move `--start` later or raise `--lookback`. |

---

## Parameter Optimization

### Genetic Search (`forecast_tune_genetic`)

Automatically find optimal parameters for a forecasting method:

```bash
mtdata-cli forecast_tune_genetic EURUSD --timeframe H1 --methods fourier_ols --horizon 12 --steps 30 --spacing 12 --metric avg_rmse --mode auto --population 20 --generations 10
```

### Genetic Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--methods` / `--method` | `fourier_ols` | One or more methods to optimize |
| `--metric` | `avg_rmse` | Metric to optimize |
| `--mode` | `auto` | Uses the metric's standard direction; `min` or `max` explicitly overrides it |
| `--lookback` | unset | Optional fixed training bars at each rolling-origin anchor. When unset, fits use expanding anchor history; the fetch planner reserves 400 pre-anchor context bars, while each method keeps its own minimum (native theta/fourier_ols: 300 bars). |
| `--steps` | 5 | Rolling-origin anchors evaluated for every candidate |
| `--spacing` | 20 | Bars between anchors; must be at least the horizon when steps is greater than 1 |
| `--slippage-bps` | `0` | Execution slippage per side; always disclosed in tuning output |
| `--spread-bps` | unset | Round-trip spread in basis points. Required with `--commission-bps-per-side` when optimizing a trading metric. |
| `--commission-bps-per-side` | unset | Commission per side in basis points. Required with `--spread-bps` when optimizing a trading metric. Pass `0` for a zero-commission assumption. |
| `--trade-threshold` | `0` | Minimum expected return required to enter a simulated trade |
| `--population` | 12 | Population size per generation (minimum 2) |
| `--generations` | 10 | Number of generations |
| `--max-search-time-seconds` | (none) | Optional wall-clock limit; returns the best completed candidate and partial-search counts |
| `--crossover-rate` | 0.6 | Probability of crossover |
| `--mutation-rate` | 0.3 | Probability of mutation |
| `--seed` | 42 | Random seed for reproducibility |

### Available Metrics

| Metric | Mode | Description |
|--------|------|-------------|
| `avg_mae` | min | Minimize mean absolute error |
| `avg_rmse` | min | Minimize root mean squared error |
| `avg_directional_accuracy` | max | Maximize direction accuracy |
| `win_rate` | max | Maximize profitable trades |
| `max_drawdown` | min | Minimize peak-to-trough loss magnitude |
| `sharpe_ratio` | max | Maximize risk-adjusted return |
| `calmar_ratio` | max | Maximize return/drawdown ratio |
| `annual_return` | max | Maximize annualized return |
| `avg_return_per_trade` | max | Maximize mean simulated trade return |
| `avg_win_loss_ratio` | max | Maximize average win relative to average loss |
| `kelly_fraction` | max | Maximize the estimated Kelly fraction |
| `half_kelly_fraction` | max | Maximize the more conservative half-Kelly fraction |

`sharpe_ratio`, `calmar_ratio`, and `annual_return` require at least 30
rolling-origin anchors. Requests with fewer steps fail before the search starts
instead of producing an annualized score from an undersized sample.

Accuracy searches may use fewer than 30 anchors for cheap smoke tests, but the
winner is labeled `selection_status: exploratory`, `selection_reliability: low`,
and `deployment_eligible: false`. Use at least 30 anchors before treating tuned
parameters as selection evidence. A zero-phase denoiser always makes every
winner and configuration hint research-only because it uses future observations.

### Custom Search Space

Define which parameters to search:

```bash
mtdata-cli forecast_tune_genetic EURUSD --methods fourier_ols --search-space '{"seasonality": {"type": "int", "min": 12, "max": 48}}'
```

**Search space format:**
```json
{
  "param_name": {
    "type": "int" | "float" | "categorical",
    "min": 0,
    "max": 100,
    "log": false,          // For float: use log scale
    "choices": [...]       // For categorical
  }
}
```

### Default Search Spaces

Each method has sensible defaults. Examples:

| Method | Parameters Searched |
|--------|-------------------|
| `theta` | none (the canonical native Theta model fits its own smoothing parameters) |
| `arima` | p (0-3), d (0-2), q (0-3) |
| `fourier_ols` | seasonality (8-96), terms (1-6), trend (true/false) |
| `sf_autoarima` | seasonality, stepwise, d, D |
| `mlf_lightgbm` | n_estimators, learning_rate, num_leaves, max_depth |

---

## See also

- [FORECAST.md](../FORECAST.md): forecasting overview
- [STRATEGY_TESTING.md](../STRATEGY_TESTING.md): test trading rules at real costs
- [METHODS.md](METHODS.md): all methods and their settings
- [DENOISING.md](../DENOISING.md): smoothing filters
- [GLOSSARY.md](../GLOSSARY.md#backtesting-metrics): how the errors are defined
