# `forecast_generate` reference

**Audience:** Operator

Deep dive into the main price-path command: next **N bars**, many methods, optional indicators/denoise, and quantity modes. Start with [FORECAST.md](../FORECAST.md) for the big picture; use this page for flags and pipeline detail.

**Related:** [Forecasting](../FORECAST.md) · [Methods](METHODS.md) · [Indicators](../TECHNICAL_INDICATORS.md) · [Denoising](../DENOISING.md) · [Barriers](../BARRIER_FUNCTIONS.md)

---

## Basic usage

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12
```

**Output:**
```
symbol: EURUSD
timeframe: H1
method: ensemble
horizon: 12
quantity: price
last_observation_time: "2026-12-04T18:00Z"
current_price: 1.08268
forecast[12]{time,bar_state,value,lower_price,upper_price}:
  "2026-12-04T18:00Z",forming,1.08267,1.08181,1.08354
  "2026-12-04T19:00Z",future,1.08267,1.08124,1.0841
  ...
forecast_vs_last_price:
  direction: neutral
  direction_actionable: false
  horizon_delta_pct: -0.0074
ci_status: available
ci_alpha: 0.1
interval_method: recent_volatility
ensemble.methods[3]: naive,theta,fourier_ols
history_bars_used: 1000
```

The short answer has what you need to use the forecast. `--detail standard` adds how it was
made: settings of the method, the history window and the state of the last bar. `full` adds all
technical details, and `summary` shows only the first and the last bar.

Forecast row `time` is the target bar's **open timestamp**, while `value` is
the predicted **bar close** and `lower_price` / `upper_price` its 90% range. `bar_state` is `forming` when that target bar is
already in progress, `future` before it opens, and `closed` when its wall-clock
interval has elapsed. With `--as-of`, these states are
evaluated at the replay timestamp. With `--start`/`--end`, they are evaluated at
the resolved historical information cutoff, so unobserved historical targets
are not relabeled using retrieval time.

A forecast learns from closed bars only, but it starts at `current_price`, the latest price of the
bar that is still running. The first row is the close of that bar, and its range covers only the
time that is left. The newest price helps more than any choice of a method: at random moments of 15
markets, the errors were a third smaller at the first bar than those of forecasts from the last
close, 10 to 17% smaller at the second bar, and 1 to 4% at the twelfth. In a closed market and in
forecasts of the past there is no `current_price`, and the forecast starts at `last_price`. The
short answer shows only the price from which the forecast starts and `horizon_delta_pct` counts.

The horizon counts bars that will really come, not hours that pass. When they open is
read off the last four weeks, so nights, weekends, and the daily pause of an index or of
gold have no rows. On 25 December and 1 January, only markets that never close have some.

For stocks with an unambiguous NYSE or Nasdaq suffix, the holidays, half days, and clock
changes of New York are known as well. If the history is too short to show their hours,
the regular ones from 09:30 to 16:00 are used, and `calendar_treatment` says so.

`last_price` is the close of the last completed bar, and `last_observation_time` is when it
closed. Like all prices of bars, both prices are mostly bids, so you could not buy at them.

For `analog` forecasts, `best_matches` names the most similar past stretches; see
[Analog Forecasting](PATTERN_SEARCH.md#analog-forecasting).

---

## Parameters

### Required
| Parameter | Description |
|-----------|-------------|
| `symbol` | Trading symbol (positional argument) |

### Method Selection
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--library` | `native` | Method library: native, statsforecast, sktime, mlforecast, pretrained |
| `--method` | `ensemble`, `theta` with `--target-spec`, `adaptive` for volatility | Method name within the library. [Which one should I use?](METHODS.md#which-method-should-i-use) |
| `--params` | — | Method-specific parameters (JSON or `key=value`) |
| `--model-cache` | `use_existing` | What to do with [stored models](../FORECAST.md#background-training--model-store): `use_existing` takes a fitting one, or trains a model for this forecast only. `reuse` also stores that model for later. `ephemeral` ignores the store, and `require_existing` never trains |
| `--model-id` | — | Use exactly this stored model, with the lookback that it was trained with. If it does not fit the other settings, the answer names the differences |
| `--async-mode` | `false` | Train the model [in the background](../FORECAST.md#in-the-background) and answer at once with a `task_id`. Not for single commands, because the training ends with its program |

Method parameters are validated against the selected method before history is
fetched. Misspelled or unsupported keys return `unknown_parameter` with
`unknown_keys`, `valid_keys`, and close-name suggestions. Methods shown with no
parameters in [METHODS.md](METHODS.md), such as `naive` and `drift`, reject a
non-empty `--params` mapping.

### Window
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--timeframe` | `H1` | Candle timeframe |
| `--horizon` | 12 | Available bars to forecast; closed equity-session intervals do not count |
| `--lookback` | auto | Historical bars to learn from, always the newest ones: [1,000 for most methods](METHODS.md#how-much-history-a-forecast-learns-from), and at most 100,000 |
| `--as-of` | now | Reference time (for backtesting) |
| `--start` / `--end` | — | Learn from all bars of this period. Without an end, it runs to the latest closed bar. With `--lookback`, only the last bars of the period count. Not together with `--as-of` |

When an explicit historical range contains fewer bars than `--lookback`, the
forecast remains available but reports `lookback_satisfied=false`, the exact
`lookback_shortfall_bars`, and low reliability with a structured warning.

A short history also leaves `analog` few similar stretches to find. With fewer than 10, the
request fails and says so.

### Target
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--quantity` | `price` | What to forecast: price, return, volatility |
| `--target-spec` | — | Optional structured target transformation or aggregation settings |

### Output

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--detail` | `compact` | `compact`: forecast, range and direction. `standard`: also how it was made. `full`: also all technical details. `summary`: only the first and last bar |

### Uncertainty
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--ci-alpha` | 0.1 | Chance that a price ends outside the range: 0.1 gives a 90% range, 0.05 a 95% range, and 0 turns it off. A custom target gets a range only if you set this |

Prices and returns get their range from recent volatility, whatever the method. Only `analog`,
`mc_gbm` with a `sigma`, and custom targets use the range of the method;
`interval_method` tells you which one it is. [How sure is a forecast?](UNCERTAINTY.md) explains
how to read the range and how well it holds.

`direction` is `bullish` or `bearish` only if the whole range at the last bar lies above or below
the price that the forecast starts from. [The usual 90% range never does](UNCERTAINTY.md#direction),
so only methods with a range of their own can name a direction. Moves smaller than usual for the
horizon, or below 0.05%, are neutral.

Some methods, such as `mlf_rf` and `sf_autoarima`, train a model first. That mostly takes less
than half a second, so a forecast does not store its model. It uses one that you trained with
`forecast_train`, if it fits. For settings that take seconds, add `--model-cache reuse`: the next
forecast with the same settings from the same bar then finds the model. The short answer names a
stored model in `model_info`, with the time of the last bar that it learned from.

### Pipeline
| Parameter | Description |
|-----------|-------------|
| `--denoise` | Learn from smoothed prices (ema, kalman, etc.). The forecast still starts at the real last price. [It does not make prices easier to forecast](../FORECAST.md#denoising) |
| `--features` | Feature specification |
| `--dimred` | Dimensionality-reduction method name or JSON specification |

---

## Quantity (`--quantity`)

`forecast_generate` can model different target quantities:

- `price` (default): forecasts the future **close price**.
- `return`: forecasts **per-bar log returns** (`ln(close_t / close_{t-1})`). Output identifies `return_unit=log_return` and includes a reconstructed price path when possible. Convert one bar to a simple return with `expm1(return)`; convert the full horizon with `expm1(sum(returns))`. For example, a log return of `0.1` is a simple return of about **10.517%**, not 10%.
- `volatility`: forecasts **how far the price may move**, like [`forecast_volatility_estimate`](VOLATILITY.md). It takes the methods and `--params` of that tool, and learns from prices alone: `--target-spec`, `--features` and stored models are refused. The default is `adaptive`. `expected_move` is in units of the price, and the row in percent.

Examples:
```bash
# Price forecast (default)
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --quantity price

# Return forecast (log returns) + reconstructed price path
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --quantity return

# Volatility forecast (forecast_volatility_estimate has a clearer answer)
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --quantity volatility
```

---

## Dimensionality Reduction (`--dimred`)

Many inputs (`--features`) often say the same thing: five moving averages move together. Dimensionality reduction turns
them into a few before the method learns from them.

| Method | What it does | Settings |
|--------|--------------|----------|
| `pca` | New features that hold as much of the movement as possible (principal components) | `n_components`: how many, or the share of the movement that they hold together (default 0.95) |
| `svd` | The same for a fixed number | `n_components` (default 2) |
| `spca` | Like `pca`, but each new feature uses only some of the old ones | `n_components` (2), `alpha` (1.0) |
| `kpca`, `isomap` | Like `pca`, for curved relations | `n_components` (2); `kernel`, `gamma`, `degree`, `coef0`; `n_neighbors` (5) |
| `selectkbest` | Keeps the features that say most about the target | `k`: how many (default 5) |

```bash
mtdata-cli forecast_generate EURUSD --horizon 12 --method mlf_lightgbm --features '{"include":"ohlcv","indicators":"rsi(14),macd(12,26,9),adx(14)"}' --dimred pca
```

All features count in units of their usual deviation, so ticks in thousands do not outweigh an RSI. `selected_columns`
(with `--detail full`) names what the method got.

Do not expect better forecasts. On past volume of 7 markets, forecasts with a reduction were as good as with all
features, within the chance of the test.

Prices and indicators are shifted by one bar before training, including `close`. For
the bars to forecast, the latest values stand in for unknown ones. `include=ohlcv`
is short for open, high, low and the volume.

Known-future calendar tokens are `hour`, `dow`, `month`, `day`, `doy`, `week`,
`minute`, `mod`, `is_weekend`, `is_holiday`, and `fourier:<positive integer>`.
Aliases such as `hr`, `weekday`, and `holiday` are accepted. Unsupported tokens
or a calendar that cannot be built reject the feature request.

Tip: `GET /api/dimred/methods` lists the methods with their settings (see [../WEB_API.md](../WEB_API.md)). The focused Web UI forecast panel is univariate and does not apply dimred; use CLI, MCP, or the Tools runner when you need features plus reduction.

---

## Model Libraries

### Native (`--library native`)

Built-in implementations with minimal dependencies.

```bash
mtdata-cli forecast_generate EURUSD --library native --method theta
mtdata-cli forecast_generate EURUSD --library native --method arima
mtdata-cli forecast_generate EURUSD --library native --method mc_gbm
mtdata-cli forecast_generate EURUSD --library native --method analog
```

**Available models:**
```bash
mtdata-cli forecast_list_library_models native
```

### StatsForecast (`--library statsforecast`)

Fast statistical models from Nixtla.

```bash
mtdata-cli forecast_generate EURUSD --library statsforecast --method AutoARIMA
mtdata-cli forecast_generate EURUSD --library statsforecast --method AutoETS
```

**Requires:** `pip install statsforecast`

**Note:** Use capitalized class names (AutoARIMA, not autoarima). Or use native wrappers (`sf_autoarima`).

### Pretrained (`--library pretrained`)

Foundation models, which learned from many other series before. Good for volume, not for prices.

```bash
mtdata-cli forecast_generate EURUSD --method chronos3 --target-spec column=tick_volume
mtdata-cli forecast_generate EURUSD --method timestral --target-spec column=tick_volume
mtdata-cli forecast_generate EURUSD --method chronos3 --params "model_name=amazon/chronos-3-small"
```

`--library pretrained` without a method uses `chronos3`.

**Parameters:** `model_name`, `context_length`, `quantiles` and `device`, the same for all of them.

[Foundation models](METHODS.md#foundation-models-pretrained) compares them, and names the
installation and the license of each. Two licenses limit what you may do: `timesfm3` is for tests
and research only, and `timestral` is not for larger companies.

Tip: `mtdata-cli forecast_list_library_models pretrained` shows what works in your environment, and
how to repair what does not.

### sktime (`--library sktime`)

Scikit-learn style time series forecasters. `forecast_list_library_models sktime` lists those that
mtdata runs, and an unknown name is an error.

```bash
mtdata-cli forecast_generate EURUSD --library sktime --method ThetaForecaster
mtdata-cli forecast_generate EURUSD --library sktime --method NaiveForecaster --params "strategy=last sp=24"
```

**Requires:** `pip install sktime`

### MLForecast (`--library mlforecast`)

Machine learning models with lag features.

```bash
mtdata-cli forecast_generate EURUSD --library mlforecast --method LGBMRegressor --params "num_leaves=15"
```

Name the model by its class. An unknown name lists the approved ones. `--params` takes the settings of
that model, next to `lags` and `differences`.

**Requires:** `pip install mlforecast lightgbm`

---

## Common Models

### Classical

| Model | Description | Example Params |
|-------|-------------|----------------|
| `theta` | Smoothed level plus half of the trend | `seasonality=24` |
| `naive` | Last value repeated | — |
| `ses` | Simple exponential smoothing | `alpha=0.3` |
| `holt` | Recent trend, which fades out | `damped=false` |
| `arima` | ARIMA(p,d,q) | `p=2 d=1 q=2` |
| `sarima` | Seasonal ARIMA | `seasonality=24` |

### Random Walk and Market Phases

| Model | Description | Example Params |
|-------|-------------|----------------|
| `mc_gbm` | Random walk with a trend and volatility that you assume | `mu=0.0001 sigma=0.001` |
| `hmm_mc` | Whether the market is calm or wild now | `n_states=3` |

### Pattern-Based

| Model | Description | Example Params |
|-------|-------------|----------------|
| `analog` | What followed similar past stretches | `window_size=64` |
| `ensemble` | Average of several methods | `methods=theta,naive` |

### Foundation

| Model | Description | Example Params |
|-------|-------------|----------------|
| `chronos3` | Chronos-3 by Amazon | `model_name=amazon/chronos-3-small` |
| `timestral` | Timestral by Mistral AI | `quantiles=[0.25,0.75]` |
| `chronos2`, `chronos_bolt` | Older Chronos models | `device=cpu` |
| `timesfm`, `timesfm3` | TimesFM 2.5 and 3 by Google | `context_length=512` |

---

## Examples

### Basic Forecast
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta
```

### With a 95% range
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --ci-alpha 0.05
```

### Calm and Wild Phases
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method hmm_mc
```

### Volume, With a Foundation Model
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 24 --method chronos3 --target-spec column=tick_volume --ci-alpha 0.1
```

### Analog Forecasting
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method analog --params "window_size=64"
```

### With Denoising
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta --denoise ema
```

### Ensemble

`ensemble`, the default method for prices, forecasts with several methods and takes their average.
Without settings, these are `naive`, `theta` and `fourier_ols`.

| Setting | Meaning |
|---------|---------|
| `methods` | Methods to combine |
| `mode` | `average`, or `rmse_weighted` to give methods with smaller recent errors more weight |
| `weights` | Your own weights, one per method, with `mode=average` |
| `cv_points` | Past forecasts per method that decide the weights of `rmse_weighted` |
| `method_params` | Settings per method |
| `seasonality` | Bars after which the pattern repeats, for every method that knows patterns. One in `method_params` comes first |
| `expose_components` | Show what each method forecast, with `--detail standard` (default: true) |

```bash
mtdata-cli forecast_generate EURUSD --method ensemble --params "methods=theta,naive,arima"
mtdata-cli forecast_generate EURUSD --method ensemble --params "methods=theta,ses,fourier_ols mode=rmse_weighted cv_points=12"
```

For prices, the plain average is as good as any weighting. Weights help where the methods differ in
skill, as for volume and the size of bars. There, `theta` alone is the simpler choice.

---

## Output Fields

| Field | Description |
|-------|-------------|
| `forecast` | Compact rows with target-bar `time`, `bar_state`, and `value` |
| `current_price` | Latest price of the running bar, where a live forecast starts |
| `last_price`, `last_observation_time` | Close of the last completed bar, and when it closed. Other forecasts start there. Next to `current_price`, only `standard` and `full` show `last_price` |
| `history_bars_used` | Bars that the forecast learned from |
| `return`, `lower_return`, `upper_return` | With `quantity=return`: log return of each bar and its range. That of the running bar includes its move so far. `price` and its range show where that leads |
| `lower_price`, `upper_price` | [Range](UNCERTAINTY.md) of the price at the close of each bar |
| `interval_method` | Where the range comes from: `recent_volatility`, or `method` for the method's own |
| `ensemble` | The `methods` whose average the forecast is, or their `weights` if some count more than others |
| `forecast_vs_last_price` | `horizon_delta_pct` is the change from the start of the forecast until the last bar in percent. `direction` is `bullish` or `bearish` only if the range confirms it, otherwise `neutral` or a `point_estimate_direction` with the reason for the doubt |
| `trust_level`, `trust_blockers` | Shown if something speaks against using the forecast: too little history, old data, a closed market, or no range |
| `params_used`, `data_window` | Settings of the method and history window, with `--detail standard` |

---

## Quick Reference

| Task | Command |
|------|---------|
| List methods | `mtdata-cli forecast_list_methods` |
| List library models | `mtdata-cli forecast_list_library_models native` |
| Basic forecast | `mtdata-cli forecast_generate EURUSD --method theta --horizon 12` |
| With a 95% range | `mtdata-cli forecast_generate EURUSD --horizon 12 --ci-alpha 0.05` |
| Volume | `mtdata-cli forecast_generate EURUSD --method chronos3 --target-spec column=tick_volume` |
| JSON output | `mtdata-cli forecast_generate EURUSD --method theta --json` |

---

## See Also

- [../FORECAST.md](../FORECAST.md) — Overview
- [../DENOISING.md](../DENOISING.md) — Preprocessing
- [VOLATILITY.md](VOLATILITY.md) — Volatility forecasting
- [UNCERTAINTY.md](UNCERTAINTY.md) — The range around a forecast
