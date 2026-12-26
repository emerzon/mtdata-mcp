# Forecasting guide

**Audience:** User

Predict **where price might go**, **how wide the range is**, and **how much it might move** — then check the idea on recent history before you act.

A **forecast** here is an estimate for the next few candles (bars), not a promise. The default method is all you need to start. Heavier models and training jobs come later on this page.

Forecasts are **estimates**, not guarantees. Pair point forecasts with uncertainty, barriers, and backtests.

**Dense terms:** [Horizon](GLOSSARY.md#horizon) · [Lookback](GLOSSARY.md#lookback) · [Theta](GLOSSARY.md#theta-method) · [ARIMA](GLOSSARY.md#arima-autoregressive-integrated-moving-average) · [Monte Carlo](GLOSSARY.md#monte-carlo-simulation) · [Foundation models](GLOSSARY.md#chronos--foundation-models) · [Conformal](GLOSSARY.md#conformal-intervals) · [MAE / RMSE](GLOSSARY.md#mae-mean-absolute-error)

**Related:** [Glossary](GLOSSARY.md) · [Methods reference](forecast/METHODS.md) · [Volatility](forecast/VOLATILITY.md) · [Uncertainty](forecast/UNCERTAINTY.md) · [Barriers](BARRIER_FUNCTIONS.md)

---

## Key concepts

| Term | Meaning |
|------|---------|
| **Horizon** | How far ahead (in bars), counted from the open of the current forming bar unless you pass `--as-of` or a historical range. The [barrier tools](BARRIER_FUNCTIONS.md) and [trade ideas](TRADE_IDEAS.md) count whole bars from now on instead. On session-limited equities, closed-session hours do not count. |
| **Lookback** | How much history the model sees. More can help, but costs time. |
| **Quantity** | Often price, returns, or other targets depending on method and flags. |

**Confidence vs reality**

1. Read the [range](forecast/UNCERTAINTY.md), not only the midline
2. Validate with [backtests](forecast/BACKTESTING.md) before trading ideas
3. Size risk from **volatility**, not a single point forecast

---

## Price forecasting (`forecast_generate`)

### Basic usage

```bash
# The next 12 hours, each with a range that holds in nine out of ten cases
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12

# Structured output for scripts / agents
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --json
```

The prices in the answer will hardly differ from the last one. That is no mistake: in our tests on
15 markets, no method forecast prices reliably better than repeating the last price. What helps you
is the [range](forecast/UNCERTAINTY.md) around them.

### Choosing a method

```bash
mtdata-cli forecast_list_methods
mtdata-cli forecast_list_methods --json   # source of truth for *your* install
mtdata-cli forecast_list_methods --supports-training true
```

Availability depends on extras you installed:

- Pretrained models such as `chronos3`, `timestral` and `timesfm` need [one more installation](forecast/METHODS.md#which-one-and-what-may-i-use-it-for).
- The neural methods (`nhits`, `tft`, `patchtst`, `nbeatsx`) [do not work at the moment](TROUBLESHOOTING.md#neural-forecast-models-unavailable).
- Always trust `forecast_list_methods --json` over static docs for what runs locally.
- The unfiltered default searches the full catalog but returns the first 20
  methods. Follow `pagination.next_offset`, or pass `--limit 100`, to retrieve
  the remaining rows. Use `--profile quickstart` for the small native baseline
  set.

[Which method should I use?](forecast/METHODS.md#which-method-should-i-use) compares them, with all
settings and dependencies.

| Category | Models | When to Use |
|----------|--------|-------------|
| **Ensemble** | `ensemble` | The default for prices: average of three simple methods |
| **Classical** | `theta`, `naive`, `drift`, `ses`, `holt`, `arima` | Fast and simple, one idea each |
| **Seasonal** | `seasonal_naive`, `ets`, `holt_winters_add`, `holt_winters_mul`, `sarima`, `fourier_ols` | Volume and other data that repeat every day |
| **Statistical** | `sf_autoarima`, `sf_autoets`, `sf_autotheta` | Models that choose their own settings |
| **ML-Based** | `mlf_lightgbm`, `mlf_rf` | Forecasts with extra features |
| **Foundation** | `chronos3`, `timestral`, `chronos2`, `chronos_bolt`, `timesfm`, `timesfm3` | Volume and the size of bars, without training; optional deps and a download |
| **Random walk** | `mc_gbm`, `hmm_mc` | Ranges under your own assumptions, calm and wild phases |

---

## Recommended workflow

Treat forecast tools as **stages**, each answering one question:

| Stage | Question | Tool |
|-------|----------|------|
| 1. Discover | Which methods are available here? | `forecast_list_methods` |
| 2. Forecast | Where may the price end, and how sure is that? | `forecast_generate` |
| 3. Trade levels | What TP/SL levels fit this horizon? | `forecast_barrier_optimize` |
| 4. Probability check | How likely is a specific TP/SL pair? | `forecast_barrier_prob` |
| 5. Validation | Did this method work historically? | `forecast_backtest_run` |
| 6. Tuning | Would other settings have forecast better? | `forecast_tune_optuna` |

Keep `--symbol`, `--timeframe`, `--horizon`, and `--method` aligned across stages unless you are deliberately comparing alternatives.

```bash
mtdata-cli forecast_list_methods
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --direction long
mtdata-cli forecast_backtest_run EURUSD --timeframe H1 --horizon 12 --methods theta
```

### Reproducibility notes

The rows of a forecast are the bars that will really come. They are read off the
last four weeks: a time of the week at which there was a bar has one again. So the
daily pause of an index or of gold is left out, and so are weekends, 25 December,
and 1 January. Stocks of the New York exchanges also skip its holidays and close
early on its half days. Other holidays are unknown, for example those of a stock
that your broker trades around the clock, so its rows can be too early then. With
less than a week of history, only weekends and these two holidays are known.

Defaults vary by method and can change over time. For any result you want to compare later, make the run **self-describing**:

- Save the exact command, including `--symbol`, `--timeframe`, `--horizon`, `--lookback`, `--method`, `--library`, and `--params`.
- Prefer `--json` for stored results so downstream scripts do not depend on text formatting.
- Set important method parameters explicitly instead of relying on implicit defaults.
- Use `forecast_list_methods --json` to confirm which methods are available in the current environment.

Example:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --library native --method arima --lookback 500 --params "p=2 d=1 q=2" --json
```

---

### Classical Models

**Theta** — Smoothed level plus half of the trend. The default for volume and other custom targets.
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta
```

**ARIMA** — Models autocorrelation in the data.
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method arima --params "p=2 d=1 q=2"
```

**ETS** — Exponential smoothing. Uses a trend and a season only if the history shows them.
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 24 --method ets
```

### Foundation Models

Deep learning models that learned from many other series before, so that they need no training.
The newer ones made 40 to 46% smaller errors on volume than repeating the last value. On prices,
none of them was better than the last price.

**Chronos-3** by Amazon is the one to start with, and free for any use.
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 24 --method chronos3 --target-spec column=tick_volume --ci-alpha 0.1
```

*Requires: `pip install -e ".[forecast-foundation]"`*

**Timestral** by Mistral AI is as accurate and starts faster. Its license excludes larger companies
and the people who work for them.
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 24 --method timestral --target-spec column=tick_volume --ci-alpha 0.1
```

*Requires: [an installation from its repository](SETUP.md#timestral)*

**TimesFM** by Google comes in two versions. `timesfm` is TimesFM 2.5 and free for any use.
`timesfm3` may only be used for tests and research.

[Foundation models](forecast/METHODS.md#foundation-models-pretrained) compares all of them, with
their licenses and settings.

The first forecast with one of these models takes a few seconds longer, because the model has to be
loaded. After that, a server keeps the last two models in memory. With a graphics card, each forecast
runs in a process of its own instead, because only the end of that process gives all memory of the
card back. [Forecasting & GPU](ENV_VARS.md#forecasting--gpu) shows how to change this.

Does the answer say `device: cpu` (with `--detail standard`), although you have a graphics card? On
Windows, `pip install torch` installs a PyTorch without support for it. The
[PyTorch website](https://pytorch.org/get-started/locally/) shows the command for a version with CUDA.

### Market Phases

`hmm_mc` tells calm market phases from wild ones, and how likely the market is in each of them now.
The forecast is the last price, with the usual range.

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method hmm_mc
```

[`regime_detect`](forecast/REGIMES.md#since-when) says more about phases: when the present one began, which ones
came before, and whether they last at all. For the chance that a price level is reached, use the
[barrier tools](BARRIER_FUNCTIONS.md).

### Analog Forecasting

Finds the past stretches that moved most like the latest one, and shows what happened next.

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method analog --ci-alpha 0.1
```

`best_matches` in the answer names the dates of the most similar stretches, so that you can
look at them on a chart. See [Analog Forecasting](forecast/PATTERN_SEARCH.md#analog-forecasting).

---

## Model Libraries

mtdata supports multiple forecasting libraries. Use `--library` to select:

| Library | Description | Example Models |
|---------|-------------|----------------|
| `native` | Built-in implementations | theta, naive, mc_gbm, analog |
| `statsforecast` | Nixtla's fast statistical models | AutoARIMA, AutoETS, Theta |
| `sktime` | Scikit-learn style time series | Various forecasters |
| `mlforecast` | ML models with lag features | LightGBM, RandomForest |
| `pretrained` | Foundation models | Chronos-3, Timestral, TimesFM |

**List models in a library:**
```bash
mtdata-cli forecast_list_library_models native
mtdata-cli forecast_list_library_models statsforecast
mtdata-cli forecast_list_library_models sktime
mtdata-cli forecast_list_library_models pretrained
```

The sktime catalog writes a versioned class-name index. Later one-shot
forecasts using an exact catalog name (for example `NaiveForecaster`) reuse
that index instead of importing every module under `sktime.forecasting`.
Registered aliases such as `skt_naive` and exact dotted estimator paths also
resolve directly.

---

## Backtesting

Would a method have been useful in the past? This lets several methods forecast from 50 past
moments and compares them with the simplest forecast, that the price stays where it is:

```bash
mtdata-cli forecast_backtest_run EURUSD --timeframe H1 --horizon 12 --methods "theta holt sf_autoets"
```

The `recommendation` names a method only if it was better than luck explains. The answer also
shows what trading on each method would have earned after your broker's real costs.

See **[Test a forecast method on past prices](forecast/BACKTESTING.md)** for how to read the answer.

Replayable analytics use the same time-window contract as point forecasts.
`forecast_conformal_intervals` and the barrier probability/optimization tools
accept either `--as-of` or a `--start`/`--end` range. Historical runs use the final eligible candle close as
their reference and never mix in a live tick. The barrier tools report the period as `analysis_time_window`.

---

## Adding Features

For a different forecast target, pass `--target-spec column=volume` or, for
example, `--target-spec column=close,transform=log`. These outputs use
`quantity=custom`, with `target_quantity`, `target_units`, and the base column
and transformation in `target`. Each forecast row keeps its time, bar state,
value, and any target-scale bounds. Broker price precision is not applied to
transformed values.

The standard history loader's `volume` alias uses `tick_volume`, a count of
Bid updates rather than lots or shares. The target reports this source and
unit; unattributed input volume remains explicitly unspecified. Custom targets
do not carry a price-currency label.

Custom targets come without a range unless you ask for one with `--ci-alpha`. The method then
has to estimate it. `range_for_custom_targets` in the answer of `forecast_list_methods` says which
ones can, and `--supports-ci true` lists only those.

### Technical Indicators

Some methods can learn from indicators as well. Pass them as one string:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 \
  --method mlf_lightgbm \
  --features '{"indicators":"rsi(14),roc(12)"}'
```

A method sees each indicator one bar late, because the value of a bar is known only when it has closed. For the bars to
forecast nobody knows it, so the latest value stands in for all of them, and a warning says so. If you know that already,
`"observed_future_policy":"carry_forward"` in `--features` switches the warning off.

Indicators need some bars before their first value. If more than a fifth of the history has none, a warning says that a
longer `--lookback` helps.

Use `forecast_list_methods --detail full` and require both
`supports_historical_exog` and `supports_future_exog`. Backtests reject an
entire feature-bearing run when any selected method lacks either capability;
run univariate controls separately without `--features`.

### Denoising

With `--denoise`, a method learns from smoothed prices:
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta --denoise '{"method":"ema","params":{"alpha":0.2}}'
```

The forecast still starts at the real last price, and its range comes from the real moves. Do not expect
better forecasts: on past prices of 15 markets, their errors with `ema`, `kalman` and `savgol` were the same
as without a filter, give or take 2%. With `--quantity return` they were larger 12 bars ahead: by 9 to 26%
with `kalman`, 22 to 54% with `ema`, and 89 to 206% with `savgol`, because smoothed returns look as if the last
move would go on.

See [DENOISING.md](DENOISING.md) for available filters.

---

## Submodule Documentation

- **[BACKTESTING.md](forecast/BACKTESTING.md)** — Test a forecast method on past prices
- **[TUNING.md](forecast/TUNING.md)** — Find better settings for a forecast method
- **[FORECAST_GENERATE.md](forecast/FORECAST_GENERATE.md)** — Detailed `forecast_generate` reference
- **[VOLATILITY.md](forecast/VOLATILITY.md)** — Volatility forecasting methods
- **[REGIMES.md](forecast/REGIMES.md)** — Calm and volatile markets
- **[UNCERTAINTY.md](forecast/UNCERTAINTY.md)** — The range around a forecast
- **[PATTERN_SEARCH.md](forecast/PATTERN_SEARCH.md)** — Pattern detection and analog search

## Better settings

Many methods have settings, such as the number of bars after which a pattern repeats.
`forecast_tune_optuna` tries up to 20 different settings of each method at past moments, and
then checks the best ones against the default settings at later moments:

```bash
mtdata-cli forecast_tune_optuna EURUSD
```

The usual answer is to keep the default settings, because settings that look good in a
search are rarely better afterwards. `forecast_optimize_hints` runs the same search on
several timeframes.

See **[Find better settings for a forecast method](forecast/TUNING.md)** for how to read the
answer, and when a search is worth it.

---

## Background Training & Model Store

Most methods learn from the history in a fraction of a second, each time you ask for a forecast. You
need this section only for settings that take longer, such as a random forest with thousands of trees.
Then you can let the method learn once (*train* it) and use the result, the *model*, several times.

```bash
# Train a model and keep it. This one takes about 4 seconds.
mtdata-cli forecast_train EURUSD --timeframe H1 --method mlf_rf --horizon 24 --params "n_estimators=2000"

# Forecast with it: same method, symbol, timeframe, horizon and settings.
mtdata-cli forecast_generate EURUSD --timeframe H1 --method mlf_rf --horizon 24 --params "n_estimators=2000"

# Which models are there, and how long are they good for?
mtdata-cli forecast_models_list
```

You can also do the first two steps at once: `forecast_generate --model-cache reuse` stores the model
that it trains. When a forecast comes from a stored model, `model_info` in its answer names the model
and says until when it was trained.

### How long is a model good for?

A forecast has to start from the latest price, and most models only know the prices that they learned
from. They are good until the next bar closes. After that, `forecast_generate` trains a new one.

The models of `mlf_rf`, `mlf_lightgbm` and `mlforecast` can go on with newer bars, for up to a day of
bars, or a week of daily ones. With `--detail standard`, `model_staleness_bars` in the answer counts the
bars that came after the training. `usable_until` in `forecast_models_list` says when it is over.

### In the background

In a program that stays open, such as an AI assistant, the Web API or the shell of `mtdata-cli`, you
need not wait for a training:

```bash
mtdata-cli shell

# Answers at once with a task_id, trains in the background, and then computes the forecast.
forecast_generate EURUSD --method mlf_rf --params "n_estimators=2000" --async-mode true
forecast_task_wait <task_id> --timeout-seconds 120

# The same without a forecast.
forecast_train EURUSD --method mlf_rf --params "n_estimators=2000"

forecast_task_list
forecast_task_cancel <task_id>
forecast_task_cancel_all --dry-run false   # all that wait or run
```

`forecast_task_wait` returns the forecast as `forecast_answer`. If it says `status: timeout`, the
training still runs, so wait again. In the shell, `Ctrl+C` stops the waiting, not the training.

A training ends with the program that started it. Single commands and shell batches therefore wait
until it has finished.

### Clean up

Models that nobody has used for a week expire, and the store removes them by itself once a day. To
free space earlier, look first and then delete:

```bash
mtdata-cli forecast_models_cleanup --older-than-days 2                    # shows what would go
mtdata-cli forecast_models_cleanup --older-than-days 2 --dry-run false    # deletes it

# A single model. Repeat its ID to confirm, because it cannot be restored.
mtdata-cli forecast_models_delete "mlf_rf/EURUSD_H1/fd0fa7cf1a3d4074"
mtdata-cli forecast_models_delete "mlf_rf/EURUSD_H1/fd0fa7cf1a3d4074" --dry-run false --confirm-model-id "mlf_rf/EURUSD_H1/fd0fa7cf1a3d4074"
```

### Deeper detail

**What belongs to a model.** Method, symbol, timeframe, horizon, lookback and all other settings,
including features and target. If you ask for a certain model with `--model-id` and a setting differs,
the answer names it. `forecast_models_list --detail full` shows the request that fits, as
`reuse_request`. A model that was trained with `--as-of`, or with `--start` and `--end`, belongs to
exactly these bars, so a test in the past never uses a model that knows later prices.

**After an update** of mtdata, Python or a library, older models are not used any more, because defaults
may have changed. `forecast_models_list` then shows the reason as `problem`, and `forecast_generate` trains
a new model.

**Methods of a library** such as `sf_naive` keep their own name in tasks, models and lists. Use
`--adapter statsforecast` or `--adapter sktime` to see all methods of a library.

**If a training fails,** or a forecast that runs in a process of its own, the answer says why in one
sentence. The complete error is in the log of the server, because it can contain local paths.

**Keep the folder to yourself.** A model file can run code when it is loaded. Leave
`MTDATA_MODEL_STORE` in a folder that only you can write to, and don't copy models of others into it.

[ENV_VARS.md](ENV_VARS.md#async-training--model-store) lists the settings: the folder, how long models
are kept, how many trainings run at the same time, and how long each may take.

---

## Quick Reference

| Task | Command |
|------|---------|
| List methods | `mtdata-cli forecast_list_methods` |
| Basic forecast | `mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta` |
| Foundation method | `mtdata-cli forecast_generate EURUSD --method chronos3 --target-spec column=tick_volume --horizon 24` |
| Is the market calm or volatile now? | `mtdata-cli regime_detect EURUSD` |
| Backtest | `mtdata-cli forecast_backtest_run EURUSD --methods "theta analog"` |
| Test and correct the range | `mtdata-cli forecast_conformal_intervals EURUSD --method theta --horizon 12` |
| Better settings | `mtdata-cli forecast_tune_optuna EURUSD --methods fourier_ols` |
| Compare timeframes and methods | `mtdata-cli forecast_optimize_hints EURUSD` |

---

## See Also

- [CLI.md](CLI.md) — Full command reference
- [GLOSSARY.md](GLOSSARY.md) — Term definitions
- [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — Barrier optimization
- [TEMPORAL.md](TEMPORAL.md) — Seasonal analysis
- [OPTIONS_QUANTLIB.md](OPTIONS_QUANTLIB.md) — QuantLib pricing tools
