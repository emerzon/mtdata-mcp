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
| **Horizon** | How far ahead (in bars), counted from the open of the current forming bar unless you pass `--as-of` or a historical range. On session-limited equities, closed-session hours do not count. |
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
- NeuralForecast methods (`nhits`, `tft`, `patchtst`, `nbeatsx`) need a manual `neuralforecast` + `torch` setup. On Windows Python 3.14 they do not resolve because `ray` (a NeuralForecast dependency) has no Windows cp314 wheels.
- Always trust `forecast_list_methods --json` over static docs for what runs locally.
- The unfiltered default searches the full catalog but returns the first 20
  methods. Follow `pagination.next_offset`, or pass `--limit 100`, to retrieve
  the remaining rows. Use `--profile quickstart` for the small native baseline
  set.

[Which method should I use?](forecast/METHODS.md#which-method-should-i-use) compares them, with all
settings and dependencies.

| Category | Models | When to Use |
|----------|--------|-------------|
| **Ensemble** | `ensemble` | The default: average of three simple methods |
| **Classical** | `theta`, `naive`, `drift`, `ses`, `holt`, `arima` | Fast and simple, one idea each |
| **Seasonal** | `seasonal_naive`, `ets`, `holt_winters_add`, `holt_winters_mul`, `sarima`, `fourier_ols` | Volume and other data that repeat every day |
| **Statistical** | `sf_autoarima`, `sf_autoets`, `sf_autotheta` | Models that choose their own settings |
| **ML-Based** | `mlf_lightgbm`, `mlf_rf` | Forecasts with extra features |
| **Neural** | `nhits`, `tft`, `patchtst`, `nbeatsx` | Deep learning, long horizons; manual `neuralforecast` install required |
| **Foundation** | `chronos3`, `timestral`, `chronos2`, `chronos_bolt`, `timesfm`, `timesfm3` | Volume and the size of bars, without training; optional deps and a download |
| **Simulation** | `mc_gbm`, `hmm_mc` | Ranges under your own assumptions, calm and wild phases |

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

Extended broker equity sessions use weekday-specific observed clock slots with
a standard 24/5 weekend boundary. Friday closing slots and Sunday reopening
are retained; partial history edge dates do not establish recurring closures.
Cash-exchange holidays and early closes apply only to regular equity schedules.
Extended-session broker holidays are unknown, so their projected calendar is
an estimate and the horizon note identifies that limitation.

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

**Theta** — Smoothed level plus half of the trend. Knows daily patterns, so it is good for volume.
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

### Simulated Paths

`hmm_mc` simulates 10,000 paths that switch between calm and wild market phases. The
forecast is the last price. The range and the phase that the market is in now are the news.

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method hmm_mc
```

For the chance that a price level is reached, use the [barrier tools](BARRIER_FUNCTIONS.md).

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
their reference and report `analysis_time_window`; they never mix in a live tick.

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
has to estimate it, and `forecast_list_methods --supports-ci true` shows which ones can.

### Technical Indicators

Use an audited feature-consuming method and pass indicators as one compact
string. Observed indicators are lagged by one bar; horizons longer than one bar
must state how their future values are supplied:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 \
  --method mlf_lightgbm \
  --features '{"indicators":"rsi(14),roc(12)","observed_future_policy":"carry_forward"}'
```

Use `forecast_list_methods --detail full` and require both
`supports_historical_exog` and `supports_future_exog`. Backtests reject an
entire feature-bearing run when any selected method lacks either capability;
run univariate controls separately without `--features`.

### Denoising

Smooth data before forecasting:
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta --denoise '{"method":"ema","params":{"alpha":0.2}}'
```

See [DENOISING.md](DENOISING.md) for available filters.

---

## Submodule Documentation

- **[BACKTESTING.md](forecast/BACKTESTING.md)** — Test a forecast method on past prices
- **[TUNING.md](forecast/TUNING.md)** — Find better settings for a forecast method
- **[FORECAST_GENERATE.md](forecast/FORECAST_GENERATE.md)** — Detailed `forecast_generate` reference
- **[VOLATILITY.md](forecast/VOLATILITY.md)** — Volatility forecasting methods
- **[REGIMES.md](forecast/REGIMES.md)** — Regime and change-point detection
- **[UNCERTAINTY.md](forecast/UNCERTAINTY.md)** — The range around a forecast
- **[PATTERN_SEARCH.md](forecast/PATTERN_SEARCH.md)** — Pattern detection and analog search

## Better settings

Many methods have settings, such as the number of bars after which a pattern repeats.
`forecast_tune_optuna` tries up to 20 of them for each method at past moments, and then
checks the best ones against the default settings at later moments:

```bash
mtdata-cli forecast_tune_optuna EURUSD
```

The usual answer is to keep the default settings, because settings that look good in a
search are rarely better afterwards. `forecast_optimize_hints` runs the same search on
several timeframes.

See **[Find better settings for a forecast method](forecast/TUNING.md)** for how to read the
answer, and for the methods that gain most from a search.

---

## Background Training & Model Store

Heavyweight methods (neural / foundation models, large `mlforecast` runs) can take minutes to fit. mtdata exposes a small task-and-cache layer so those fits happen once and are reused.

```bash
# One-shot commands wait for training and return the stored model_id.
mtdata-cli forecast_train EURUSD --timeframe H1 --method mlf_rf --horizon 24

# Start a long-lived CLI session to submit background tasks.
mtdata-cli shell

# Then submit and observe the task from that shell.
forecast_train EURUSD --timeframe H1 --method nhits --horizon 24
# Pin a reproducible historical anchor (or use --start/--end for a range).
forecast_train EURUSD --timeframe H1 --method nhits --horizon 24 --as-of "2026-01-15T12:00:00Z" --lookback 500
forecast_task_status <task_id> --json
forecast_task_wait <task_id> --timeout-seconds 120 --json
forecast_task_list --json

# Cancel if needed.
forecast_task_cancel <task_id>
forecast_task_cancel_all --dry-run false  # pending and running tasks
```

One-shot `mtdata-cli forecast_train ...` commands and stdin shell batches wait
for a terminal task state and return the stored `model_id`; this keeps the
in-process worker alive without bypassing the task runtime. Interactive shell,
MCP, and Web API calls remain background submissions by default.
`mtdata-cli forecast_generate ... --async-mode true` requires one of those
persistent processes. A `forecast_task_wait` deadline returns
`success: false`, `status: "timeout"`, and preserves the live task state in
`task_status` so automation does not treat an unfinished model as usable.
Failed and cancelled terminal tasks also make `forecast_task_wait` unsuccessful,
with `forecast_training_failed` or `forecast_training_cancelled` as the stable
error code. Successfully completed tasks always report terminal progress `1.0`.
`--as-of` cannot be combined with `--start`/`--end`. The submitted window is
returned as `training_window` and stored with the completed model alongside the
observed training context.

Once training completes, the model is persisted under a key derived from method,
symbol, timeframe, horizon, seasonality, exogenous-input shape, preprocessing, and
training parameters. The observed history start/end are freshness metadata, not
part of that identity. Live `forecast_generate` calls reuse the latest matching
artifact for at most one resolved seasonal cycle only when the method can refresh
its fitted history from the newly supplied bars (currently MLForecast adapters).
They report `model_staleness_bars`; methods without safe live
history refresh retrain instead of forecasting from a stale cutoff. Historical
`as_of` calls always require the artifact's exact training anchor to prevent
look-ahead reuse.

Training and generation share the same supported horizon range of 1–500 bars.
`forecast_models_list` keeps the training cutoff, horizon, and expiration in its
default rows so you can review freshness before choosing a model. A compatible
cache artifact can still be old; creation time and training cutoff are distinct.
`forecast_models_list --detail full` exposes the stored
`compatibility_fingerprint`, a `request_compatibility_status`, and a replayable
`reuse_request` containing the model ID and `model_cache: require_existing`.
Legacy artifacts without identity metadata report `unknown`; artifacts whose
request is no longer valid report `unusable`. Store-file format health is reported
separately as `store_compatibility_status`. If a supplied model ID differs from
the requested horizon, timeframe, target, preprocessing, exogenous-input shape,
or training parameters, `forecast_generate` returns
`forecast_model_incompatible` with per-dimension stored and requested values.

Default pickle-based model artifacts use a versioned envelope that records the
Python, mtdata, and observed scientific-library versions. Compatibility is
checked before unpickling. Legacy or runtime-mismatched artifacts are rejected
and retrained through the normal cache-miss path; custom method-owned artifact
formats remain responsible for their own compatibility checks.

```bash
mtdata-cli forecast_models_list --json
mtdata-cli forecast_models_list --limit 50 --json  # Larger explicit page
mtdata-cli forecast_models_delete "nhits/EURUSD_H1/abc123"  # preview only
mtdata-cli forecast_models_delete "nhits/EURUSD_H1/abc123" --dry-run false --confirm-model-id "nhits/EURUSD_H1/abc123"
mtdata-cli forecast_models_cleanup --older-than-days 2 --json   # preview only
```

Single-model deletion is also preview-first. The default command reports the
method, symbol/timeframe data scope, creation and last-use times, age, and disk
size without changing the store. Permanent deletion requires both
`--dry-run false` and the same complete ID in `--confirm-model-id`; a missing or
mismatched confirmation fails without mutation. Confirmed deletion removes the
artifact permanently, so it cannot be recovered from the model store.

Models that nobody has used for a week expire, and the store removes them by
itself once a day. To free space earlier, use `forecast_models_cleanup
--older-than-days 2`. It shows what would go; add `--dry-run false` to delete
the same models, up to 500 at once.

The compact listing defaults to ten models and returns reusable model IDs plus
pagination when another page exists. Incompatibility status and its reason are
retained only for affected rows. Use `--detail full` for method counts, dates,
sizes, and store diagnostics, or increase `--limit` when browsing a larger store.
Concrete library aliases such as `sf_naive` and `skt_naive` remain the public
method identity in tasks, model IDs, listings, and cleanup. Use `--method` for
that exact identity or `--adapter statsforecast` / `--adapter sktime` for an
explicit family-wide view.

Configuration (see [ENV_VARS.md](ENV_VARS.md#async-training--model-store)):

- `MTDATA_TRAIN_WORKERS` — trainings that each program runs at the same time (default `4`).
- `MTDATA_HEAVY_LIMIT` — the same for methods of the category heavy (default `1`).
- `MTDATA_FORECAST_JOBS_DB` — list of training jobs that all programs share (default `~/.mtdata/forecast/jobs.sqlite`).
- `MTDATA_TRAIN_TIMEOUT_*_SECONDS` — longest training for `FAST`, `MODERATE` and `HEAVY` methods.
- `MTDATA_FORECAST_TASK_TTL_SECONDS` — how long the list keeps jobs that have ended (default `86400`, or 24 hours).
- `MTDATA_MODEL_STORE` — root directory for cached models (default `~/.mtdata/models`).
- `MTDATA_MODEL_TTL_DAYS` — cache idle expiry in days since last use (default `7`); this is not a maximum model age.

With `async_mode=true`, `forecast_generate` trains the model in the background
and returns a `task_id` at once. `forecast_task_wait` then returns the forecast
as `forecast_answer`. Without it, a forecast uses a stored model if one fits,
and otherwise trains one for itself without storing it, because most trainings
take less than half a second. `model_cache=reuse` stores what it trains, which
pays for settings that take seconds. `model_cache=ephemeral` ignores the store,
and `model_cache=require_existing` never trains.

Unexpected exceptions in an isolated forecast child are logged at `ERROR` with
a bounded child traceback and captured stdout/stderr tails. These diagnostics
are kept in server logs rather than returned to API callers, because they can
contain local paths or dependency details.

Heavy background workers return a bounded exception type and message in task
payloads. Python tracebacks and captured stderr/fault output stay in operator
logs, where local paths and dependency internals do not leak into compact API or
CLI responses. Signal exits are translated to names on POSIX and native status
codes on Windows. `SIGKILL` can indicate an OOM kill or an explicit forced
termination, so system/container logs remain the authoritative way to
distinguish those causes.

---

## Quick Reference

| Task | Command |
|------|---------|
| List methods | `mtdata-cli forecast_list_methods` |
| Basic forecast | `mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta` |
| Foundation method | `mtdata-cli forecast_generate EURUSD --method chronos3 --target-spec column=tick_volume --horizon 24` |
| Simulated paths with a 95% range | `mtdata-cli forecast_generate EURUSD --method hmm_mc --ci-alpha 0.05` |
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
