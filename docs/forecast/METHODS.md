# Forecast methods reference

**Audience:** Operator

Catalog of `--method` keys for `forecast_generate` (and related tune/backtest tools): categories, libraries, default `--params`, and dependencies.

Plain-language method families: [Theta](../GLOSSARY.md#theta-method) · [ARIMA](../GLOSSARY.md#arima-autoregressive-integrated-moving-average) · [ETS](../GLOSSARY.md#ets-error-trend-seasonality) · [Monte Carlo / GBM](../GLOSSARY.md#monte-carlo-simulation) · [Foundation models](../GLOSSARY.md#chronos--foundation-models) · [Ensemble](../GLOSSARY.md#ensemble-forecast).

> **Your install is the source of truth.** Optional extras change what is available:
> ```bash
> mtdata-cli forecast_list_methods --json
> mtdata-cli forecast_list_methods --library statsforecast --json
> ```
> The catalog includes unavailable methods by default and marks them with
> `available=false` plus the missing requirement. Pass
> `--show-unavailable false` for installed methods only. The default page is
> 20 methods; use `--limit 100` when you need the complete catalog.
> Defaults below match the code; `"auto"` parameters are estimated from data unless you override them.

**Related:** [Forecasting concepts](../FORECAST.md) · [Parameter optimization](../FORECAST.md#parameter-optimization) · [forecast_generate](FORECAST_GENERATE.md) · [Glossary](../GLOSSARY.md)

---

## Method keys at a glance

```
Baselines/classical : naive, drift, seasonal_naive, theta, fourier_ols
Exp. smoothing/ARIMA: ses, holt, holt_winters_add, holt_winters_mul, ets, arima, sarima
Monte Carlo         : mc_gbm, hmm_mc
Analog / ensemble   : analog, ensemble
Machine learning    : mlforecast, mlf_rf, mlf_lightgbm
Foundation (pretr.) : chronos2, chronos_bolt, timesfm, timesfm3
Neural              : nhits, nbeatsx, tft, patchtst
StatsForecast       : statsforecast + sf_* family (sf_autoarima, sf_autoets, sf_theta, …)
Sktime              : sktime + skt_theta, skt_naive, skt_autoets
```

The `sf_*` and `skt_*` families are convenience aliases that pin a specific model within the StatsForecast / sktime libraries (e.g. `sf_ets` → AutoETS). Browse them with `forecast_list_methods --library statsforecast`.

---

## Categories, libraries & dependencies

| Category | Methods | Library | Optional dependency |
|----------|---------|---------|---------------------|
| Baseline / classical | `naive`, `drift`, `seasonal_naive`, `theta`, `fourier_ols` | native | none (core stack) |
| Exp. smoothing / ARIMA | `ses`, `holt`, `holt_winters_add`, `holt_winters_mul`, `ets`, `arima`, `sarima` | native | `statsmodels` |
| Monte Carlo | `mc_gbm`, `hmm_mc` | native | none (core stack) |
| Analog | `analog` | native | none (scipy/numpy/pandas) |
| Ensemble | `ensemble` | native | none |
| Machine learning | `mlforecast`, `mlf_rf`, `mlf_lightgbm` | mlforecast | `mlforecast` + `scikit-learn` / `lightgbm` |
| Foundation | `chronos2`, `chronos_bolt`, `timesfm`, `timesfm3` | pretrained | `chronos` / `timesfm` (+ `torch`) |
| Neural | `nhits`, `nbeatsx`, `tft`, `patchtst` | neuralforecast | `neuralforecast` (+ `torch`) |
| StatsForecast | `statsforecast`, `sf_*` | statsforecast | `statsforecast` |
| Sktime | `sktime`, `skt_*` | sktime | `sktime` |

`native` methods ship with the lean core install. Everything else follows the dependency groups in [SETUP.md](../SETUP.md) / [README](../../README.md#quick-start). Use `forecast_list_library_models --library <name>` to enumerate the concrete models within a library-backed method.

---

## How much history a forecast learns from

Without `--lookback`, a forecast learns from the latest **1,000 bars**. There are three
exceptions:

- Weekly and monthly charts use five years, because 1,000 of their bars would be decades.
- Methods with a season use at least three seasons, which matters below M5.
- `analog` searches the latest 5,000 bars and a little more.

A shorter history mostly teaches a method noise. We forecast 12 bars ahead at past points
of 15 markets, from M15 to D1, and compared the errors with those of assuming that the
price stays where it is (median, `-0.1%` means slightly smaller errors):

| Method | 100 bars | 300 bars | 1,000 bars |
|--------|----------|----------|------------|
| `drift` | +5.0% | +2.2% | +0.4% |
| `holt` | +3.5% | +0.7% | +0.2% |
| `theta` | +2.5% | +2.8% | +0.2% |
| `arima` | +1.0% | +0.1% | -0.1% |
| `fourier_ols` | +0.4% | +0.5% | 0.0% |
| `ses` | -0.1% | 0.0% | 0.0% |
| `mlf_rf` | +13% | +10% | +4% |
| `mlf_lightgbm` | +27% | +32% | +20% |

More history stops most methods from being worse than the last price. It does not make
them better than it, so [test a method](BACKTESTING.md) before you rely on it.

---

## Baseline & classical (`native`)

Fast, dependency-free references and solid intraday baselines.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `naive` | — | Last value carried forward |
| `drift` | — | Last value plus average drift |
| `seasonal_naive` | requires `seasonality` | Repeats the last seasonal cycle |
| `theta` | — (no user-settable method parameters) | Robust, fast general-purpose baseline; fitted alpha is reported in `params_used` |
| `fourier_ols` | `terms=1`, `trend=false`, `seasonality` by timeframe | Repeating seasonal waves, and a straight trend if you ask for it, continued from the last value. The waves need at least two full cycles of history |

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta
mtdata-cli forecast_generate EURUSD --method fourier_ols --params "terms=2,trend=true"
```

---

## Exponential smoothing & ARIMA (`statsmodels`)

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `ses` | `alpha=auto` | Weighted average of past prices, usually close to the last one |
| `holt` | `damped=true`; `alpha`,`beta`=auto | Continues the recent trend, which fades out |
| `holt_winters_add` | `damped=true`; `alpha`,`beta`,`gamma`=auto; `seasonality` by timeframe | `holt` plus a repeating pattern of constant size. Needs two full seasons |
| `holt_winters_mul` | the same | The pattern grows with the price |
| `ets` | `trend=auto`, `seasonal=auto`, `damped=true`; `alpha`,`beta`,`gamma`=auto | Uses a trend and a season only if the history shows them |
| `arima` | `(p,d,q)=(1,1,1)`; `trend=n`, or `c` if nothing is differenced | Non-seasonal ARIMA |
| `sarima` | `(p,d,q)=(1,1,1)`, seasonal order `(0,1,1,m)`; `m` is `seasonality` | Seasonal ARIMA. A season of more than 24 bars takes minutes, so below H1 and on W1 you have to choose one |

Weights that you give are kept, and the others are estimated. A trend fades out unless you
set `damped=false`: prices rarely keep one up, and trends without an end made the errors of
`holt` several percent larger in our tests.

```bash
mtdata-cli forecast_generate EURUSD --method ets --params "trend=add,seasonal=none"
mtdata-cli forecast_generate EURUSD --timeframe M15 --method sarima --params "seasonality=4"
```

---

## Monte Carlo simulation (`native`)

Simulation methods return distributional forecasts (paths + intervals), which pair naturally with the barrier tools.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `mc_gbm` | `n_sims=500`, `seed=42`, `mu=auto`, `sigma=auto`, `ci_alpha=0.05` | Geometric Brownian motion paths |
| `hmm_mc` | `n_states=2`, `n_sims=500`, `seed=42`, `ci_alpha=0.05` | Hidden-Markov regime-switched simulation |

```bash
mtdata-cli forecast_generate EURUSD --method mc_gbm --params "n_sims=2000,seed=7"
```

Set `seed` explicitly for reproducible simulation runs.

Empirical intervals require at least `max(5, ceil(2 / ci_alpha))` simulated
paths: 40 for a 95% interval. A smaller run still returns the point forecast,
with `ci_status=unavailable` and sample support in the uncertainty metadata.
This policy gives each tail at least one effective observation; it does not
establish forecast coverage or model accuracy. Increase `n_sims` to recover
simulation intervals.

---

## Analog & ensemble (`native`)

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `analog` | `window_size=64`, `search_depth=5000`, `top_k=20`, `metric=euclidean`, `min_separation=window_size/4`, `ci_alpha=0.05` | Nearest-neighbour analogs from history |
| `ensemble` | combines multiple methods | Blends member forecasts |

```bash
mtdata-cli forecast_generate EURUSD --method analog --params "window_size=96,top_k=30"
```

Analog intervals use the same empirical-tail policy, based on weighted
effective paths at the least-supported forecast step. The default `top_k=20`
therefore returns a point forecast without a nominal 95% interval. For those
intervals, increase `top_k` above 40 and provide enough history/search depth to
retain at least 40 effective paths; unequal weights may require more matches.
The response explains the actual and required counts in `ci_sample_support`
(compact output: `uncertainty.sample_support`). These counts do not establish
that historical matches are independent or that the interval is calibrated.
For intervals calibrated on forecast errors, use `forecast_conformal_intervals`
with sufficient calibration history. Explicit `min_effective_paths` remains
an optional gate on the whole analog ensemble, including the point forecast.

---

## Machine learning (`mlforecast`)

Gradient-boosted / tree models over lagged features. All MLForecast methods default their lags to `1..min(30, seasonality or 24)` when `lags` is omitted.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `mlforecast` | `model` (required), `lags=auto` | Generic MLForecast wrapper; pick the underlying model |
| `mlf_rf` | `n_estimators=200`, `max_depth=None`, `lags=auto` | Random-forest regressor |
| `mlf_lightgbm` | `n_estimators=200`, `learning_rate=0.05`, `num_leaves=31`, `max_depth=-1`, `lags=auto` | LightGBM regressor |

```bash
mtdata-cli forecast_generate EURUSD --method mlf_lightgbm --params "n_estimators=400,learning_rate=0.03"
```

---

## Foundation models (`pretrained`)

Zero-shot pretrained forecasters. These download model weights on first use and benefit from a GPU (see [ENV_VARS.md § Forecasting & GPU](../ENV_VARS.md#forecasting--gpu)). Heavyweight fits are best run through the [async training / model store](../FORECAST.md#background-training--model-store).

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `chronos2` | `model_name=amazon/chronos-2` | Amazon Chronos-2 |
| `chronos_bolt` | `model_name=amazon/chronos-bolt-base` | Faster Chronos-Bolt |
| `timesfm` | model defaults | Google TimesFM 2.5 (Apache-2.0 weights). Install via `pip install -e ".[forecast-timesfm]"` |
| `timesfm3` | `model_name=google/timesfm-3.0-pytorch` | Google TimesFM 3.0. Same extra as `timesfm`. **Weights are non-commercial / non-production**; use `timesfm` when that restriction matters. |

```bash
mtdata-cli forecast_generate EURUSD --library pretrained --method chronos2 --horizon 24
mtdata-cli forecast_generate EURUSD --library pretrained --method timesfm3 --horizon 24
```

---

## Neural (`neuralforecast`)

Deep models via NeuralForecast. Not installed by `requirements.txt` or any extra today — install manually with `pip install neuralforecast torch` where the dependency stack resolves. On Windows Python 3.14 this currently fails because `ray` has no Windows cp314 wheels.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `nhits` | `input_size=auto`, `max_steps=50`, `batch_size=32`, `seed=42` | N-HiTS |
| `nbeatsx` | `input_size=auto`, `max_steps=50`, `batch_size=32`, `seed=42` | N-BEATSx |
| `tft` | `input_size=auto`, `max_steps=50`, `batch_size=32`, `seed=42` | Temporal Fusion Transformer |
| `patchtst` | `input_size=auto`, `max_steps=50`, `batch_size=32`, `seed=42` | PatchTST |

Neural training seeds Lightning and the model's supported random-seed API and
enables deterministic trainer mode. The effective seed is stored in model
metadata and participates in artifact identity; override `seed` when you want a
separate reproducible training run.

---

## StatsForecast & sktime families

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `statsforecast` | `model_name=autoarima`, `season_length=auto` | Generic StatsForecast wrapper; pick the model |
| `sf_*` | fixed model per alias (e.g. `sf_autoets`, `sf_theta`, `sf_garch`) | `season_length=auto`: one day, or one year on W1 and MN1 |
| `sktime` | `estimator=ThetaForecaster`, `estimator_params` pass-through | Generic sktime wrapper |
| `skt_theta` / `skt_naive` / `skt_autoets` | fixed estimator per alias | Seasonality injected as `sp` when supported |

`sf_autoarima`, `sf_autoets` and `sf_ets` need minutes for a long season. They leave a
season of more than 24 bars out, unless you ask for it with `season_length`. `sf_autoarima`
compares its candidate models by approximation, which was as accurate in our tests and
about six times faster. Set `approximation=false` for the exact comparison.

```bash
mtdata-cli forecast_generate EURUSD --method sf_autoets --params "season_length=24"
mtdata-cli forecast_list_methods --library statsforecast --limit 100 --json  # full sf_* catalog
```

---

## See Also

- [FORECAST.md](../FORECAST.md) — Concepts, workflow, reproducibility, and libraries
- [FORECAST.md § Parameter Optimization](../FORECAST.md#parameter-optimization) — `forecast_tune_genetic`, `forecast_tune_optuna`, `forecast_optimize_hints`
- [BACKTESTING.md](BACKTESTING.md) — Rolling backtests and metric selection
- [UNCERTAINTY.md](UNCERTAINTY.md) — Confidence and conformal intervals

StatsForecast aliases and library discovery expose the selected installed constructor's parameters, including required values such as SES `alpha`. Missing required parameters fail before fitting. `NaNModel` is excluded because it is a diagnostic placeholder; `SklearnModel` is excluded because it requires a Python estimator object. Use the supported `mlforecast` models for regressor forecasting.
