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
> Defaults below match the code; parameters marked `auto` are found from the data unless you set them.

**Related:** [Forecasting concepts](../FORECAST.md) · [Find better settings](TUNING.md) · [forecast_generate](FORECAST_GENERATE.md) · [Glossary](../GLOSSARY.md)

---

## Which method should I use?

**For prices, keep the default,** `ensemble`. It is the average of `naive`, `theta` and
`fourier_ols`. Prices rarely repeat a pattern, and without one, `fourier_ols` repeats the last price
like `naive`. So the default is mostly the last price plus a third of the small move that `theta`
expects. We tested the methods below on 15 markets, and none of them forecast prices
reliably better than repeating the last one. So a complicated model gives you no better price,
only a longer wait. What you can rely on is the [range](UNCERTAINTY.md) around the forecast.

**For volume, methods do help,** because busy and quiet hours come back every day. Without
`--method`, volume and other custom targets are forecast by `theta`. It made 12% smaller errors than
repeating the last value on M5, 25% on M15, 43% on H1, 48% on H4 and 11% on D1. The pretrained models
`chronos3` and `timestral` save more, but need [one more installation](#foundation-models-pretrained)
and a download:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --target-spec column=tick_volume
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method chronos3 --target-spec column=tick_volume
```

**For how much prices will move,** use [`forecast_volatility_estimate`](VOLATILITY.md).

**For a question of your own,** try `analog` (what followed similar moves in the past?),
`hmm_mc` (is the market calm or wild now?) or `mc_gbm` (what if prices trend like this?).

---

## Method keys at a glance

```
Baselines/classical : naive, drift, seasonal_naive, theta, fourier_ols
Exp. smoothing/ARIMA: ses, holt, holt_winters_add, holt_winters_mul, ets, arima, sarima
Monte Carlo         : mc_gbm, hmm_mc
Analog / ensemble   : analog, ensemble
Machine learning    : mlforecast, mlf_rf, mlf_lightgbm
Foundation (pretr.) : chronos3, timestral, chronos2, chronos_bolt, timesfm, timesfm3
Neural              : nhits, nbeatsx, tft, patchtst (not available at the moment)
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
| Foundation | `chronos3`, `timestral`, `chronos2`, `chronos_bolt`, `timesfm`, `timesfm3` | pretrained | `chronos-forecasting` / `timestral` / `timesfm` (+ `torch`) |
| Neural | `nhits`, `nbeatsx`, `tft`, `patchtst` | neuralforecast | [not available at the moment](#neural-neuralforecast) |
| StatsForecast | `statsforecast`, `sf_*` | statsforecast | `statsforecast` |
| Sktime | `sktime`, `skt_*` | sktime | `sktime` |

`native` methods ship with the lean core install. Everything else follows the dependency groups in [SETUP.md](../SETUP.md) / [README](../../README.md#quick-start). Use `forecast_list_library_models --library <name>` to enumerate the concrete models within a library-backed method.

---

## How much history a forecast learns from

Without `--lookback` or `--start`, a forecast learns from the latest **1,000 bars**. There are
five exceptions:

- Weekly charts use five years, because 1,000 of their bars would be decades. Monthly charts use 100
  bars, about eight years. `theta` and `fourier_ols` ask for 300 bars on both charts, and so does the
  default method `ensemble`, which uses them. If your broker has fewer, they take what there is.
- `analog` searches the latest 5,000 bars, and 3,652 on daily charts. That is ten years of crypto and 14
  years of markets that rest on weekends. On weekly charts it uses ten years, and on monthly ones 300 bars.
- [Foundation models](#foundation-models-pretrained) see the latest 4,000 bars, but not more than
  five years, because they recognize the pattern of a whole week. On volume, that made the errors
  of `chronos3` and `timestral` 4 to 6% smaller 48 bars ahead, and 0 to 3% smaller 12 bars ahead.
- If you ask for a season with `seasonality` or `season_length`, or if a method always repeats one,
  there are at least three of them, which matters below M5.
- An `ensemble` loads what its methods need, and each of them learns from as much as it does alone.

The [range](UNCERTAINTY.md#where-the-range-comes-from) around the forecast looks at four weeks of
bars or more (two on M1), whatever the method learns from.

A shorter history mostly teaches a method noise. We forecast 12 bars ahead at past points
of 15 markets, from M15 to D1, and compared the errors with those of assuming that the
price stays where it is (median, `+0.2%` means slightly larger errors):

| Method | 100 bars | 300 bars | 1,000 bars |
|--------|----------|----------|------------|
| `ensemble` | +0.2% | +0.3% | +0.2% |
| `fourier_ols` | 0.0% | 0.0% | 0.0% |
| `ses`, `ets` | +0.2% | 0.0% | 0.0% |
| `arima` | +0.3% | +0.4% | 0.0% |
| `holt` | +1.5% | -0.1% | +0.1% |
| `theta` | +1.2% | +1.2% | +0.7% |
| `drift` | +4.6% | +2.3% | +1.7% |
| `mlf_rf` | +4.9% | +3.7% | +1.8% |
| `mlf_lightgbm` | +4.4% | +4.9% | +1.9% |

More history stops methods from being worse than the last price. It does not make
them better than it, so [test a method](BACKTESTING.md) before you rely on it.

## When a method uses a season

A season is a pattern that repeats, such as busy afternoons and quiet nights.

**Volume and the size of bars** know the hour with every method. What is usual at each hour is taken out
of the history first, and put back into the forecast. So the forecast rises towards the busy hours, also
in markets with pauses and short days. Daily charts use the weekday instead. `--detail standard` shows
this as `time_of_day: true` or `weekday: true` in `params_used`. It happens only if the history shows that
the hours differ, and not for values that are often zero, such as the spread of many currencies.
[Foundation models](#foundation-models-pretrained) find the pattern themselves, and `seasonal_naive`
repeats the last day as it was.

**Prices** nearly never repeat a pattern: with one that was always on, `theta` made 5% larger errors. So
methods that know seasons look for a pattern of one day (one week on daily charts, one year on longer
ones), and use it only if the history shows it.

Give a season yourself with `seasonality` (or `season_length` for StatsForecast), counted in bars:
24 is one day on H1, and 0 or 1 is none. The method then counts bars and does not look at the hours.
`terms` of `fourier_ols` and `P`, `D` and `Q` of `sarima` ask for a season, too: a day of bars, if you name
no other. For volume, `gamma` only counts together with a season. Most methods need to see the season at
least twice in the history. Those that choose their own parts, such as `ets`, `skt_autoets`, `sf_autoets` and
`sf_autoarima`, still leave it out if it explains too little; `seasonal=add` makes `ets` keep it. `sf_arima` uses
a `season_length` only together with a `seasonal_order`, and `sf_holt` not at all. `seasonality` in `params_used`
is the season that the method really used, and 0 stands for none.

---

## Baseline & classical (`native`)

Fast, dependency-free references and solid intraday baselines.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `naive` | — | Repeats the last value. For returns that means no change |
| `drift` | — | The average change of the history goes on |
| `seasonal_naive` | `seasonality=auto` | Repeats the last day (the last week on daily charts, the last year on longer ones), or the last season that you give |
| `theta` | `seasonality=auto` | Smoothed level plus half of the trend. Good for volume, but on prices the trend made errors 0.4% larger at 12 bars and 1% at 48 |
| `fourier_ols` | `terms=1`, `trend=false`, `seasonality=auto` | Repeating waves, continued from the last value. If the history shows no season, it repeats the last value, unless you ask for waves with `terms` or `seasonality` |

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
| `holt_winters_add` | `damped=true`; `alpha`,`beta`,`gamma`,`seasonality`=auto | `holt` plus a repeating pattern of constant size, if the history shows one |
| `holt_winters_mul` | the same | The pattern grows with the price |
| `ets` | `trend=auto`, `seasonal=auto`, `damped=true`; `alpha`,`beta`,`gamma`=auto | Uses a trend and a season only if the history shows them |
| `arima` | `(p,d,q)=(1,1,1)`; `trend=n`, or `c` if nothing is differenced | Non-seasonal ARIMA |
| `sarima` | `(p,d,q)=(1,1,1)`, seasonal order `(0,1,1,m)`; `m` is `seasonality=auto` | ARIMA with a season, if the history shows one. A season of more than 24 bars takes minutes, so below H1 and on W1 you have to ask for it |

Weights that you give are kept, and the others are estimated. A trend fades out unless you
set `damped=false`: prices rarely keep one up, and trends without an end made the errors of
`holt` several percent larger in our tests.

```bash
mtdata-cli forecast_generate EURUSD --method ets --params "trend=add,seasonal=none"
mtdata-cli forecast_generate EURUSD --method arima --params "order=2,1,0"
mtdata-cli forecast_generate EURUSD --timeframe M15 --method sarima --params "seasonality=4"
```

---

## Random walk & market phases (`native`)

Both methods assume no trend, so the forecast is the last price. What counts is what they add.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `mc_gbm` | `mu=0`, `sigma` | Random walk (geometric Brownian motion). `mu` is the trend and `sigma` the volatility that you assume, both as log change per bar. Without `sigma`, the range comes from recent volatility. The answer repeats what you assume, and calls no direction confirmed that follows from it |
| `hmm_mc` | `n_states=2` | Tells whether the market is in a calm or in a wild phase now, with a hidden Markov model. The range comes from recent volatility |

```bash
# What if EURUSD kept rising by 0.01% per hour, with moves of about 0.1%?
mtdata-cli forecast_generate EURUSD --timeframe H1 --method mc_gbm --params "mu=0.0001,sigma=0.001"

# Is the market calm or wild now?
mtdata-cli forecast_generate EURUSD --timeframe H1 --method hmm_mc
```

- `mc_gbm` uses exact formulas instead of random paths. Continuing the past trend made
  forecasts worse on 15 markets, so there is none unless you assume one.
- `hmm_mc` lists the `market_phases` with their volatility per bar, how likely each one is
  now, and how many bars it lasts on average (`average_bars`). Moves are compared with what is usual
  at their hour, so a busy afternoon is no wild phase. If a phase has hardly ever ended, nobody can
  tell how long it lasts, and `average_bars` is missing. Some histories show only one phase,
  and the answer says so. When a phase began, and which ones came before, is a question for
  [`regime_detect`](REGIMES.md#since-when).

For the chance that a price level is reached, use the
[barrier tools](../BARRIER_FUNCTIONS.md), which know these and other models.

---

## Analog & ensemble (`native`)

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `analog` | `window_size=32`, `top_k=200` | What followed the past stretches that moved most like the latest one; see [Analog Forecasting](PATTERN_SEARCH.md#analog-forecasting) |
| `ensemble` | `methods=naive,theta,fourier_ols`, `mode=average` | Average of several methods; see [Ensemble](FORECAST_GENERATE.md#ensemble) |

```bash
mtdata-cli forecast_generate EURUSD --method analog --params "window_size=64"
```

---

## Machine learning (`mlforecast`)

Models that learn how the next bar follows from the last 10 bars, and from the bars one season
earlier if the history shows a season. For prices they learn from the changes, because a tree
cannot forecast a price that it has never seen. For volume and other targets that come back to their
average within the horizon, they learn from the values. `differences=1` or `0` decides it yourself. What
they learn is brought to the same size first, so settings such as the `epsilon` of SVR mean the same for
EURUSD and for Bitcoin.

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `mlforecast` | `model=sklearn.linear_model.Ridge`, `lags=auto`, `differences=auto` | Any approved model of scikit-learn, LightGBM, XGBoost or CatBoost by its class, such as `model=LGBMRegressor`; an unknown name lists them. Takes the settings of that model as well |
| `mlf_rf` | `n_estimators=100`, `min_samples_leaf=0.05`, `max_depth=None` | Random forest |
| `mlf_lightgbm` | `n_estimators=100`, `learning_rate=0.02`, `num_leaves=7`, `min_child_samples=50` | LightGBM |

The trees are small on purpose, because larger ones learn noise. With the usual settings of
LightGBM, price errors were 22% larger than those of repeating the last price.

```bash
mtdata-cli forecast_generate EURUSD --method mlf_lightgbm --params "n_estimators=400,learning_rate=0.03"
```

---

## Foundation models (`pretrained`)

These models learned from many thousands of other series what usually comes next. So they need no
training here, only a download on first use. After that, a forecast takes 3 to 8 seconds without a
graphics card, nearly all of it for loading PyTorch and the model. In a backtest, each further one
takes less than a second.

**Use them for volume and for the size of bars, not for prices.** We forecast 840 past points of
15 markets, from M5 to D1, all of them later than the data that Chronos-3 learned from. The
table shows how much smaller or larger the errors were than those of repeating the last value,
12 and 48 bars ahead. Here, every method saw 1,000 bars, although foundation models see
[4,000 by default](#how-much-history-a-forecast-learns-from). For `theta` and `ensemble`, volume and size come
from 783 other points of the same markets:

| Method | Default `model_name` | Download | Volume | Size of bars | Price |
|--------|----------------------|----------|--------|--------------|-------|
| `chronos3` | `amazon/chronos-3-mini` | 93 MB | -41%, -46% | -34%, -37% | +1.6%, +1.8% |
| `timestral` | `mistralai/Timestral-28M` | 111 MB | -40%, -46% | -34%, -36% | +0.5%, +0.6% |
| `timesfm3` | `google/timesfm-3.0-pytorch` | 1.3 GB | -40%, -46% | -34%, -37% | +2.6%, +5.4% |
| `chronos2` | `amazon/chronos-2` | 478 MB | -40%, -46% | -34%, -37% | +3.3%, +3.9% |
| `timesfm` | `google/timesfm-2.5-200m-pytorch` | 925 MB | -38%, -44% | -33%, -36% | +1.3%, +2.0% |
| `chronos_bolt` | `amazon/chronos-bolt-base` | 821 MB | -33%, -38% | -32%, -34% | +7.1%, +8.1% |
| `theta` | none, for comparison | | -30%, -30% | -23%, -21% | +0.6%, +1.3% |
| `ensemble` | none, for comparison | | -28%, -28% | -21%, -20% | +0.1%, +0.3% |

Differences of one or two points are chance. Larger models of the same families made errors that
were at most 2% smaller, so the defaults are small ones. If you want to try, set
`model_name=amazon/chronos-3-small` or `model_name=mistralai/Timestral-123M`.

### Which one, and what may I use it for?

| Method | License of the weights | Reads `--features` | Install |
|--------|------------------------|--------------------|---------|
| `chronos3`, `chronos2` | Free for any use (Apache-2.0) | yes | `pip install -e ".[forecast-foundation]"` |
| `chronos_bolt` | Free for any use (Apache-2.0) | no | the same |
| `timestral` | Free, but **not if your company or your employer has a revenue of more than $20 million a month** ([Modified MIT](https://huggingface.co/mistralai/Timestral-28M/blob/main/LICENSE)) | yes | [from its repository](../SETUP.md#timestral) |
| `timesfm` | Free for any use (Apache-2.0) | no | `pip install -e ".[forecast-timesfm]"` |
| `timesfm3` | **Tests and research only**, nothing commercial and no production use ([license](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)) | yes | the same |

Start with `chronos3`. If its license suits you, `timestral` answers fastest and has the best
ranges for volume. The others remain for comparison.

```bash
# How busy will the next 12 hours be?
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method chronos3 --target-spec column=tick_volume --ci-alpha 0.1

# How large will the bars be, from high to low?
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method chronos3 --target-spec "column=TRUERANGE_1,indicators=true_range" --ci-alpha 0.1

# The hour and the weekday as features. The models find the daily pattern themselves, so this helps by only about 1%.
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method chronos3 --target-spec column=tick_volume --features "future_covariates=hour,dow"
```

### Settings

All of them take the same four:

| Setting | Meaning |
|---------|---------|
| `model_name` | Another model of the same family on Hugging Face, or a folder on this computer. A network drive needs its drive letter, and addresses of other computers are refused |
| `context_length` | Latest bars to show the model (default: the whole history that `--lookback` loads) |
| `quantiles` | Quantiles to add to the answer, such as `[0.25, 0.75]`; see them with `--detail standard` |
| `device` | `cpu`, `cuda` or `cuda:1`. The default is the graphics card if PyTorch can use it; see [Forecasting & GPU](../ENV_VARS.md#forecasting--gpu) |

With `--ci-alpha`, a forecast of volume gets a range from the model's own quantiles. TimesFM and
Chronos-Bolt only know those from 10 to 90%, so wider ranges are extended from there. In our tests,
90% ranges held in 88 to 94% of the cases. Price ranges come from
[recent volatility](UNCERTAINTY.md) as usual, because no model's own range was better.

---

## Neural (`neuralforecast`)

`nhits`, `nbeatsx`, `tft` and `patchtst` do not work at the moment: NeuralForecast refuses the way in
which mtdata numbers the bars. Installing the package does not help. For volume and the size of bars,
use a [foundation model](#foundation-models-pretrained) instead.

---

## StatsForecast & sktime families

| Method | Key params (default) | Notes |
|--------|----------------------|-------|
| `statsforecast` | `model_name=AutoARIMA`, `season_length=auto` | Any model of the library by its class name |
| `sf_*` | one model per name, for example `sf_autoets`; `season_length=auto` | Only models that suit prices have a name of their own |
| `sktime` | `estimator=ThetaForecaster`, `estimator_params`, `seasonality=auto` | Forecasters of the library that calculate from the history alone, by name. `forecast_list_library_models sktime` lists them |
| `skt_theta` / `skt_naive` / `skt_autoets` | one estimator per name; `estimator_params`, `seasonality=auto` | `skt_autoets` tries only errors that do not grow with the value, because the others can explode; `additive_only=false` allows them. `skt_naive` cannot forecast returns |

- Of sktime, mtdata refuses everything that loads models or files, asks a web service, combines other
  forecasters, or runs a text from its settings as Python. A request can come from an assistant that has
  read a hostile text, and such a text must not become a program on your computer.
- Models that fit one value for every bar of the season (`sf_autoarima`, `sf_autoets`, `sf_ets`,
  `sf_mstl`, `skt_autoets`) need minutes for a long one. They leave a season of more than 24 bars
  out, unless you ask for it.
- `sf_autoarima` compares its candidate models by approximation, which was as accurate in our tests
  and about six times faster. Set `approximation=false` for the exact comparison.
- Models for sparse demand, volatility or a return to old averages have no `sf_*` name, because
  their price forecasts were far off. `--library statsforecast --method CrostonClassic` still runs them.

```bash
mtdata-cli forecast_generate EURUSD --method sf_autoets --params "season_length=24"
mtdata-cli forecast_list_methods --library statsforecast --limit 100 --json  # full sf_* catalog
```

---

## See Also

- [FORECAST.md](../FORECAST.md) — Concepts, workflow, reproducibility, and libraries
- [TUNING.md](TUNING.md) — Find better settings with `forecast_tune_optuna` and `forecast_optimize_hints`
- [BACKTESTING.md](BACKTESTING.md) — Rolling backtests and metric selection
- [UNCERTAINTY.md](UNCERTAINTY.md) — The range around a forecast

StatsForecast aliases and library discovery expose the selected installed constructor's parameters, including required values such as SES `alpha`. Missing required parameters fail before fitting. `NaNModel` is excluded because it is a diagnostic placeholder; `SklearnModel` is excluded because it requires a Python estimator object. Use the supported `mlforecast` models for regressor forecasting.
