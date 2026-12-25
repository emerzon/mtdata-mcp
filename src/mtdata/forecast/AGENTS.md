# forecast/ — Forecasting Engine

Price forecasting pipeline: preprocessing → method selection → execution → post-processing. 75 files across `forecast/` and `forecast/methods/`.

## FILE MAP

### Engine Pipeline

| File | Lines | Purpose |
|------|-------|---------|
| `forecast_engine.py` | 2058 | Main orchestrator: prep → run → post-process |
| `price_range.py` | 71 | Range around price and return forecasts, from recent volatility |
| `range_check.py` | 64 | Tests that range on past forecasts and corrects its width (`forecast_conformal_intervals`) |
| `forecast_preprocessing.py` | 601 | Data cleaning, normalization, feature extraction |
| `forecast_validation.py` | 595 | Input validation and sanity checks |
| `lookback.py` | — | How much history a method learns from, unless the request says so |
| `forecast_methods.py` | 208 | Method dispatch helpers |
| `forecast.py` | 185 | High-level forecast convenience functions |
| `use_cases/` | — | Forecast use-case orchestration (`compact`, `generate`, `barriers`, `barrier_answers`) |
| `requests.py` | 1073 | Forecast request models |

### Method Registry

| File | Purpose |
|------|---------|
| `interface.py` | `ForecastMethod` ABC + `ForecastResult` dataclass. `has_own_range` marks methods whose own range is shown |
| `forecast_registry.py` | Maps method names → implementations |
| `capabilities.py` | Forecast library/model capability helpers |

### Barrier Analysis

| File | Lines | Purpose |
|------|-------|---------|
| `barriers_probabilities.py` | 284 | The odds and result of one TP/SL pair, and the odds of one price level |
| `barriers_optimization.py` | 702 | Search for a TP/SL pair, and checks of the best one |
| `barriers_shared.py` | 470 | Bars, quotes (`load_market`), costs (`Market.charged`), names and seeds that both share |
| `barrier_model.py` | — | What a method learned from a history, ready to score pairs. Every tool uses it |
| `barrier_analytic.py` | — | Exact odds and results of the default method |
| `barrier_paths.py`, `barrier_bridge.py` | — | Simulated prices for the other methods, and touches between two closes |
| `barrier_calibration.py` | — | Trend and volatility per bar from a history, by time of day |
| `barrier_outcomes.py` | — | Numbers that pairs are ranked by |
| `barrier_costs.py`, `barrier_verdict.py` | — | Costs of a round trip, and whether a pair deserves a look. Commission and slippage that the user does not name come from `../analytics/trade_costs.py`, as in backtests and trade ideas |
| `barrier_settings.py`, `barrier_grid.py` | — | Settings of the search, and the distances that it tries |
| `barrier_robustness.py`, `barrier_stability.py`, `barrier_entries.py` | — | Other assumptions, other stretches of history, orders that wait |
| `barrier_backtest.py`, `barrier_metrics.py`, `barrier_selection.py` | — | Odds compared with past prices, and the choice of a model by that |

### Specialized Engines

| File | Lines | Purpose |
|------|-------|---------|
| `volatility.py` | 1641 | Volatility forecasts: requests, history, answers, ensembles |
| `volatility_models.py` | 268 | Volatility estimators without data access (weights, ranges, HAR, GARCH fits) |
| `volatility_catalog.py` | 314 | Volatility methods, their parameters and the defaults in use |
| `volatility_evidence.py` | 519 | Fingerprints of the numbers behind a volatility forecast, GARCH fit checks |
| `monte_carlo.py` | 892 | Monte Carlo price simulation |
| `backtest.py` | 236 | Forecast backtest: request and answer. Trading rules are tested in `analytics/strategy_backtest.py` |
| `backtest_engine.py` | 511 | Settings, history and repeated forecasts at past points in time, for the backtest and for tuning |
| `backtest_anchors.py` | 206 | Which past points in time are tested |
| `backtest_runs.py` | 240 | One forecast per method and test point, with the prices that followed |
| `backtest_scores.py` | 198 | Errors, comparison with the benchmark, verdicts, recommendation |
| `backtest_trades.py` | 133 | The trades that the forecasts would have led to, at real costs |
| `backtest_report.py` | 108 | Table of methods and units |
| `tune.py` | 333 | Search for better settings: finds them at earlier test points, checks them at later ones |
| `tuning_space.py` | 380 | Settings to try per method, own search spaces, search algorithms (Optuna) |
| `tuning_report.py` | 376 | Choice between default and tuned settings, answers of the three tools |
| `quantlib_tools.py` | 645 | Prices and Greeks of barrier options from QuantLib |
| `option_smile.py` | — | Forward price, volatilities and Greeks that follow from the quotes of a chain |
| `heston_calibration.py` | — | Heston's model fitted to one expiration |
| `option_inputs.py` | — | Checks of input that the options tools share |

### Shared

| File | Purpose |
|------|---------|
| `common.py` | Time normalization utilities (**DO NOT re-normalize**) |
| `exceptions.py` | Forecast-specific exceptions |
| `training.py` | What a training learns from, and the identity of the model. `forecast_generate`, `forecast_train` and the workers share it |
| `job_store.py` | List of the training jobs of all programs (`MTDATA_FORECAST_JOBS_DB`). A job belongs to the program that submitted it |
| `task_manager.py` | Trainings of this program: queue, one process per training, time limit, cancellation |
| `model_store.py` | Trained models on disk, which all programs share (`MTDATA_MODEL_STORE`) |
| `model_cache.py` | Large pretrained models in the memory of this program |
| `target_builder.py` | Forecast target construction |
| `series_traits.py` | Whether a history wanders like prices, and whether it repeats itself after a season |
| `sizes.py` | What is special about volume, true ranges and other sizes: they have usual hours, and are never negative |

### methods/ — Model Implementations

| File | Lines | Models | Dep Group |
|------|-------|--------|-----------|
| `classical.py` | — | Theta, naive, seasonal naive | core |
| `ets_arima.py` | 423 | ETS, ARIMA, auto-ARIMA | forecast-classical |
| `statsforecast.py` | — | StatsForecast wrappers | forecast-classical |
| `sktime.py` | — | sktime model wrappers, and the fixed list of forecasters that a request may choose | forecast-classical |
| `mlforecast.py` | — | Ridge, trees and other regressors that learn from past bars | forecast-classical |
| `neural.py` | — | Neural network models. Reported as not available, see `UNAVAILABLE_REASON` | — |
| `pretrained.py` | — | Chronos, TimesFM, Timestral: one base class and a thin adapter per library | forecast-foundation, forecast-timesfm |
| `analog.py` | — | Analog/pattern-matching forecast | core |
| `monte_carlo.py` | — | Random walk (`mc_gbm`) and market phases (`hmm_mc`), both without simulated paths | core |
| `ensemble.py` | — | Average of several methods, each with the history that it uses alone | core |

## HOW TO ADD A FORECAST METHOD

1. Create class in `methods/` implementing `ForecastMethod` ABC from `interface.py`
2. Implement `name`, `category`, `required_packages`, `forecast()` method
3. Register in `forecast_registry.py` mapping name → class
4. If new dependency needed, add to appropriate group in `pyproject.toml`
5. If the method repeats a season, or one of its settings asks for one (such as `seasonal=add`), override `asked_season`.
   Then enough history is loaded, and volume keeps the hours that are taken out of it otherwise (`sizes.py`)

## ANTI-PATTERNS

- **Never** re-normalize already-normalized time data — see `common.py` comment.
- **Never** import or build a class by a name from a request, unless a fixed list has it. Some classes of the libraries
  run a text from their settings, or unpickle a file (`FORECASTERS` in `methods/sktime.py`).
- **Never** import all methods eagerly — some have heavy deps (torch, QuantLib). Use lazy imports.
- Methods that need torch import it only when they forecast. The registry checks installed versions from their metadata, without loading them.
- **Never** build the identity of a stored model by hand. `TrainingSpec` in `training.py` describes a training for `forecast_generate`, `forecast_train` and the workers alike.
- `forecast_generate` trains in the process of the caller. Only `forecast_train` and `async_mode` start a process, which ends with the program that started it.
