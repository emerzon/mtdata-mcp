# forecast/ — Forecasting Engine

Price forecasting pipeline: preprocessing → method selection → execution → post-processing. 65 files across `forecast/` and `forecast/methods/`.

## FILE MAP

### Engine Pipeline

| File | Lines | Purpose |
|------|-------|---------|
| `forecast_engine.py` | 2430 | Main orchestrator: prep → run → post-process |
| `price_range.py` | 45 | Range around price and return forecasts, from recent volatility |
| `range_check.py` | 51 | Tests that range on past forecasts and corrects its width (`forecast_conformal_intervals`) |
| `forecast_preprocessing.py` | 879 | Data cleaning, normalization, feature extraction |
| `forecast_validation.py` | 588 | Input validation and sanity checks |
| `forecast_methods.py` | 210 | Method dispatch helpers |
| `forecast.py` | 180 | High-level forecast convenience functions |
| `use_cases/` | — | Forecast use-case orchestration (`compact`, `generate`, `barriers`, `sktime_index`) |
| `requests.py` | 1028 | Forecast request models |

### Method Registry

| File | Purpose |
|------|---------|
| `interface.py` | `ForecastMethod` ABC + `ForecastResult` dataclass. `has_own_range` marks methods whose own range is shown |
| `forecast_registry.py` | Maps method names → implementations |
| `capabilities.py` | Forecast library/model capability helpers |

### Barrier Analysis

| File | Lines | Purpose |
|------|-------|---------|
| `barriers_shared.py` | 1429 | Shared barrier types and helpers |
| `barriers_probabilities.py` | 936 | TP/SL hit probability calculation |
| `barriers_optimization.py` | 4815 | Barrier level optimization |

### Specialized Engines

| File | Lines | Purpose |
|------|-------|---------|
| `volatility.py` | 1559 | Volatility forecasts: requests, history, answers, ensembles |
| `volatility_models.py` | 239 | Volatility estimators without data access (weights, ranges, HAR, GARCH fits) |
| `volatility_catalog.py` | 299 | Volatility methods, their parameters and the defaults in use |
| `volatility_evidence.py` | 548 | Fingerprints of the numbers behind a volatility forecast, GARCH fit checks |
| `monte_carlo.py` | 1056 | Monte Carlo price simulation |
| `backtest.py` | 238 | Forecast backtest: request and answer. Trading rules are tested in `analytics/strategy_backtest.py` |
| `backtest_engine.py` | 480 | Settings, history and repeated forecasts at past points in time, for the backtest and for tuning |
| `backtest_anchors.py` | 206 | Which past points in time are tested |
| `backtest_runs.py` | 237 | One forecast per method and test point, with the prices that followed |
| `backtest_scores.py` | 209 | Errors, comparison with the benchmark, verdicts, recommendation |
| `backtest_trades.py` | 133 | The trades that the forecasts would have led to, at real costs |
| `backtest_report.py` | 102 | Table of methods and units |
| `tune.py` | 282 | Search for better settings: finds them at earlier test points, checks them at later ones |
| `tuning_space.py` | 298 | Settings to try per method, own search spaces, search algorithms (Optuna) |
| `tuning_report.py` | 346 | Choice between default and tuned settings, answers of the three tools |
| `quantlib_tools.py` | 2016 | QuantLib barrier pricing, Heston calibration |

### Shared

| File | Purpose |
|------|---------|
| `common.py` | Time normalization utilities (**DO NOT re-normalize**) |
| `exceptions.py` | Forecast-specific exceptions |
| `job_store.py` | Durable SQLite-backed training task registry (`MTDATA_FORECAST_JOBS_DB`) |
| `task_manager.py` | Durable training runtime: light thread workers, heavy subprocess workers, cancellation, sweeper |
| `target_builder.py` | Forecast target construction |
| `series_traits.py` | Whether a history wanders like prices, and whether it repeats itself after a season |

### methods/ — Model Implementations

| File | Lines | Models | Dep Group |
|------|-------|--------|-----------|
| `classical.py` | — | Theta, naive, seasonal naive | core |
| `ets_arima.py` | 451 | ETS, ARIMA, auto-ARIMA | forecast-classical |
| `statsforecast.py` | — | StatsForecast wrappers | forecast-classical |
| `sktime.py` | — | sktime model wrappers | forecast-classical |
| `mlforecast.py` | — | LightGBM via mlforecast | forecast-classical |
| `neural.py` | — | Neural network models | forecast-foundation |
| `pretrained.py` | — | Chronos, TimesFM, Timestral: one base class and a thin adapter per library | forecast-foundation, forecast-timesfm |
| `analog.py` | — | Analog/pattern-matching forecast | core |
| `monte_carlo.py` | — | MC-specific forecast method | core |

## HOW TO ADD A FORECAST METHOD

1. Create class in `methods/` implementing `ForecastMethod` ABC from `interface.py`
2. Implement `name`, `category`, `required_packages`, `forecast()` method
3. Register in `forecast_registry.py` mapping name → class
4. If new dependency needed, add to appropriate group in `pyproject.toml`

## ANTI-PATTERNS

- **Never** re-normalize already-normalized time data — see `common.py` comment.
- **Never** import all methods eagerly — some have heavy deps (torch, QuantLib). Use lazy imports.
- Methods that need torch import it only when they forecast. The registry checks installed versions from their metadata, without loading them.
- Prefer `forecast_train` + `forecast_task_wait`/`forecast_task_status` for explicit model training; trainable methods now run through the durable task runtime rather than ad-hoc sync execution.
