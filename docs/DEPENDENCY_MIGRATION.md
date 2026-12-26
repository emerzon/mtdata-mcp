# Dependency Migration Status

**Audience:** Contributor

**Audited:** 2026-08-21
**Runtime:** Windows x86-64, CPython 3.14.3, pip 26.x

This is the compatibility snapshot for direct project dependencies. Lower bounds in
`pyproject.toml` identify the versions exercised by this migration; upper bounds are
kept only where an upstream package currently makes the newer major/minor line
unresolvable or where a dependent framework has not migrated yet.

## Completed

| Area | Previous | Migrated to | Verification |
|------|----------|-------------|--------------|
| What new installations got on 2026-12-24 | The lowest allowed versions | cachetools 8.0, FastAPI 0.168, filelock 4.7, numba 0.68, Optuna 5.1, pytest 9.2, QuantLib 1.44, sktime 1.3, statsmodels 0.15, umap-learn 0.6, Uvicorn 0.58 | The whole test suite with both sets of versions, and 3,000 results on stored bars: forecasts, fits, prices and denoised series are the same. Optuna tries other settings for the same seed and finds equally good ones |
| Indicators | pandas-ta-classic 0.6.52 | 0.9.0 (`<0.10`) | `natr`, `trima` and `sarext` now equal TA-Lib. `supertrend`, `kst`, `stc`, `vfi`, `ebsw` and `cksp` follow their definitions. The price of `supertrend` was wrong on up to 5% of the bars, mostly where the trend turns. `dm` has new column names, and `cdl_inside` is 100 instead of 1. While a price does not move, `rsi`, `cci`, `willr` and 18 others are 0 now, where they had no value. Otherwise `rsi`, `atr`, `adx`, `macd`, `ema`, `bbands` and `stoch` did not change. Minor versions change numbers, so test before raising the limit |
| Dates in words | dateparser 1.4.2 | 1.5.1 | Knows quarters (`Q3 2026`) and `tonight`. It would move `3 months ago` to the first of the month, for orders to the last, so mtdata reads distances apart. All other texts of the tests give the same time |
| Volatility models | arch 8.0.0 | 9.0.0 | Only `gjr_garch` with `dist=skewt` changes, and now agrees with simulations of the same model |
| Denoising | vmdpy | Removed | It served the filter `vmd` only, whose newest value was 3.1 usual one-bar moves away from the price (median of 70 stored windows of 14 markets). `butterworth` is 0.1 away, `hp` 0.6 |
| Reducing features | umap-learn, extra `dimred-ext` | Removed | In 32 forecasts of volume, features reduced by UMAP were no better than none (error 0.509 each, 0.497 with all features). It gave another result on every call and brought numba back. `--dimred pca` does the same with scikit-learn |
| Security notices | mcp 1.29, requests 2.32, filelock 3.24 | 1.30 / 2.33 / 4.3 | `pip-audit`: 130 notices for the versions of August, 2 for those of December, both without a fix (LightGBM reading a prepared text model, Pillow's ImageMath). mtdata uses neither function |
| Starlette | Whatever FastAPI takes (`>=0.46`) | `>=1.1.0` | Before 1.1.0, a request for a file below `/app` could make Windows send the login of the user to any computer (CVE-2026-48818). pip keeps an older one that is installed already |
| MCP SDK | 1.28.1 | 1.29.0 (`<2`) | Server and Web API import smoke; MCP 2 dropped `mcp.server.fastmcp` |
| Unused direct pins | Prefect FastMCP, PyYAML, h5py | Removed | No remaining imports; Prefect FastMCP is distinct from MCP SDK FastMCP |
| Pattern search | stumpy, hnswlib (`[pattern-search-hnsw]`) | Removed | `analog` forecasts search with NumPy and SciPy in about a millisecond; no compiler needed |
| Dynamic time warping | tslearn | Removed | Its only use, a check of head-and-shoulders patterns, compared the wrong bars |
| Compiled Python | numba, tsfresh | Removed | 150 MB less to install. numba compiled the `lms` and `rls` filters, which are gone as well. No code path reached tsfresh. pandas-ta-classic uses numba if it finds it, with the same values for all 207 indicators. All candlestick patterns of 1,000 bars take 0.1 s without it, and 10,000 bars 0.8 s. With it, a running server needs 0.03 s at most, but every new process, such as a command, first spends 1 s on it, and the very first one 10 s. Install numba yourself if a server scans tens of thousands of bars per symbol |
| Hidden Markov models | hmmlearn 0.3.3 | statsmodels `MarkovRegression` | hmmlearn was the last package that needed a compiler: it has no build for Python 3.14 and no release since October 2024, and it does something that NumPy 2.5 deprecates. statsmodels fits the same model and was a dependency already. With up to two states, both choose the same number in 97% of 522 stored windows. The 90% range of `hmm_mc` contained the later price in 88.8% of 720 forecasts with hmmlearn and in 88.6% with statsmodels. With three states, statsmodels finds the third one more often. With hmmlearn, the fit also depended on the seed of the simulation: for 500 daily bars of US500, the 90% range 12 bars ahead was 12% wide with one seed and 21% with the others |
| Rows that `simplify` keeps | Own code, or another algorithm if tsdownsample was installed | tsdownsample 0.1.5 for everybody | The same request kept other bars on another computer: only 46 to 72% were the same. Now all use the `LTTBDownsampler`, which keeps at least 95% of the bars that our own code kept, and is as exact |
| Stock exchange hours | Own tables and name rules | exchange_calendars 4.13.4 | Agrees with 1,360 weekdays of stored TSLA bars; pure Python, needs no `pandas<3` |
| Over-declared pins | matplotlib, TA-Lib, torchvision, extra hmmlearn | Demoted | matplotlib unused; TA-Lib is pandas-ta's optional oracle; torchvision unused; hmmlearn already core |
| Patch floors | dotenv 1.2.2, holidays 0.102, SciPy 1.18.0, Uvicorn 0.52.1, Transformers 5.15.0, Hub 1.27, numba 0.66 | 1.2.3 / 0.103 / 1.18.1 / 0.52.4 / 5.15.1 / 1.28 / 0.67 | PyPI latest within existing upper bounds; numba 0.67 has a Windows cp314 wheel |
| StatsForecast | 1.7.6 | 2.1.1 | Windows cp314 wheel resolution plus a real `Naive` forecast |
| sktime | 1.0.1 | 1.1.0 | Resolver check plus a real `NaiveForecaster` forecast |
| NumPy | `<2.5` | `<2.6` | Since 1.2.0, sktime accepts it. Regimes and forecasts for 7 stored markets on 4 timeframes are the same, apart from the last digits of two ARIMA forecasts. The Johansen test needed a fix, because eigenvectors are always complex numbers now |
| scikit-learn | `<1.8` | `<1.10` | Since 1.2.0, sktime accepts it. Of the 15 regressors for `mlforecast`, only `HistGradientBoostingRegressor` forecasts differently, because 1.9 corrected how it groups values |
| TimesFM | Git commit / 2.0.0 / PyPI 2.0.2 | PyPI 3.0.1 | Real forecasts with 3.0.1 and 3.0.2; `timesfm` runs TimesFM 2.5, `timesfm3` runs TimesFM 3 (weights for tests and research only) |
| Chronos | 2.3.1 | 3.0.0 | Real forecasts of `chronos3`, `chronos2` and `chronos_bolt`. Only `chronos3` needs 3.0.0 |
| ycnbc | Git commit `d5e5029` | PyPI 1.0.12 | Same 1.0.12 release; `[news-ycnbc]` no longer uses a Direct URL (PyPI rejects git extras) |
| Foundation stack | Torch 2.11 / Transformers 5.12 floor | Torch 2.13 / Transformers 5.15.1 floor | Windows cp314 wheel resolution |
| Hugging Face libraries | huggingface-hub `<2`, Sentence Transformers `<6` | No upper limit / `<7` | 68 forecasts of all six pretrained methods on stored bars, with the lowest versions and with those of December 2026 (Torch 2.16, Transformers 5.27.1, hub 2.8): the same up to 0.01% of the width of the range, with the same start-up time. The news embeddings return the same similarities. Our limit on hub had kept Transformers at 5.24.1. Since 5.25, Transformers replaces some layers by compiled ones from Hugging Face when it loads a model onto a GPU. None of the forecasting models has such a layer, and Sentence Transformers loads onto the CPU first |
| Scientific/runtime packages | Earlier compatible floors | Latest compatible releases | Full `[all]` resolver pass |
| Web UI | React 18, Lightweight Charts 4, Tailwind 3, TypeScript 5 | React 19.2, Lightweight Charts 5.2.1, Vite 8.2.2, Tailwind 4.3, TypeScript 7.0 | Frontend tests, type-check, production build, and visual smoke |

The Python floor updates also include current compatible releases of MetaTrader5,
SciPy, QuantLib, LightGBM, FastAPI, Uvicorn, Sentence Transformers, Hugging Face
Hub, and the timezone/date libraries. See `pyproject.toml` for the canonical
ranges.

## Still blocked or intentionally deferred

| Library | Latest checked | Blocker / decision | Revisit when |
|---------|----------------|--------------------|--------------|
| pandas | 3.1.2 | StatsForecast 2.1.1 and MLForecast 1.1.0 require `pandas<3`. If it is installed anyway, all tests pass and answers from stored bars keep their numbers. Leave out 3.0.3 to 3.0.6: they cannot read times on the clock of most brokers, `America/New_York+7` | Both publish a release that accepts pandas 3. StatsForecast has it on its main branch since October 2026 |
| NumPy | 2.6.0rc1 | sktime 1.3.0 requires `numpy<2.6` | sktime raises its ceiling |
| scikit-learn | 1.10.0 | sktime 1.3.0 requires `scikit-learn<1.10`. With 1.10, its theta forecaster, pipelines and forecast metrics cannot be loaded, because `stable_cumsum` is gone | sktime publishes a release that accepts 1.10. Its main branch does since December 2026 |
| statsmodels 0.16 | not released | `adfuller` and `kpss` will return objects, of which `stationarity_test` reads positions that they do not have. 0.15 announces it on every call. Its text on `acf`, with which `seasonality_detect` measures cycles, leaves open whether that returns an object, too | 0.16 is out, or 0.15 is the lowest version: then pass `result_object=True` and read the names |
| ruptures | 1.1.10 | Stable release declares `Requires-Python <3.14` and has no cp314 wheel. Its main branch supports 3.14 since November 2025. `regime_detect --method pelt` uses its search with a cost of our own, which does not depend on the version. With 1.1, its compiled `KernelCPD` with a linear kernel can replace that cost in `analytics/volatility_changes.py` | A stable release accepts real Python 3.14 patch versions |
| NeuralForecast | 3.4.1 | Can be installed on Windows since Ray 2.59.1 of November 2026, but refuses what mtdata's adapter passes to it: bars numbered 0, 1, 2 with an hourly frequency. `nhits`, `nbeatsx`, `tft` and `patchtst` are therefore reported as not available | The adapter is repaired or removed |
| MCP SDK | 2.4.1 | Works, but adds little to 1.30. If a client that speaks protocol 2026-07-28 dies during a call over HTTP, an order that was not sent yet stays unsent. And a cancellation that crosses the answer does not end the server ([python-sdk issue 2416](https://github.com/modelcontextprotocol/python-sdk/issues/2416)), which mtdata prevents itself with 1.x until the next 1.x release does. A trial port changed about 70 lines in six files of `core/` and the helpers of the MCP tests. Clients of every protocol version since 2024-11-05 worked with it. It has to decide what the text `null` for an optional argument means, which version 1 reads as left out | Clients need protocol 2026-07-28, the SDK supports tasks (SEP-2663), or 1.x gets no more security fixes, for which no date is announced |
| GluonTS / Lag-Llama | GluonTS 0.17.0 | GluonTS now resolves, but mtdata has no GluonTS or Lag-Llama adapter to enable | An adapter and model contract are implemented and tested |
| Timestral | GitHub release 1.0.0 | Works on Windows cp314, but is not on PyPI, which rejects extras with a direct URL. Users [install it themselves](SETUP.md#timestral) | Mistral AI publishes it on PyPI |
| Lowest version of Torch | 2.13.0 | New installations get 2.16, which works. A higher lower limit would make pip replace a build for the GPU by the one from PyPI, which only uses the CPU on Windows | mtdata needs something that 2.13 lacks |
| torchvision | 0.29.2 | Not a dependency, but Chronos fails if the compiled part of an installed one cannot be loaded: 0.26 with another version of Torch, and any version that was built for CUDA with a Torch that was not. `forecast_list_methods` then names the command that repairs it. It also does so for 0.27 to 0.29.0 with another version of Torch, like `pip check`, although Chronos works with them | Transformers stops loading it for models without images |
| TiRex-2, Toto 2.0, t0-gamma | 0.5.0, 2.0.0, 0.6.1 | Tested in December 2026 on volume, the size of bars and prices: not better than Chronos-3 or Timestral. TiRex-2 also needs a C++ compiler on Windows, and Toto 2.0 a newer pydantic | A new release promises more on such data |
| Kronos | repository `master` | No package to install | The project publishes one |
| stock-pattern | repository `main` | Repository still has no `pyproject.toml` or `setup.py` | Upstream becomes pip-installable or mtdata vendors a maintained adapter |

## Reproduction checks

```powershell
# Resolve the complete supported package-index stack.
python -m pip install --dry-run --ignore-installed -e ".[all]"

# Every package must have a ready build for Python 3.14 on Windows.
python -m pip install --dry-run --ignore-installed --only-binary=:all: -e ".[all]"

# Frontend verification.
cd webui
npm test
npm run typecheck
npm run build
```

Upstream package metadata used for the compatibility boundaries:
[StatsForecast](https://pypi.org/project/statsforecast/),
[sktime](https://pypi.org/project/sktime/),
[TimesFM](https://pypi.org/project/timesfm/),
[Chronos](https://pypi.org/project/chronos-forecasting/),
[Timestral](https://github.com/mistralai/timestral),
[ruptures](https://pypi.org/project/ruptures/),
[NeuralForecast](https://pypi.org/project/neuralforecast/),
[Ray](https://pypi.org/project/ray/), and the
[MCP Python SDK v1→v2 migration guide](https://py.sdk.modelcontextprotocol.io/migration/).
