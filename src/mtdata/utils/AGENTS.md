# utils/ — Cross-Cutting Utilities

Shared numerical and formatting helpers imported by `core/`, `forecast/`, `patterns/`, and `services/`. 48 Python files including the `denoise/` package, heavy numpy/scipy/pandas-ta code.

## FILE MAP

| File | Lines | Purpose |
|------|-------|---------|
| `indicators.py` | — | 193 technical indicators (pandas-ta; optional TA-Lib oracle backend) |
| `denoise/` | package | 24 filters, from moving averages to wavelets and EMD. `history.py` says how many earlier bars each one needs |
| `simplify.py` | — | Shorter answers: rows that keep the shape, longer bars on the broker's clock, swings, or a text. `shared/schema.py` says which settings each way takes |
| `swings.py` | — | The one search for turning points, for patterns and simplification, and the size of a usual bar |
| `dimred.py` | — | Reductions of forecast features: one table of scikit-learn methods and their settings |
| `minimal_output.py` | 109 | Compact output formatting for CLI/MCP responses |
| `formatting.py` | — | String/number formatting utilities |
| `mt5.py` | — | The only way to the terminal: connection, which account it works with and whether that has changed, the broker's clock, the error of the PC clock, reads of bars (repeated in one place, limited in size), hidden symbols |
| `quote.py` | — | The newest quote of a symbol from MT5's cache and the tick stream, and whether it is good enough to trade on |
| `freshness.py` | — | Age of quotes and bars; trading hours, holidays and pauses of forex, index CFDs, stocks and crypto; missing bars that they do not explain (`find_holes`) |
| `bar_completion.py` | — | Which bars are finished |
| `time.py` | — | Reading and writing times, and the grid of bars (weeks start on Sunday) |
| `time_of_day.py` | — | How much price usually moves at each hour, after pauses and on weekends, by the broker's clock. Volatility, price ranges, barriers, VaR and forecasts of volume share it |
| `mt5_enums.py` | — | MT5 enum definitions |
| `barriers.py` | — | Barrier calculation helpers |
| `market_metadata.py` | — | Market metadata helpers |
| `symbol.py` | — | Symbol normalization/lookup |
| `security.py` | — | Keeps credentials out of answers, and drops invisible characters from the texts of others |
| `ohlcv.py` | — | Cleaning of bars, `undo_splits` for stocks, and the one choice between traded and tick volume |
| `utils.py` | — | General-purpose helpers, and the one reader of dates: "Dec 4" and "last week" are whole periods, "2 days ago" is a moment |
| `__init__.py` | — | Package init (docstring only) |

## CONVENTIONS

- **No `__init__.py` exports** — import modules directly: `from mtdata.utils.denoise import ...`
- **Heavy numerical**: Most files depend on numpy, scipy, pandas. `indicators.py` wraps pandas-ta; TA-Lib is optional.
- **`denoise/` filters** have one signature, `(series, values, params, causality) → series`, and register themselves with `@register_filter`. `catalog.py` holds their defaults and what each setting means; a filter needs an entry there. `tests/utils/denoise/test_properties.py` asks all of them for the same properties.
