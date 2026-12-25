# Technical indicators

**Audience:** User

Turn raw candles into **trend, momentum, volatility, and volume** context. mtdata lists 193 indicators, and you can attach 182 of them to candles. The other eleven need more than the bars of one symbol, and the list says what.

Indicators are decision support — combine them with structure, volatility, and risk tools rather than treating any single reading as a trade by itself.

**Related:** [CLI](CLI.md) · [Denoising](DENOISING.md) · [Forecasting](FORECAST.md) · [Glossary](GLOSSARY.md)

---

## Quick start

**List available indicators:**
```bash
mtdata-cli indicators_list --limit 20
```

**Search by name or title:**
```bash
mtdata-cli indicators_list --search-term "moving average"
```

**Filter by category:**
```bash
mtdata-cli indicators_list --category momentum
mtdata-cli indicators_list --category trend
mtdata-cli indicators_list --category volatility
```

`--trading-style` filters broad discovery tags, not measured suitability or
historical performance. The response reports how many matches use curated
indicator tags versus category-level heuristics; full-detail rows expose the
same basis under `trading_context.trading_styles_basis`.

**Get indicator details:**
```bash
mtdata-cli indicators_describe rsi --json
mtdata-cli indicators_describe macd --json
```

The answer has the parameters with their defaults, a request to copy, and the
columns that it adds. `--detail full` adds the calculation and the sources.

---

## Using Indicators

### With Candle Data

Add indicators directly when fetching candles:
```powershell
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --indicators "ema(20),ema(50),rsi(14),macd(12,26,9)"
```

**Syntax:**
- `indicator_name(param1,param2,...)` — With parameters
- `indicator_name` — Uses defaults
- Comma-separated list for multiple indicators

### Output Columns

Indicators add new columns to the output:
```
time,open,high,low,close,tick_volume,ema_20,ema_50,rsi_14,macd_12_26_9,macd_h_12_26_9,macd_s_12_26_9
```

Every candle that you ask for is in the answer. mtdata loads the bars that an
indicator needs before the first one, also across nights and weekends, so a
candle has the same values whatever `--start` and `--limit` are. A value that
cannot be calculated is `null`, and a warning names the indicator. That happens
where the broker's history begins, and with bars that do not move at all.

Candle columns have lowercase names, usually `indicator_param1_param2`. Some
differ: `bbands(20,2)` adds `bbl_20_2`, `bbm_20_2` and three more.
`indicators_describe` lists them under `usage.columns`, and denoise `columns=`
takes these names. Forecast feature diagnostics preserve
the indicator backend's actual names, which can be uppercase; read
`feature_usage.selected_columns` instead of assuming casing.

---

## Indicator Categories

> The tables below highlight commonly used indicators. The full list comes from `mtdata-cli indicators_list` (optionally `--category <name>`). Use canonical names only (for example `bbands`, not historical nicknames like `bb`/`boll`).

### Trend / Overlap

Show direction and dynamic support/resistance levels.

| Indicator | Description | Example |
|-----------|-------------|---------|
| `ema` | Exponential Moving Average (default: 10) | `ema(20)` |
| `sma` | Simple Moving Average (default: 10) | `sma(50)` |
| `dema` | Double EMA | `dema(20)` |
| `tema` | Triple EMA | `tema(20)` |
| `wma` | Weighted Moving Average | `wma(20)` |
| `kama` | Kaufman Adaptive MA | `kama(10,2,30)` |
| `vwap` | Volume Weighted Avg Price | `vwap` |
| `bbands` | Bollinger Bands (default: 20 bars, 2 deviations) | `bbands(20,2)` |
| `kc` | Keltner Channels | `kc(20,2)` |

**Usage example:**
```powershell
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 100 --indicators "ema(20),ema(50),bbands(20,2)"
```

**Interpretation:**
- Price above EMA → Bullish bias
- Price between Bollinger Bands → Normal volatility
- Price touches upper/lower band → Potential reversal zone

### Momentum

Measure speed and strength of price changes.

| Indicator | Description | Example |
|-----------|-------------|---------|
| `rsi` | Relative Strength Index (default: 14) | `rsi(14)` |
| `macd` | Moving Average Convergence Divergence | `macd(12,26,9)` |
| `stoch` | Stochastic Oscillator | `stoch(14,3,3)` |
| `cci` | Commodity Channel Index | `cci(20)` |
| `willr` | Williams %R | `willr(14)` |
| `roc` | Rate of Change | `roc(10)` |
| `mom` | Momentum | `mom(10)` |
| `ao` | Awesome Oscillator | `ao` |

**RSI interpretation:**
- RSI > 70: Overbought (potential sell)
- RSI < 30: Oversold (potential buy)
- RSI = 50: Neutral

**MACD interpretation:**
- MACD crosses above Signal: Bullish momentum
- MACD crosses below Signal: Bearish momentum
- Histogram expanding: Momentum strengthening

### Volatility

Measure price movement magnitude.

| Indicator | Description | Example |
|-----------|-------------|---------|
| `atr` | Average True Range (default: 14) | `atr(14)` |
| `natr` | Normalized ATR: the ATR in percent of the close (default: 14) | `natr(14)` |
| `bbands` | Bollinger Bands width | `bbands(20,2)` |
| `kc` | Keltner Channels | `kc(20,2)` |
| `donchian` | Donchian Channels: highest high and lowest low (default: 20) | `donchian(50)`, or `donchian(20,55)` for another length of the upper line |
| `hvol` | Volatility per year, in percent | `hvol(20)` on daily bars; others need the bars per year, such as `hvol(20,6240)` for H1 bars of forex |

**ATR usage:**
- Set stop-loss: `SL = Entry ± (2 × ATR)`
- Compare volatility across timeframes
- Position sizing: Smaller size when ATR is high

### Volume

Analyze trading activity and participation.

| Indicator | Description | Example |
|-----------|-------------|---------|
| `obv` | On-Balance Volume | `obv` |
| `ad` | Accumulation/Distribution | `ad` |
| `adosc` | Chaikin A/D Oscillator | `adosc` |
| `mfi` | Money Flow Index | `mfi(14)` |
| `vwap` | Volume Weighted Avg Price | `vwap` |

**Note:** Volume indicators are most useful for instruments with reliable volume data (equities, futures). Forex volume is typically indicative only.

`indicator_volume_source` says what was counted: `real_volume` is the traded volume, `tick_volume` the number of
price changes. mtdata uses the traded volume if at least 95% of the bars have it, the newest ones too, and never
mixes the two.

`obv`, `ad`, `aobv`, `pvt`, `nvi`, `pvi`, `wad`, and `drawdown` count from the first bar that mtdata loads, so
their level depends on how many candles you ask for. The answer says so. Compare their values within one answer:
is `obv` rising or falling, and does it follow the price?

Indicators that are prices, such as moving averages and bands, have as many
decimals as the symbol. All others have six significant digits, except running
totals, which are not rounded.

### Additional Categories

The indicator engine (via pandas_ta) supports additional categories beyond the four above:
- **candles** — candlestick pattern indicators (e.g. `cdl_doji`, `cdl_inside`)
- **performance** — return and cumulative performance metrics
- **statistics** — statistical measures (e.g. `zscore`, `variance`, `kurtosis`)

Use `mtdata-cli indicators_list --category <name>` to explore them.

---

## Denoising Indicators

Smooth noisy indicator outputs to reduce false signals:

**Smooth RSI after calculation:**
```powershell
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --indicators "rsi(14)" --denoise ema --denoise-params "when=post_ti,alpha=0.3"
```

**Smooth price before calculating indicators:**
```powershell
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --indicators "rsi(14)" --denoise ema --denoise-params "alpha=0.2"
```

See [DENOISING.md](DENOISING.md) for more options.

---

## Common Indicator Combinations

### Trend + Momentum
```bash
--indicators "ema(20),ema(50),rsi(14)"
```
- EMA crossover for trend direction
- RSI for entry timing (buy oversold in uptrend)

### Trend + Volatility
```bash
--indicators "ema(20),bbands(20,2),atr(14)"
```
- EMA for trend
- Bollinger Bands for volatility context
- ATR for stop-loss sizing

### Full Suite
```bash
--indicators "ema(20),ema(50),rsi(14),macd(12,26,9),atr(14)"
```

---

## Quick Reference

| Task | Command |
|------|---------|
| List indicators | `mtdata-cli indicators_list` |
| Momentum indicators | `mtdata-cli indicators_list --category momentum` |
| Indicator details | `mtdata-cli indicators_describe rsi` |
| Fetch with indicators | `mtdata-cli data_fetch_candles EURUSD --indicators "ema(20),rsi(14)"` |

---

## Deeper detail: pandas-ta vs TA-Lib

mtdata gets its indicators from pandas-ta-classic. That library computes them on
its own, so you do not need TA-Lib, and installing it changes no value. TA-Lib is
used only if you ask for it, as in `rsi(length=14,talib=true)`. Candle responses that
include indicators attach a compact `indicator_engine` object with the
pandas-ta name/version, whether TA-Lib is available, and the effective backend.
Forecast backtests do not yet attach that provenance. For reproducible feature
studies, save `indicators_describe --detail full`, the installed backend
versions, and the backtest's actual `feature_usage.selected_columns` beside the
raw result.

---

## See Also

- [GLOSSARY.md](GLOSSARY.md) — Term definitions
- [DENOISING.md](DENOISING.md) — Smoothing techniques
- [FORECAST.md](FORECAST.md) — Using indicators in forecasts

Ichimoku candle features use the observed-time component frame. The backend's separate forward-projected frame is not appended as candles. The future-dependent Chikou column is unsupported (`include_chikou` must be `false`). DPO uses `centered=false` so each value depends only on data available at that candle. Negative or fractional offsets are rejected; nonnegative whole-bar lags remain available. Two indicators can share a column if its values are the same, as `obv` and `aobv` do. If they differ, as with `sma(5),sma(length=5,offset=1)`, the request is refused: ask for them separately.

Filters get as many earlier bars as they need, whatever the limit and the indicators are. See [DENOISING.md](DENOISING.md#why-the-limit-does-not-matter). For `ema`, the first loaded price keeps at most 1e-8 of its weight. The number is capped at 100,000 bars. Zero-phase filtering still depends on the last bar of the request.

EMA settings whose decay rounds to zero at floating-point precision are rejected as invalid parameters.
