# Denoising and smoothing

**Audience:** User

Prices are a mix of **structure** and **noise** (microstructure bounce, spreads, short bursts). Denoising smooths series so trends and indicators are easier to read — optionally as a preprocess step for forecasts.

**Trade-off:** more smoothing → clearer trend, more **lag**. Prefer light filters first.

**Dense terms:** [Denoising](GLOSSARY.md#denoising) · [Causal filters](GLOSSARY.md#causal-vs-non-causal-filters) · [Kalman](GLOSSARY.md#kalman-filter) · [Wavelet](GLOSSARY.md#wavelet-denoise) · [EMA](GLOSSARY.md#moving-average)

**Related:** [CLI](CLI.md) · [Indicators](TECHNICAL_INDICATORS.md) · [Forecasting](FORECAST.md) · [Simplification](SIMPLIFICATION.md) · [Glossary](GLOSSARY.md)

---

## Why denoise?

| Goal | How denoise helps |
|------|-------------------|
| Cleaner signals | Fewer false indicator flips |
| Clearer trend | Underlying path is easier to see |
| Spike control | Median / robust filters dampen extremes |

**Simplify vs denoise:** [SIMPLIFICATION.md](SIMPLIFICATION.md) reduces *how many points* you return; denoise changes *the values*.

---

## Quick start

**Smooth closing prices:**
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --denoise ema --denoise-params "alpha=0.2"
```

**Remove spikes:**
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --denoise median --denoise-params "window=5"
```

**See all filters, and what the settings of one mean:**
```bash
mtdata-cli denoise_list_methods
mtdata-cli denoise_describe kalman
```

All libraries that the filters need are installed with mtdata.

---

## When to Apply: Pre vs Post Indicators

### Pre-Indicator (`when=pre_ti`, the default)
Smooth the prices first, then calculate the indicators from them. The real
prices stay in their columns. The smoothed close is `close_dn`, and indicators
of smoothed prices have the same ending (`rsi_14_dn`, for example), so that
nobody takes them for ordinary ones.

**Use when:** You want smoother inputs for trend estimation.

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --indicators "rsi(14)" --denoise ema --denoise-params "alpha=0.2"
```

If an indicator reads more than the close, as `atr` does, all four prices are
smoothed. A smoothed close trails behind, and between raw highs and lows it would
make an ATR 40% too large. In the answer, `denoise_columns` names what was smoothed, and
`denoise_params` the settings that were used.

### Post-Indicator (`when=post_ti`)
Calculate indicators from real prices, then smooth the indicators.

**Use when:** You want to keep raw price intact but reduce indicator noise.

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 200 --indicators "rsi(14)" --denoise ema --denoise-params "when=post_ti,alpha=0.3"
```

`columns=rsi_14` smooths only this one. Then you can leave `when` out.

---

## Denoising Methods

### Moving Averages

General-purpose smoothing.

| Method | Description | Parameters |
|--------|-------------|------------|
| `ema` | Exponential Moving Average | `span` (default 10) or `alpha` (0–1; overrides span) |
| `sma` | Simple Moving Average | `window` (default 10) |
| `kama` | Kaufman Adaptive Moving Average | `window` (default 10), `fast` (2), `slow` (30) |

**Example:**
```bash
--denoise ema --denoise-params "span=10"
```

### Robust Filters

Remove outliers and spikes without excessive smoothing.

| Method | Description | Parameters |
|--------|-------------|------------|
| `median` | Median filter | `window` |
| `hampel` | Replaces spikes by the median of the bars around them, and leaves all other prices alone | `window` (default 7), `n_sigmas`: how far from the median a spike is, in usual one-bar changes (default 5) |

**Example (spike removal):**
```bash
--denoise median --denoise-params "window=5"
```

At the newest bar nobody can tell a spike from the start of a real move. So a causal filter follows a jump three or
four bars late.

### Frequency Filters

Separate high-frequency noise from low-frequency trend.

| Method | Description | Parameters |
|--------|-------------|------------|
| `lowpass_fft` | FFT low-pass filter | `cutoff_ratio` (default 0.1) |
| `butterworth` | Butterworth filter | `cutoff` (default 0.1), `order` (default 4) |
| `supersmoother` | Ehlers two-pole SuperSmoother | `period`: waves of fewer bars are damped (default 10) |

A cutoff is a share of the fastest wave there is, which lasts 2 bars. So 0.1 keeps waves of more than 20 bars, and 0.05
those of more than 40.

**Example:**
```bash
--denoise lowpass_fft --denoise-params "cutoff_ratio=0.1,causality=zero_phase"
```

### Trend Extractors

Isolate the slow-moving trend component.

| Method | Description | Parameters |
|--------|-------------|------------|
| `hp` | Hodrick-Prescott filter | `lamb`: 100 keeps waves of more than 20 bars, and 16 times as much doubles that (default 100) |
| `l1_trend` | Straight lines with few bends | `lamb`: how much a bend costs, in usual one-bar changes (default 100, a bend every 19 bars or so) |
| `tv` | Steps: joins neighbouring prices and keeps jumps | `weight`: how much a change costs, in usual one-bar changes (default 1.5) |

**Example:**
```bash
--denoise hp --denoise-params "lamb=1600,causality=zero_phase"
```

### Kalman Filters

They weigh each new price against what the earlier ones let expect.

| Method | Description | Parameters |
|--------|-------------|------------|
| `kalman` | Kalman filter | `process_var` (default 0.01), `measurement_var` (default 1) |
| `kalman_robust` | The same, but unexpected prices count less | the same two, `nu` (default 4): the lower, the less they count |

Only the ratio of the two variances matters: how much the price really moves, compared with its noise. With 0.01, the
filter equals an EMA over 20 bars, with 0.1 one over 6 bars. A lone spike of 20 usual moves pushes `kalman` by 2 moves
and `kalman_robust` by 0.4. In return, `kalman_robust` takes longer to follow a real jump: after 20 bars, more than half
of the way is still missing, against an eighth.

**Example:**
```bash
--denoise kalman --denoise-params "process_var=0.1"
```

### Polynomial / Local Regression

Fit local curves to smooth the data.

| Method | Description | Parameters |
|--------|-------------|------------|
| `savgol` | Savitzky-Golay smoothing (causal trailing window, or zero-phase) | `window`, `polyorder` |
| `loess` | Fits a line to the nearest bars, with less weight for distant ones | `window` in bars (default 30), `it`: rounds that ignore outliers (default 0) |

**Example:**
```bash
--denoise savgol --denoise-params "window=11,polyorder=3,causality=zero_phase"
```

### Decomposition Methods

Split into components and reconstruct smoother parts.

| Method | Description | Parameters |
|--------|-------------|------------|
| `stl` | Seasonal-Trend decomposition | required `period` (at least 2 and shorter than the series), `component` (default `trend`) |
| `ssa` | Singular Spectrum Analysis | `window` in bars (default 10), `components`: how many patterns to keep (default 2), or the share of the movement that they should explain, such as 0.99 |
| `wavelet` | Wavelet denoising | `wavelet`, `level` |
| `wavelet_packet` | Wavelet packet denoising | `wavelet`, `level` |
| `emd` | Empirical Mode Decomposition | `drop_imfs` |

**Example:**
```bash
--denoise wavelet --denoise-params "wavelet=db4,level=3,causality=zero_phase"
```

### Kernel / Smoothing Filters

| Method | Description | Parameters |
|--------|-------------|------------|
| `gaussian` | Gaussian kernel smoothing | `sigma` |
| `bilateral` | Averages noise and lets jumps pass | `sigma_s` in bars, `sigma_r` in usual one-bar changes (both 2 by default) |
| `whittaker` | Whittaker smoother | `lamb`, `order` |
| `beta` | Robust beta smoother | `window`, `beta` |

---

## Common Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `columns` | What to smooth: `close`, `ohlc`, or the name of an indicator column | the close, all four prices if an indicator needs them, or with `post_ti` the indicators |
| `when` | `pre_ti` or `post_ti` | `pre_ti` |
| `causality` | `causal` or explicitly opted-in `zero_phase` | `causal` |
| `keep_original` | Keep original column and add an `_dn` suffix; set `false` to overwrite explicitly | `true` |
| `alpha` | Optional smoothing factor (EMA; overrides `span`) | — |
| `window` | Window size (filters) | method-specific |

---

## Avoiding Look-Ahead Bias

**Critical for backtesting:** Some filters use future data to smooth each point (zero-phase filtering). This looks great on charts but creates unrealistic results.

**Causal-capable filters** (default to past-only processing):
- `ema`, `sma`, `median`, `butterworth`, `kalman`, `kalman_robust`, `hampel`, `bilateral`, `beta`, `savgol`, `supersmoother`, `kama`

**Non-causal-only filters** (use past and future):
- `lowpass_fft`, `wavelet`, `wavelet_packet`, `hp`, `whittaker`, `l1_trend`, `gaussian`, `loess`, `stl`, `tv`, `ssa`, `emd`

Causal-capable filters and the public `denoise_series` helper default to causal
operation. Non-causal-only presets are rejected unless the request explicitly
sets `causality=zero_phase`. For a causal-capable filter such as Butterworth,
request `causality=zero_phase` explicitly. `denoise_list_methods` lists the modes
of each filter under `causality`; on the CLI, opt in with
`--denoise-params causality=zero_phase`. On past bars, zero-phase values look
better than they were at the time. Use them to look back, and not as signals or for
testing a rule bar by bar.

**Forecasts are the exception.** `forecast_generate`, `forecast_volatility_estimate`,
`forecast_backtest_run` and the tuning tools smooth only the bars before the start of each
forecast, so they never see the future, and a test with such a filter is fair. `denoise_note`
in the answer reminds you that the newest smoothed values still change when more bars arrive.

---

## Why the Limit Does Not Matter

Many filters remember old prices, so their first values depend on where the data begin. For candles, mtdata loads as
many earlier bars as each filter needs and leaves them out of the answer. A candle then has the same smoothed price with
`--limit 20` and `--limit 2000`.

- `emd`, `l1_trend`, `lowpass_fft`, `ssa`, `stl`, `tv`, and the wavelets judge all their bars as a whole, for example by
  the noise in them. They always get the last 2,000 bars, or more if you ask for more. Beyond that number, the limit
  matters a little.
- With `zero_phase`, a candle also depends on the bars after it, so its smoothed price changes when new ones arrive.
- If a symbol has too few earlier bars, the warning `denoise_warmup_insufficient` says how many are missing.

---

## Method Selection Guide

| Noise Type | Recommended Method |
|------------|-------------------|
| General high-frequency noise | `ema`, `sma` |
| Spikes/outliers | `median`, `hampel` |
| Seasonal patterns | `stl` |
| Unknown/complex | Start with `ema`, try `kalman` or `kama` |

---

## Examples

### Smooth Closing Prices
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --denoise ema --denoise-params "alpha=0.2"
```

### Remove Price Spikes
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --denoise hampel
```

### Smooth RSI Output
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --indicators "rsi(14)" --denoise ema --denoise-params "when=post_ti,alpha=0.3"
```

### Kalman Filter
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --denoise kalman --denoise-params "process_var=0.1"
```

---

## Quick Reference

| Task | Command |
|------|---------|
| Basic EMA smoothing | `--denoise ema --denoise-params "alpha=0.2"` |
| Spike removal | `--denoise median --denoise-params "window=5"` |
| Kalman filter | `--denoise kalman` |
| Overwrite the source column explicitly | `--denoise-params "keep_original=false"` |
| Smooth the indicators | `--denoise-params "when=post_ti"` |

---

## See Also

- [GLOSSARY.md](GLOSSARY.md) — Term definitions
- [TECHNICAL_INDICATORS.md](TECHNICAL_INDICATORS.md) — Indicators to denoise
- [FORECAST.md](FORECAST.md) — Using denoising in forecasts
