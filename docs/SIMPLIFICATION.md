# Data simplification (downsampling)

**Audience:** User

Return **fewer points** so a chart or export stays light. This drops rows (or sketches the shape). It does **not** change your broker history, and it is the wrong input for a serious backtest — use full-resolution candles there.

| Approach | What it changes |
|----------|-----------------|
| **Simplify** | *How many* points you get back ([LTTB](GLOSSARY.md#lttb-largest-triangle-three-buckets)) |
| **Denoise** | *The values* (smoothing) — see [DENOISING.md](DENOISING.md) |

**Related:** [CLI](CLI.md) · [Denoising](DENOISING.md) · [Glossary (LTTB)](GLOSSARY.md#lttb-largest-triangle-three-buckets)

---

## Quick Start

```bash
# Candles: the whole period in 200 points
mtdata-cli data_fetch_candles EURUSD --start "2026-01-01" --end "2026-06-30" --simplify

# Candles: choose an algorithm and the number of points
mtdata-cli data_fetch_candles EURUSD --timeframe M1 --limit 5000 --simplify lttb --simplify-params "points=500"

# Ticks: simplify only applies when returning raw rows
mtdata-cli data_fetch_ticks EURUSD --limit 20000 --simplify rdp --simplify-params "points=2000"
```

With `--start` and no `--limit`, the sketch covers the whole period, up to 100,000 candles. With `--limit`, it covers
that many candles, and `pagination.next_cursor` leads to the next ones.

---

## Settings

Name a method (`--simplify rdp`) or a mode (`--simplify resample`), and add settings:
- `--simplify-params "key=value,key2=value2"`
- or everything as JSON: `--simplify '{"method":"lttb","points":500}'`

The size is up to you. One of these is enough:

| Setting | Meaning |
|---------|---------|
| `points` | Number of rows (default 200). Shorter answers stay as they are |
| `ratio` | Share of the rows: 0.1 keeps every tenth one on average |
| `epsilon`, `max_error`, `segments`, `bucket_seconds` | Other measures of single methods and modes, see below |

A setting that would change nothing is refused, so you never get another sketch than the one you asked for.

The answer has `simplified: true` and a block `simplify` with the mode, the method, the settings that were used,
`original_rows`, and `returned_rows`. If no row was left out, it has `simplified: false`, and `simplify_note` says why.

---

## Modes

| Mode | What you get |
|------|--------------|
| `select` (default) | Some of the real candles or ticks, chosen by a method |
| `approximate` | One merged candle for every stretch between those rows |
| `resample` | Candles of a longer period, such as H4 from H1 |
| `segment` | The turning points: a zigzag |
| `encode` | One column as a line of numbers, to save space |
| `symbolic` | The shape as a few letters |

Ticks know the first three.

### Methods of `select` and `approximate`

| Method | How it chooses | Settings |
|--------|----------------|----------|
| `lttb` (default) | [Largest-Triangle-Three-Buckets](GLOSSARY.md#lttb-largest-triangle-three-buckets) keeps what the eye sees in a chart. The [tsdownsample](https://github.com/predict-idlab/tsdownsample) package picks the rows | `points` or `ratio` |
| `rdp` | Ramer–Douglas–Peucker keeps the corners that are furthest from a straight line. Closest to the original for the same number of rows | the same, or `epsilon`: how far a left-out close may be from the line, in price |
| `pla` | Straight lines that fit best (piecewise linear approximation) | the same, or `segments`: how many lines, or `max_error`: how far a close may be from its line, in price |
| `apca` | Levels that fit best (adaptive piecewise constant approximation) | like `pla`, with levels |

`observed_max_error` in the answer is the largest distance between a left-out close and the sketch, in price.

```bash
# No close further than 5 pips from the line
mtdata-cli data_fetch_candles EURUSD --limit 5000 --simplify rdp --simplify-params "epsilon=0.0005"

# 200 straight lines
mtdata-cli data_fetch_candles EURUSD --limit 5000 --simplify pla --simplify-params "segments=200"
```

In `approximate` mode, a merged candle has the first open, the highest high, the lowest low, the last close, and the sum
of the volumes. Indicators are averages of the stretch, not newly calculated: `segment_mean_columns` names them.

### `resample`: longer candles

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --simplify resample --simplify-params "bucket_seconds=14400"
```

`bucket_seconds` is the length of the new candles, a multiple of the length of the loaded ones. With `points` or `ratio`
instead, mtdata takes the shortest usual length (2 hours, 3 hours, …) that gives at most so many rows. Monthly candles
cannot be merged, because months differ in length.

The periods count from midnight on your broker's clock, and weeks from Sunday, as in MetaTrader. The first and the last
row often lack some of their candles: `partial_rows` names them. If MetaTrader has a timeframe of that length, a
`note` says so. Better ask for this one directly: `--timeframe H4`.

### `segment`: turning points

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --simplify segment --simplify-params "threshold_pct=0.5"
```

`threshold_pct` is the smallest swing that counts, in percent of the price: 0.5 is half a percent. Without it, mtdata
takes three times the usual range of a candle ([ATR](GLOSSARY.md#atr-average-true-range)), so that quiet and lively
markets give about as many swings. The highest and the lowest candle are always there.

### `encode` and `symbolic`: a text instead of rows

`encode` writes the changes of the close as whole steps: `0,2,-1,…`. To get the prices back, add them up:
`start + scale × (sum of the steps so far)`. Every price is right within half a step. `scale` is the price of one step,
by default the median change. `as_chars=true` writes only `+`, `-` and `0`, and `schema=envelope` only the start, the end,
the lowest and the highest value.

`symbolic` is [SAX / PAA](GLOSSARY.md#sax--paa): the period is cut into `paa` parts (default 8), and each gets a letter
from low to high for its average. The letters compare with the mean and spread of the period, so two markets with the same
shape have the same text. `alphabet` changes the letters.

Both take another column with `value_col=rsi_14`, as `segment` does.

---

## Caveats

- Simplification is meant for **visualization and UI performance**. For quantitative analysis (e.g., volatility estimation, backtests), use full-resolution data. Sketches are marked with `analysis_compatible=false`.
- `select` returns real rows. The highs and lows of the candles that it leaves out are gone.
- For candles, `candle_counts.excluded.simplification` (with `--detail full`) counts the rows that were left out on purpose, apart from those that are missing.

---

## See Also

- [DENOISING.md](DENOISING.md) — Signal denoising (complementary technique)
- [TECHNICAL_INDICATORS.md](TECHNICAL_INDICATORS.md) — Indicator reference
- [CLI.md](CLI.md) — Full command reference
