# Pattern detection and similarity search

**Audience:** User

Two related ideas:

1. **Pattern detection** — flag known candlestick and chart shapes
2. **Analog / similarity search** — find historical windows that look like *now*, then study what happened next

Use patterns as **context**, not automatic entry rules. Confirm with regime, volatility, and risk tools.

**Related:** [Forecasting](../FORECAST.md) · [Indicators](../TECHNICAL_INDICATORS.md) · [Glossary](../GLOSSARY.md) · [Levels](../LEVELS.md)

---

## Pattern detection (`patterns_detect`)

Identifies visual patterns traders often watch for structure and timing context.

`mode=all` runs five detector families for each selected timeframe. If only
some detector/timeframe pairs fail, the response sets `partial_failure: true`
and includes requested, succeeded, and failed counts plus `failed_items`.
Partial findings remain usable by default; pass `--allow-partial false` for a
strict scan that returns `success: false` on any omission.

### Candlestick Patterns

Single or multi-bar patterns with historical significance.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode candlestick --lookback 200
```

**Output:**
```json
{
  "success": true,
  "symbol": "EURUSD",
  "timeframe": "H1",
  "lookback": 200,
  "mode": "candlestick",
  "n_patterns": 29,
  "patterns_shown": 3,
  "pattern_status": "bullish",
  "pattern_confidence": 0.84,
  "top_patterns": [
    {
      "name": "Bullish Engulfing",
      "direction": "bullish",
      "match_score": 0.84,
      "time": "2025-12-22 10:00"
    }
  ]
}
```

Compact output ranks the recent candidates in `top_patterns` and reports the
aggregate `pattern_status`. The exact rows and optional status fields depend on
the detector result. Use `--detail full` when you need every surviving pattern
row rather than the compact preview.

**Filter to the curated robust pattern subset:**
```bash
mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true
```

**Common patterns detected:**
| Pattern | Meaning |
|---------|---------|
| **Engulfing** | Current candle completely covers previous (reversal) |
| **Doji** | Open ≈ Close (indecision) |
| **Hammer/Hanging Man** | Small body, long lower wick |
| **Inside** | Current bar inside previous bar's range |
| **Harami** | Small body inside previous large body |
| **Morning/Evening Star** | Three-bar reversal pattern |

### Classic Chart Patterns

Larger geometric patterns formed over multiple bars.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode classic --lookback 500
```

The default classic detector evaluates patterns at the right edge of the input
window and excludes pivots that do not yet have the configured right-hand
confirmation gap. Results report `available_at_index`, `available_at_time`,
`pivot_confirmation_bars`, and `detection_scope`. Set
`config.scan_historical=true` to run the slower causal prefix scan when you need
older patterns labeled at their first detection window.

`available_at_time` is the close of the last candle consumed by detection;
`detection_bar_open` identifies that candle's opening time. Daily, weekly, and
monthly availability follows broker-calendar boundaries. Direct Python callers
must supply `timeframe` or `df.attrs["timeframe"]`; without a known timeframe,
the detector reports the availability index and omits the availability time.

**Patterns detected:**
| Pattern | Description |
|---------|-------------|
| **Head and Shoulders** | Three peaks, middle highest (bearish reversal) |
| **Inverse H&S** | Three troughs, middle lowest (bullish reversal) |
| **Double Top/Bottom** | Two peaks/troughs at similar level |
| **Triangle** | Converging trendlines (breakout setup) |
| **Wedge** | Rising or falling wedge |
| **Rectangle** | Horizontal consolidation |

Rounding tops and bottoms reserve the final consumed candle as a
post-structure confirmation bar. Their `start_index`, `end_index`, and
`window_bars` cover the fitted structure plus that confirmation candle.
`fit_start_index`, `fit_end_index`, and `fit_window_bars` identify only the
quadratic fit; `confirmation_index` identifies the extra candle. The
`geometry_*` fields repeat the fitted bounds used by geometry-span filtering.

### Harmonic Patterns

Fibonacci-ratio patterns built from alternating pivot legs.

The harmonic detector reports both forming and completed XABCD/ABCD candidates.
Those lifecycle states are both primary harmonic findings and are therefore
returned even when the shared `--include-completed` flag is false. Elliott mode
always returns both states, too. The flag controls historical visibility for
classic and fractal modes.

For harmonic results, `available_at_index` is the right edge of the
requested window, reported as `available_at_index_basis:
"input_window_right_edge"`. That is the only index at which the result is
guaranteed reproducible: pivot prominence and min-distance spacing are
measured across the whole window, so a later bar can add, remove or move a
pivot. Each row also carries `earliest_possible_index_estimate`, a heuristic
derived from per-pivot price confirmation, alongside
`earliest_possible_index_caveat`. Do not use the estimate for backtest entry
timing; re-run over a truncated window to establish genuine point-in-time
availability.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode harmonic --lookback 500
```

**Patterns detected:**
| Pattern | Description |
|---------|-------------|
| **ABCD** | Four-point measured-move completion |
| **Gartley** | XABCD retracement pattern with 0.786 XA completion |
| **Bat / Alternate Bat** | XABCD patterns with deeper D-point completion |
| **Butterfly** | XABCD extension beyond X |
| **Crab / Deep Crab** | Extended XABCD completion patterns |
| **Shark, Cypher, 5-0** | Additional Fibonacci-ratio reversal structures |

**Useful harmonic config:**
```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode harmonic --config "pattern_types=gartley,bat,crab ratio_tolerance=0.06 min_confidence=0.45"
```

**Common output fields:**
| Field | Meaning |
|-------|---------|
| `entry_price` | D-point completion price |
| `target_price`, `target_price_1`, `target_price_2` | CD retracement targets |
| `invalidation_price` | Pattern invalidation level with configured buffer |
| `lifecycle` | Post-completion state vs later OHLC: `forming`, `active`, `target_reached`, `expired`, or `historical` |
| `bias_scope` | `current` only while a completed pattern is still an active setup |
| `price_levels` | Entry, targets, invalidation, and PRZ levels |
| `details.ratios` | Measured Fibonacci ratios for the candidate |

A completed bullish harmonic is not a `long_setup` after price has already
reached the first target or broken invalidation. Compact output still keeps
`target_price` and `invalidation_price` for an active current setup.

### Elliott Waves

Elliott theory reads a trend as five waves and the move against it as three. This mode looks
for both shapes among the larger swings of the chart and tells you where each one started and
ended.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H4 --mode elliott --lookback 300
```

Without `--timeframe` it scans H1, H4 and D1 and shows the newest count of each. A row reads
like this:

```
name,direction,status,start_date,start_price,end_date,end_price,bars_since_confirmation
Impulse,down,confirmed,"2026-11-04T12:00Z",1.12729,"2026-12-04T12:00Z",1.07898,69
```

| Word | Meaning |
|------|---------|
| **Impulse** | Five waves. Wave 2 takes back only part of wave 1, wave 3 is not the shortest, wave 4 stays out of the range of wave 1, and wave 5 makes a new extreme. Expect one in about 2,000 bars. |
| **Correction** | Three waves A, B and C: B takes back only part of A, and C ends beyond A. Expect one in about 100 bars. |
| `direction` | Where the waves run (`up` or `down`), not where the price goes next |
| `developing` | The last wave is still running, so its end can move |
| `confirmed` | The price has turned by at least one swing since the last point |
| `bars_since_confirmation` | How many bars ago that happened |

A swing is a move of at least three average bar ranges
([ATR](../GLOSSARY.md#atr-average-true-range)). The answer gives this size in price as
`swing_size`. To count larger or smaller waves, change it: `--config '{"swing_atr": 5}'`. Every
wave lasts at least 5 bars and a whole count at most 250 (`max_pattern_span_bars`).
`--detail full` adds each turning point with its price and the time at which it was confirmed.

**What to expect.** A count describes what happened. We followed 6,118 newly confirmed counts
on 13 markets from M5 to D1: 20 bars later the price had gone the way of the count in 50.0% of
them, as if by a coin. Use the start and end prices as reference levels, not as a forecast.

The mode counts waves of one size. It does not look for waves inside waves, and it names no
current wave and no next target.

**For backtests:** the swing size comes from all bars of the window. If you cut the history at
the bar that confirmed a count, you find the same count in about 70% of the cases. So ask again
with `--end` for every point in time instead of using `confirmation_date`.

### Fractal Patterns

Bill Williams-style bullish and bearish fractal levels with confirmation and breakout context.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --lookback 300
```

**Useful fractal config:**
```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --config "left_bars=2 right_bars=2 breakout_basis=high_low"
```

**Common output fields:**
| Field | Meaning |
|-------|---------|
| `level_price` | Confirmed fractal high/low level |
| `status` | Level lifecycle: `active` or `broken` (not pattern completion) |
| `level_state` | `active` when unbroken, `broken` after price breaches the level |
| `confirmation_date` | When the fractal became knowable after the right-side bars closed |
| `breakout_direction` | Direction of the later level break (`bullish` or `bearish`) |
| `breakout_date` | When the breakout occurred, if any |

Active levels are informational support/resistance context and have neutral
signal bias. A broken level takes the breakout direction as its bias. By
default, active levels are returned while broken and stale levels are hidden;
`--include-completed true` adds both, and `--config '{"include_stale_levels":
true}'` adds only the stale ones. Whatever is withheld is counted in
`broken_levels_hidden` and `stale_levels_hidden`.

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | `candlestick` | Pattern type: all, candlestick, classic, harmonic, fractal, elliott |
| `--lookback` | 150 | Historical bars fetched for pattern analysis. `mode=all` requires at least 150 and caps each timeframe to roughly one year of history, so the weekly leg fetches far fewer bars than requested. Detectors additionally cap their own input window (`max_bars`, 1500 for classic and harmonic); when that binds, the response reports `analyzed_bars` and warns. |
| `--robust-only` | false | Restrict detection to a curated subset of established multi-bar candlestick types. This is a name preset, not a confidence threshold. Candlestick and all modes only. |
| `--whitelist` | — | Comma-separated list of specific patterns |
| `--min-strength` | 0.70 | Minimum OHLC-geometry and pattern-reliability strength score (0.0-1.0). Candlestick and all modes only; other modes reject a non-default value rather than ignoring it, and apply their own confidence rules via `--config`. |
| `--min-gap` | 3 | Minimum bars between returned candlestick detections. Candlestick and all modes only. Spacing is applied among detections that meet `--min-strength`. |
| `--top-k` | `3` | Candidate/collision budget and compact, summary, or standard row cap; it is not a global cap for `--detail full` |
| `--last-n-bars` | — | Candlestick-only recency window for returned detections; use it to bound a full scan |
| `--config` | — | Detector-specific overrides. Fractals support `left_bars`, `right_bars`, `breakout_basis`, `min_prominence_pct`, and `confidence_prominence_cap_pct`. Harmonics support `pattern_types`, `ratio_tolerance`, `min_confidence`, and pivot controls. |

Detector config is strict. Candlestick mode accepts
`use_volume_confirmation`, `volume_confirm_breakout_bars`,
`volume_confirm_lookback_bars`, `volume_confirm_min_ratio`,
`volume_confirm_bonus`, `volume_confirm_penalty`, `use_regime_context`,
`regime_alignment_bonus`, and `regime_countertrend_penalty`; other keys return
`unknown_config_key` instead of being ignored.

Volume confirmation averages the final `volume_confirm_breakout_bars` inside
the detected candlestick pattern. Its baseline is the
`volume_confirm_lookback_bars` immediately before that trailing signal window,
not necessarily before the whole pattern. Full rows expose `signal_window`,
`signal_bars_used`, and `baseline_window` indexes so both averages are
auditable. A pattern shorter than the requested breakout window uses all of its
bars and reports the actual count in `signal_bars_used`.

In `mode=all`, un-namespaced config keys apply to every detector that has the
field. Nest under a section name to retune one detector, for example
`--config '{"harmonic": {"min_confidence": 0.7}}'`. An unknown key inside a
section is reported as `section.key` against that section alone; an unknown
top-level key is reported against every detector that could have owned it.

### Denoising

Pattern detection smooths all four OHLC columns together, because pivot
geometry is read from the open, high, low and close as a set. If you omit
`denoise.columns` the tool substitutes `ohlc`; if you pass a column list that
lacks any of them the request is rejected rather than analyzing a series that
mixes smoothed and raw prices. When denoising fails, the response reports
`denoise_applied: false` with `denoise_error` and
`preprocessing_causality: "raw_prices"` — it never echoes the requested spec as
if it had been applied. Zero-phase denoising sets `denoise_lookahead_bias: true`
and rewrites every row's `status_basis`, because such results may repaint.
See [DENOISING.md](../DENOISING.md).

Pattern names listed in this guide describe detector coverage, not a promise
that every pattern is returned at the default threshold. `robust_only=true`
restricts which candlestick detectors run based on pattern name, while
`min_strength` independently filters their conviction scores. Lower-strength
and deprioritized formations such as many dojis may be absent by default.
The score uses body/range geometry, directional close location, range expansion,
pattern span, and the curated reliability tier. Raw detector magnitudes remain
in `raw_signal` but do not alter strength because pandas-ta backends use
different native signal scales.

Named whitelists are resolved against both individual backend methods and an
aggregate pattern dispatcher. Full results report `requested_detectors`,
`detectors_evaluated`, and any `unsupported_detectors`, so a zero-hit detector
is distinguishable from one the active backend could not run.

Most detectors run through the aggregate dispatcher, so a single non-finite OHLC
value can stop nearly all of them at once. When fewer detectors run than were
selected, the response adds a `detector_coverage` block with the expected and
evaluated counts, the names that did not run, any
`aggregate_dispatcher_error`, and any names the installed backend does not
provide. Treat "no patterns found" as inconclusive whenever that block is
present.

For candlesticks, `top_k` also resolves collisions when several detector types
fire on the same bar. Compact and summary use it as a preview budget, and
standard uses it as a returned-row cap. Full detail deliberately keeps every
surviving row and reports that scope in `top_k_contract` (candlestick mode
only); combine full detail with `--last-n-bars` when the complete row set must
remain small.

`--detail` trades away per-row diagnostics, never the fields that tell you not
to trust a result: `warnings`, `data_quality`, `candles` and `effective_window`
are present at every detail level, including `summary`.

### Filtering Patterns

Classic detector config values `max_pattern_age_bars` and
`max_pattern_span_bars` bound all detector results, including completed
patterns. The span limit counts inclusive structure geometry. When a detector
publishes separate `geometry_start_index` and `geometry_end_index` bounds, a
later confirmation bar does not consume the geometry budget; for rounding
patterns this span equals `fit_window_bars`. `--include-completed true` adds
completed structures that remain inside those detection bounds; it does not
request an unbounded historical scan.

**By name:**
```bash
mtdata-cli patterns_detect EURUSD --mode candlestick --whitelist "ENGULFING,HAMMER,DOJI"
```

If none of the requested names can run, the tool returns
`error_code=unsupported_detector`. `requested_detectors` and
`unsupported_detectors` contain canonicalized request names, while
`available_detectors` and `valid_values.whitelist` contain the complete active
backend catalog even if the human-readable error preview is abbreviated. Use
`mode` to select another detector family; `whitelist` filters candlesticks only.

**By confidence:**
```bash
mtdata-cli patterns_detect EURUSD --mode candlestick --min-strength 0.85
```

---

## Analog Forecasting

"History doesn't repeat, but it rhymes." An analog forecast looks for past stretches that
moved like the latest one, and shows what happened after them.

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method analog --ci-alpha 0.1
```

1. It takes the changes from bar to bar over the latest 32 bars.
2. It compares them with every past stretch of the same length. Only the shape counts, not
   the price level or the size of the moves.
3. It keeps the 200 most similar stretches and scales what followed them to the size of
   the latest moves.
4. The forecast is the middle (median) of these outcomes, and the range shows how far apart
   they were.

### Read the answer

- `best_matches` lists the five most similar stretches with their first and last bar, so
  that you can look them up on a chart. `change_after_pct` is what the price did next.
- `similarity` goes from -1 (mirror image) over 0 (nothing in common) to 1 (same shape).
  Matches over 32 bars usually reach 0.3 to 0.6.
- `matches` tells how many past stretches the forecast is based on.

### Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` | 32 | Bars of the latest stretch that past ones are compared with |
| `top_k` | 200 | Most similar past stretches to use |

The search covers the latest 5,000 bars, but not more than ten years. Use `--lookback` for
a longer or shorter history. At least 10 matches are needed, and 20 for a 90% range.

### What to expect

Similar stretches show what is possible, not what comes next. We forecast 3, 12 and 48 bars
ahead at 6,558 past points of 15 markets, from M5 to D1. The errors were as large as those
of assuming that the price stays where it is (+0.1%). Fewer matches made them larger: +0.4%
with 100 matches and +1.2% with 50. Matches from other symbols or other timeframes and more
elaborate comparisons, such as dynamic time warping, did not help either.

---

## Practical Applications

### Pattern-Based Entry Filter

Use pattern detection as a confirmation signal:

```bash
# Check for reversal patterns at support
mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true

# If bullish pattern detected at support level → consider long entry
```

### Analog-Based Targets

See how far similar stretches went before you choose a target:

```bash
mtdata-cli forecast_generate EURUSD --method analog --ci-alpha 0.2 --json
```

One in ten similar stretches ended above `upper_price`, and one in ten below `lower_price`.
The price can also touch a level on the way, so ask the [barrier tools](../BARRIER_FUNCTIONS.md)
how likely it is that a target is reached at all.

### Combining with Technical Analysis

```bash
# Get patterns and indicators together
mtdata-cli data_fetch_candles EURUSD --limit 200 --indicators "ema(20),rsi(14)"

# Then check patterns
mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true

# Look for pattern + indicator confluence
```

---

## Interpreting Results

### Pattern Detection

```
data[5]{time,pattern}:
    "2025-12-19 05:00",Bearish ENGULFING
    "2025-12-22 10:00",Bearish ENGULFING
```

**Interpretation:**
- Pattern occurred at specific times
- "Bearish" suggests potential downward move
- Combine with other analysis (support/resistance, indicators)

### Analog Forecast

See [Read the answer](#read-the-answer). A wide range means that similar stretches ended
very differently, which is the usual case.

---

## Quick Reference

| Task | Command |
|------|---------|
| Candlestick patterns | `mtdata-cli patterns_detect EURUSD --mode candlestick` |
| Curated candlestick subset | `mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true` |
| Chart patterns | `mtdata-cli patterns_detect EURUSD --mode classic` |
| Harmonic patterns | `mtdata-cli patterns_detect EURUSD --mode harmonic` |
| Elliott waves | `mtdata-cli patterns_detect EURUSD --mode elliott` |
| Fractal levels and breakouts | `mtdata-cli patterns_detect EURUSD --mode fractal` |
| Analog forecast | `mtdata-cli forecast_generate EURUSD --method analog --ci-alpha 0.1` |

---

## See Also

- [../FORECAST.md](../FORECAST.md) — Price forecasting overview
- [../TECHNICAL_INDICATORS.md](../TECHNICAL_INDICATORS.md) — Technical indicators
- [../GLOSSARY.md](../GLOSSARY.md) — Term definitions


### Latest candlestick match

`latest_bar_pattern` shows the strongest detection on the newest bar, even
when it falls outside the score-ranked preview. In market snapshots,
`latest_match_score` describes that detection only. The aggregate directional
confidence is `window_pattern_confidence`.
