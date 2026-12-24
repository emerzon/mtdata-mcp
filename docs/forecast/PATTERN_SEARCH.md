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
strict scan that returns `success: false` on any omission. Each mode has a
section of its own with the number of patterns and the first rows, newest first
or, for fractal levels, nearest first.

### Candlestick Patterns

Names for the shape of one to five candles in a row. The names come from the library
pandas-ta-classic, which finds the same patterns as TA-Lib.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode candlestick
```

The newest pattern comes first. `n_patterns` counts all of them in the bars searched, here 157 in
150 bars, and `--top-k` decides how many rows you see:

```
name,direction,start_date,end_date,end_price,age_bars
SPINNINGTOP,neutral,"2026-12-22T13:00Z","2026-12-22T13:00Z",1.06987,0
ENGULFING,bearish,"2026-12-22T11:00Z","2026-12-22T12:00Z",1.07001,1
EVENINGSTAR,bearish,"2026-12-22T10:00Z","2026-12-22T12:00Z",1.07001,1
```

| Field | Meaning |
|-------|---------|
| `direction` | What textbooks expect next: `bullish` is up, `bearish` is down. `neutral` patterns point nowhere. |
| `start_date`, `end_date` | Opening times of the first and the last candle of the pattern |
| `end_price` | Close of the last candle |
| `age_bars` | Bars since then. 0 is the latest closed bar. |

Most of the time you want the last few candles only, or only the well-known patterns:

```bash
mtdata-cli patterns_detect EURUSD --mode candlestick --last-n-bars 5
mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true
```

`--robust-only` searches ENGULFING, HARAMI, 3INSIDE, 3OUTSIDE, MORNINGSTAR, EVENINGSTAR, PIERCING,
DARKCLOUDCOVER, INSIDE and HIKKAKE.

**Common patterns:**
| Pattern | Meaning |
|---------|---------|
| **Engulfing** | The body covers the one before it, in the other colour |
| **Doji** | Open and close are nearly the same |
| **Hammer/Hanging Man** | Small body, long lower wick |
| **Inside** | The whole candle lies within the range of the one before |
| **Harami** | A small body inside a large one |
| **Morning/Evening Star** | Three candles: a large one, a small one and a large one back |

A bar can show several patterns. If one of them is a more exact form of another, as a harami is of
an inside bar, you see only that one. Plain candles without a direction, such as dojis, spinning
tops and long candles, are listed only if the bar shows nothing else, and then only the rarest.

**What to expect.** Candlestick patterns are everywhere: five of six bars show at least one, and the
same bars in random order show as many. We followed 253,000 patterns with a direction on 13 markets
from M5 to D1. Three bars later the price had gone their way in 49.6% of the cases and twelve bars
later in 49.8%, as if by a coin. The well-known patterns were no better than the others. Only the
inverted hammer stood out with 54%, but that came from the first hour of the trading day, and the
gain there was no larger than the spread. That is why the rows have no score.

### Chart Patterns

Shapes that several swings of the price make together, such as a triangle or a double top. The
swings are the larger moves of the chart, of at least three average bar ranges
([ATR](../GLOSSARY.md#atr-average-true-range)).

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode classic --lookback 500
```

You see the patterns that are still forming, the latest one first:

```
name,direction,status,start_date,end_date,distance_atr,invalidation_price,resistance,target_price,trigger_price
Double Top,bearish,forming,"2026-12-21T16:00Z","2026-12-22T12:00Z",0.4,1.07250,null,1.06300,1.06748
Descending Resistance Line,bearish,forming,"2026-12-15T20:00Z","2026-12-22T12:00Z",2.6,null,1.07071,null,null
Double Bottom,bullish,forming,"2026-12-16T20:00Z","2026-12-18T23:00Z",6.2,1.06575,null,1.08287,1.07458
```

| Field | Meaning |
|-------|---------|
| `direction` | What textbooks expect. After a break it is the direction of the break. |
| `start_date`, `end_date` | Opening times of the bars with the first and the last turning point |
| `trigger_price` | The price that has to give way. Of a double top it is the low between the two tops. A close more than half an ATR beyond it completes the pattern. |
| `support`, `resistance` | Channels, rectangles and single lines can break either way, so they have the prices of their lines instead, at the latest bar |
| `distance_atr` | How far the last close (`current_price`) is from the trigger or from the nearest line, in ATR |
| `target_price` | As far beyond the trigger as the pattern is high, or as the first move of a flag is long. Chart books call it the measured move. |
| `invalidation_price` | Here the shape is void. That is half an ATR beyond the tops, the right shoulder, the turn of a rounding or the line on the other side. The handle of a cup may give back half of the cup. |

| Status | Meaning |
|--------|---------|
| `forming` | No close has broken the pattern yet |
| `completed` | A close has broken it. `breakout_date` is when that bar closed. |
| `target_reached` | After the break the price has touched the target |
| `invalidated` | The price came back first: it touched the invalidation price, or closed on the old side of the line that had broken |

Patterns that broke are only counted, in `completed_patterns_hidden`. Add
`--include-completed true` to see them. Lines and the shapes made of lines stay for 8 bars after
the break, the others for up to half a year (30 to 400 bars).

| Pattern | What it looks like |
|---------|--------------------|
| **Support** and **Resistance Line** | A line through three lows, or three highs, or more. No close in between is more than half an ATR beyond it. |
| **Channel**, **Rectangle** | A resistance and a support line side by side. If both are flat, it is a rectangle. |
| **Triangle**, **Wedge** | Two lines that approach each other. In a wedge both point the same way. |
| **Broadening Formation** | Two lines that open in both directions |
| **Double** and **Triple Top** or **Bottom** | Two highs, or three and more, at the same price that no bar in between has passed. Bottoms are the same with lows. |
| **Head and Shoulders** | Three highs of which the middle one stands out. The line through the lows in between is the neckline. The inverse one stands on its head. |
| **Cup and Handle**, **Rounding Bottom** | A broad turn back to the price where the fall began. A pause at that price is the handle. **Inverted Cup and Handle** and **Rounding Top** are the same upside down. |
| **Flag**, **Pennant** | A steep move of six ATR or more, then a pause that gives back at most half of it. The lines around the pause are parallel in a flag and approach each other in a pennant. |

**What to expect.** Trigger, target and invalidation price are rules for drawing, not a trading
plan. We followed 14,192 breaks on 15 markets from M1 to D1. Twenty bars later the price was
further on in the direction of the break in 50.1% of the cases, as if by a coin. The target came
before the invalidation price in 53% of the cases. If the price moved like a coin toss, it would
have been 52% for the same distances, before any costs.

| Pattern | Requests that show it | Further on 20 bars after the break | Target came first | The same by chance |
|---------|-----------------------|------------------------------------|-------------------|--------------------|
| Single lines | 47% | 51% | — | — |
| Double tops and bottoms | 14% | 49% | 63% | 63% |
| Triple tops and bottoms | 2% | 49% | 65% | 62% |
| Flags and pennants | 2% | 51% | 29% | 27% |
| Channels and rectangles | 2% | 53% | 58% | 58% |
| Triangles and wedges | 2% | 50% | 37% | 37% |
| Cups and roundings | 1% | 46% | 60% | 57% |
| Heads and shoulders | 1% | 49% | 47% | 45% |
| Broadening formations | 0.6% | 49% | 62% | 58% |

The rarer patterns broke only 100 to 600 times each, so a difference of 3 points there is luck. The
row of the flags is about 2,597 breaks from a larger sample.

Three of five requests with the default of 150 bars show a pattern. Chance makes such shapes, too:
the same bars in random order showed nearly as many, 0.80 per request instead of 0.84.

**Settings** go into `--config`:

- `swing_atr` is the size of the smallest swing (3). A larger number finds larger shapes.
  `native_multiscale=true` searches with several sizes at once and names in
  `native_scale_factors` which of them found the pattern.
- `scan_historical=true` also lists the patterns of the past. Each has the state that it reached in
  the end, or `expired` if it never broke. Add `--include-completed true`, and expect a few
  seconds of work.

**For backtests:** a scan of the past looks at every bar with nothing but the bars before it.
`confirmation_date` (with `--detail full`) is the close of the bar that first showed the pattern,
and `breakout_date` the close of the bar that showed its break. Act at the later one of both: the
average bar range changes a little with every bar, so one of twelve patterns that break shows up
only afterwards. All points of a row were known when the pattern broke.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode classic --lookback 1000 --config '{"scan_historical":true}' --include-completed true --detail full
```

### Harmonic Patterns

Harmonic patterns are zigzags whose legs have certain length ratios, mostly Fibonacci numbers.
Textbooks expect the price to turn at the last point, which is called D in most of them. The
legs are the larger swings of the chart: moves of at least three average bar ranges
([ATR](../GLOSSARY.md#atr-average-true-range)) that last five bars or more.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode harmonic --lookback 500
```

A row reads like this. Open patterns come first, then the finished ones, each newest first.

```
name,direction,status,start_date,end_date,completion_price,target_price,invalidation_price,age_bars,target_distance_atr,invalidation_distance_atr
ABCD,bullish,unconfirmed,"2026-11-09T22:00Z","2026-11-12T17:00Z",0.67980,0.68314,0.67935,6,2.6,1.7
```

| Field | Meaning |
|-------|---------|
| `direction` | The turn that textbooks expect at the last point. `bullish` is a turn upwards. |
| `completion_price` | Price of the last point. Only later bars prove that it was the extreme, so nobody can trade there. |
| `target_price` | Here the price has taken back 38.2% of the last leg |
| `invalidation_price` | Half an ATR beyond the pattern. Here the shape is void. |
| `target_distance_atr`, `invalidation_distance_atr` | How far both prices are from the last close (`current_price`), in ATR |
| `age_bars` | Bars since the last point |

| Status | Meaning |
|--------|---------|
| `unconfirmed` | The last point is the latest extreme, so it can still move |
| `completed` | The price has turned by at least one swing since, and has touched neither price |
| `target_reached`, `invalidated` | The price that was touched first |

`target_reached` does not mean that a trade would have worked. The first target is so close to
the last point that the price has usually touched it before anyone can be sure of that point.

**What to expect.** We looked at 9,249 patterns at the moment they first appeared with both
prices untouched, on 13 markets from M5 to D1. The price touched the target before the
invalidation price in 42% of the cases. If the price moved like a coin toss, it would have been
41% for the same distances, before any costs.

| Pattern | Points | What it looks like |
|---------|--------|--------------------|
| **ABCD** | A, B, C, D | Two legs of about the same length with a smaller one between them. Five of six patterns found are of this kind. |
| **Gartley**, **Bat**, **Alternate Bat** | X, A, B, C, D | D takes back 79%, 89% or 113% of the leg from X to A |
| **Butterfly**, **Crab**, **Deep Crab** | X, A, B, C, D | D lies well beyond X |
| **Cypher** | X, A, B, C, D | C passes A, and D takes back 79% of the way from X to C |
| **Shark** | O, X, A, B, C | B passes X, and C comes back to about O |
| **5-0** | X, A, B, C, D | D takes back half of the long leg from B to C |

`--detail full` adds the turning points, the measured and the expected ratios (`AB/XA` is the
length of AB divided by the length of XA), a second target at 61.8%, and the zone from
`zone_low` to `zone_high` in which all ratios fit. Traders call it the potential reversal zone.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode harmonic --config '{"pattern_types":["gartley","bat","crab"],"ratio_tolerance":0.04}'
```

`ratio_tolerance` is how far a ratio may be off (0.06 by default), `stop_buffer_atr` the room
before a pattern is void (0.5), and `swing_atr` the size of the smallest leg (3).

### Elliott Waves

Elliott theory reads a trend as five waves and the move against it as three. This mode looks
for both shapes among the same swings as harmonic mode and tells you where each one started and
ended.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H4 --mode elliott --lookback 300
```

Without `--timeframe` it scans H1, H4 and D1 and shows the newest count of each. A row reads
like this:

```
name,direction,status,start_date,start_price,end_date,end_price,bars_since_confirmation
Impulse,down,confirmed,"2026-11-04T12:00Z",1.12729,"2026-12-04T12:00Z",1.07898,75
```

| Word | Meaning |
|------|---------|
| **Impulse** | Five waves. Wave 2 takes back only part of wave 1, wave 3 is not the shortest, wave 4 stays out of the range of wave 1, and wave 5 makes a new extreme. Expect one in about 2,000 bars. |
| **Correction** | Three waves A, B and C: B takes back only part of A, and C ends beyond A. Expect one in about 130 bars. |
| `direction` | Where the waves run (`up` or `down`), not where the price goes next |
| `developing` | The last wave is still running, so its end can move |
| `confirmed` | The price has turned by at least one swing since the last point |
| `bars_since_confirmation` | How many bars ago that happened |

The smallest wave is three ATR long. The size is a percentage, so that the waves of a market that
has doubled stay comparable; `atr` and `swing_size` give both sizes at the last price. To count
larger or smaller waves, change it: `--config '{"swing_atr": 5}'`. Every wave lasts at least 5
bars and a whole count at most 250 (`max_pattern_span_bars`).
`--detail full` adds each turning point with its price and the time at which it was confirmed:
0 to 5 for an impulse, S (the start), A, B and C for a correction.

**What to expect.** A count describes what happened. We followed 6,141 newly confirmed counts
on 13 markets from M5 to D1: 20 bars later the price had gone the way of the count in 49.8% of
them, as if by a coin. Use the start and end prices as reference levels, not as a forecast.

The mode counts waves of one size. It does not look for waves inside waves, and it names no
current wave and no next target.

**For backtests:** the swing size comes from all bars of the window, so later bars can change an
older count. A request that ends at the bar that confirmed a count finds the same one in about
three of four cases. So ask again with `--end` for every point in time instead of using
`confirmation_date`.

### Fractal Levels

A fractal is a high that tops the two bars before and after it, or a low that undercuts them.
Bill Williams made them popular, and many traders use them as support and resistance. This mode
finds the same points as the Fractals indicator of MetaTrader and shows the nearest ones that
the price has not closed beyond.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --lookback 300
```

The rows show the levels above the price and then those below it, nearest first:

```
name,status,level_price,distance_atr,date,bars_since_confirmation
resistance,active,1.07035,2.2,"2026-12-23T01:00Z",3
support,active,1.06748,0.4,"2026-12-22T08:00Z",20
```

| Field | Meaning |
|-------|---------|
| `name` | `resistance` is a high above the price, `support` a low below it |
| `distance_atr` | Distance from the last close (`current_price`) in average bar ranges ([ATR](../GLOSSARY.md#atr-average-true-range)) |
| `date` | The bar that made the high or low |
| `bars_since_confirmation` | Bars since the two bars to its right had closed. Nobody could know the level before that. |
| `status` | `active` until a bar closes beyond the level, then `broken` |

`--top-k` is the number of levels on each side, 3 by default. `broken_levels_hidden` counts the
levels that are already broken. `--include-completed true` adds the latest of them with
`breakout_date`, the close of the bar that broke them.

**What to expect.** A fractal holds no better than any other price. We followed 168,920 levels
on 13 markets from M5 to D1. Only the distance mattered, and a price at the same distance on the
other side, where nothing had happened, was crossed just as often:

| Distance from the price | Crossed by a close within 20 bars |
|-------------------------|-----------------------------------|
| up to 0.5 ATR | 78% |
| 0.5 to 1 ATR | 67% |
| 1 to 1.5 ATR | 55% |
| 1.5 to 2 ATR | 46% |
| 2 to 3 ATR | 35% |
| more than 3 ATR | 22% |

Settings: `left_bars` and `right_bars` set how many neighbours a high or low has to top.
`breakout_basis=high_low` counts a level as broken as soon as the price passes it, without
waiting for a close. `volume_profile=true` compares the levels with a
[volume profile](../LEVELS.md) and names the volume level next to each of them.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --config '{"left_bars":3,"right_bars":3}'
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | `candlestick` | Pattern type: all, candlestick, classic, harmonic, fractal, elliott |
| `--lookback` | 150 | How many bars are searched. `mode=all` needs at least 150 and reads that many of every timeframe. Chart patterns need at least 100, and only the newest 1,500 are searched for them (`max_bars`). |
| `--robust-only` | false | Search only well-known candlestick patterns of two bars or more. Candlestick and all modes only. |
| `--whitelist` | — | Comma-separated list of specific patterns |
| `--top-k` | `3` | How many rows summary, compact and standard show. `--detail full` returns all of them. In fractal mode it counts the levels on each side of the price. |
| `--last-n-bars` | — | Candlestick patterns only: search only the last bars |
| `--start`, `--end` | — | A time window. The newest `--lookback` bars in it are searched. If that leaves out its beginning, the answer warns, and `effective_start` names the first searched bar. |
| `--include-completed` | false | Also show chart patterns that broke out and fractal levels that are broken |
| `--config` | — | Settings of the detector, see the section of each mode |

Detector config is strict: a key that a mode does not know is an error. Candlestick mode has no
settings, so every key returns `unknown_config_key`.

In `mode=all`, un-namespaced config keys apply to every detector that has the
field. Nest under a section name to retune one detector, for example
`--config '{"harmonic": {"swing_atr": 4}}'`. An unknown key inside a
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
and adds a warning, because such results may repaint.
See [DENOISING.md](../DENOISING.md).

`--detail` decides how many rows and fields you see. `warnings` are always there.

### Filtering Patterns

**By age and length:** A chart pattern may be 250 bars long at most (`max_pattern_span_bars`), and
its break or last turning point at most half a year old, but 30 to 400 bars
(`max_pattern_age_bars`). Both are settings in `--config`.

**By name:**
```bash
mtdata-cli patterns_detect EURUSD --mode candlestick --whitelist "ENGULFING,HAMMER,DOJI"
```

Upper or lower case, blanks and a direction in front do not matter. Unknown names are skipped with
a warning. If none is known, the tool returns `error_code=unsupported_detector` and lists all names
in `valid_values.whitelist`.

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

### Analog-Based Targets

See how far similar stretches went before you choose a target:

```bash
mtdata-cli forecast_generate EURUSD --method analog --ci-alpha 0.2 --json
```

One in ten similar stretches ended above `upper_price`, and one in ten below `lower_price`.
The price can also touch a level on the way, so ask the [barrier tools](../BARRIER_FUNCTIONS.md)
how likely it is that a target is reached at all.

---

## Interpreting Results

### Pattern Detection

A pattern names what the last candles or swings look like. It is a way to describe a chart, not a
reason to expect a move: see "What to expect" in the section of each mode. Use it together with
levels, volatility and your own plan.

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
| Nearest fractal levels | `mtdata-cli patterns_detect EURUSD --mode fractal` |
| Analog forecast | `mtdata-cli forecast_generate EURUSD --method analog --ci-alpha 0.1` |

---

## See Also

- [../FORECAST.md](../FORECAST.md) — Price forecasting overview
- [../TECHNICAL_INDICATORS.md](../TECHNICAL_INDICATORS.md) — Technical indicators
- [../GLOSSARY.md](../GLOSSARY.md) — Term definitions
