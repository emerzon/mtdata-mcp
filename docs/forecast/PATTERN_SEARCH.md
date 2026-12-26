# Pattern detection and similarity search

**Audience:** User

Two ways to compare the chart with something you know:

1. **Pattern detection** names the shapes that traders look for, from single candles to Elliott waves
2. **Analog search** finds past stretches that look like *now*, and shows what happened next

Patterns describe a chart, they do not predict it: in our tests, no kind of pattern told the next move better than a
coin. Use them to find prices worth watching, together with regime, volatility and risk tools.

**Related:** [Forecasting](../FORECAST.md) · [Indicators](../TECHNICAL_INDICATORS.md) · [Glossary](../GLOSSARY.md) · [Levels](../LEVELS.md)

---

## Pattern detection (`patterns_detect`)

```bash
mtdata-cli patterns_detect EURUSD --mode classic
```

`--mode` chooses the kind of pattern:

| Mode | What it finds |
|------|---------------|
| `candlestick` | Names for one to five candles in a row, such as a hammer. This is the default. |
| `classic` | Chart patterns: double tops, triangles, flags, trend lines and the like |
| `harmonic` | Zigzags with Fibonacci ratios, such as ABCD and Gartley |
| `elliott` | Impulses of five waves and corrections of three |
| `fractal` | The nearest highs and lows that top their neighbours, as resistance and support |
| `all` | All of these, on five timeframes |

### Read the table

Every mode answers with the same kind of table, the latest pattern first:

```
last_close: 1.12256
n_patterns: 3
patterns[3]{name,direction,status,start_date,end_date,age_bars,trigger_price,support,distance_bar_ranges,target_price,invalidation_price}:
  Ascending Support Line,bearish,broke down 2 bars ago,"2026-10-14T15:00Z","2026-10-19T07:00Z",29,null,1.12175,0.7,null,null
  Double Bottom,bullish,forming,"2026-10-18T21:00Z","2026-10-19T07:00Z",29,1.12347,null,0.8,1.12887,1.11748
  Head and Shoulders,bearish,forming,"2026-10-15T02:00Z","2026-10-19T04:00Z",32,1.11714,null,4.5,1.10853,1.12407
first_bar: "2026-10-12T07:00Z"
last_bar: "2026-10-20T12:00Z"
searched_bars: 150
usual_bar_range: 0.00119
```

| Field | Meaning |
|-------|---------|
| `last_close` | The newest price. All distances run from it. |
| `n_patterns` | How many patterns there are. If the table shows fewer, `patterns_shown` tells how many. |
| `hidden_patterns` | How many more broke a while ago or are far from the price. `--include-completed true` lists them. |
| `direction` | What textbooks expect: `bullish` is up, `bearish` is down, `neutral` is neither. After a break it is the direction of the break. |
| `status` | What became of the pattern so far. The section of each mode explains the words. |
| `start_date`, `end_date` | When the first and the last bar of the pattern opened. All times are UTC. |
| `age_bars` | Bars since the last one. 0 is the latest closed bar. |
| `distance_bar_ranges` | How far the price is from the one that matters, counted in `usual_bar_range`. 1 is as far as a usual bar reaches from its low to its high. |
| `first_bar`, `last_bar`, `searched_bars` | The bars whose patterns are listed |
| `usual_bar_range` | The usual range of a bar as a price: the median [ATR(14)](../GLOSSARY.md#atr-average-true-range) of the latest 300 bars. The `atr` of [`support_resistance_levels`](../LEVELS.md) is that of the last bars, which can be half or twice as much. On this page, ATR always means the usual one |

`null` means that a column has nothing to say about this pattern. The answer counts closed bars only, and all prices
are real ones.

A break is news for five bars. Then the pattern is hidden, so that you do not take an old break for a fresh one. A
single trend line is hidden, too, while the price is more than 2 ATR away from it.

### Choose what you see

| You want | Add |
|----------|-----|
| Another timeframe than H1 | `--timeframe M15` |
| More rows than three | `--top-k 10` |
| Only the last few bars | `--lookback 5` |
| The patterns since a date | `--start 2026-12-01` |
| The chart as it was at some time | `--end "2026-10-20 13:00"` |
| Old breaks and distant lines, too | `--include-completed true` |
| Every pattern with its turning points | `--detail full`. With `--mode all`, that shows the first 20 of each mode; add `--top-k` for more |

`--lookback` says how many bars ago a pattern may have ended or broken, 150 by default. It changes nothing else. The
search always sees 300 bars more, so the same chart has the same patterns whatever the number.

### All modes at once

```bash
mtdata-cli patterns_detect EURUSD --mode all
```

This searches M30, H1, H4, D1 and W1 with every mode. The table then names mode and timeframe of each pattern, and
shows the first three of each mode, so the answer stays on one page. Four of its rows:

```
patterns[19]{mode,timeframe,name,direction,status,start_date,end_date,age_bars,start_price,end_price,level_price,trigger_price,distance_bar_ranges,target_price,invalidation_price}:
  candlestick,H1,HARAMI,bullish,null,"2026-12-22T12:00Z","2026-12-22T13:00Z",0,null,1.06953,null,null,null,null,null
  fractal,H1,resistance,null,active,null,"2026-12-22T10:00Z",3,null,null,1.07196,null,1.7,null,null
  classic,M30,Double Top,bearish,forming,"2026-12-21T14:30Z","2026-12-22T10:00Z",8,null,null,null,1.06748,3.3,1.063,1.07234
  elliott,M30,Correction,up,confirmed,"2026-12-18T21:30Z","2026-12-22T10:00Z",8,1.06638,1.07196,null,null,null,null,null
```

A second table counts the patterns of each timeframe:

```
timeframes[5]{timeframe,candlestick,classic,harmonic,elliott,fractal,first_bar,last_bar,searched_bars,usual_bar_range}:
  M30,158,3,0,1,9,"2026-12-17T11:30Z","2026-12-22T14:00Z",150,0.000762
  H1,156,1,2,2,11,"2026-12-14T08:00Z","2026-12-22T13:00Z",150,0.00114
  ...
```

`--detail summary` leaves out the patterns and keeps the counts. With `--timeframe H4` you get all modes of one
timeframe.

If a part of the scan fails, for example because the broker has no weekly bars, you still get the others. The answer
then has `partial_failure: true`, and `failed_items` names the timeframe and the reason, and the mode if only this one
failed. Add `--allow-partial false` if you would rather have an error.

### Candlestick Patterns

Names for the shape of one to five candles in a row. The names come from the library
pandas-ta-classic, which finds the same patterns as TA-Lib.

```bash
mtdata-cli patterns_detect EURUSD --mode candlestick
```

```
n_patterns: 156
patterns_shown: 3
patterns[3]{name,direction,start_date,end_date,age_bars,end_price}:
  HARAMI,bullish,"2026-12-22T12:00Z","2026-12-22T13:00Z",0,1.06953
  CLOSINGMARUBOZU,neutral,"2026-12-22T12:00Z","2026-12-22T12:00Z",1,1.06904
  SPINNINGTOP,neutral,"2026-12-22T11:00Z","2026-12-22T11:00Z",2,1.06987
```

`end_price` is the close of the last candle. Most of the time you want the last few candles only, or only certain
names:

```bash
mtdata-cli patterns_detect EURUSD --mode candlestick --lookback 5 --robust-only true
mtdata-cli patterns_detect EURUSD --mode candlestick --whitelist "ENGULFING,HAMMER,DOJI"
```

`--robust-only` searches the well-known patterns of two candles or more: ENGULFING, HARAMI, 3INSIDE, 3OUTSIDE,
MORNINGSTAR, EVENINGSTAR, PIERCING, DARKCLOUDCOVER, INSIDE and HIKKAKE. In `--whitelist`, upper or lower case,
blanks and a direction in front do not matter. Unknown names are skipped with a warning. If none is known, you get an
error with all valid names.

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
mtdata-cli patterns_detect EURUSD --mode classic
```

The example under [Read the table](#read-the-table) comes from this mode. A support line gave way two bars ago. The
price is 0.8 ATR below 1.12347, where a double bottom would be complete, and 4.5 ATR above 1.11714, where a head and
shoulders would be.

| Field | Meaning |
|-------|---------|
| `end_date` | The last turning point. The pattern itself goes on until it breaks. |
| `trigger_price` | The price that has to give way. Of a double top it is the low between the two tops. A close more than half an ATR beyond it completes the pattern. |
| `support`, `resistance` | Channels, rectangles and single lines can break either way, so they have the prices of their lines instead: at the latest bar, or at the bar that broke them |
| `distance_bar_ranges` | From the last close to the trigger or to the nearest line |
| `target_price` | As far beyond the trigger as the pattern is high, or as the first move of a flag is long. Chart books call it the measured move. |
| `invalidation_price` | Here the shape is void. That is half an ATR beyond the tops, the right shoulder, the turn of a rounding or the line on the other side. The handle of a cup may give back half of the cup. |

| Status | Meaning |
|--------|---------|
| `forming` | No close has broken the pattern yet |
| `broke up 2 bars ago` | A close has broken it, here on the upper side. `breakout_date` (with `--detail full`) is when that bar closed. |
| `..., target reached` | After the break the price has touched the target |
| `..., invalidated` | The price came back first: it touched the invalidation price, or closed on the old side of the line that had broken |

With `--include-completed true` you also see breaks that are older than five bars: lines and the shapes made of lines
for 8 bars after the break, the others as far back as `--lookback` reaches.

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
| Double tops and bottoms | 20% | 49% | 63% | 63% |
| Single lines | 17% | 51% | — | — |
| Triangles and wedges | 4% | 50% | 37% | 37% |
| Triple tops and bottoms | 3% | 49% | 65% | 62% |
| Channels and rectangles | 3% | 53% | 58% | 58% |
| Flags and pennants | 2% | 51% | 29% | 27% |
| Cups and roundings | 2% | 46% | 60% | 57% |
| Heads and shoulders | 2% | 49% | 47% | 45% |
| Broadening formations | 2% | 49% | 62% | 58% |

The rarer patterns broke only 100 to 600 times each, so a difference of 3 points there is luck. The
row of the flags is about 2,597 breaks from a larger sample.

Do not wonder about an empty table: 45% of the requests show a pattern. Chance makes such shapes, too. The same bars
in random order showed one in 44% of the requests.

**Settings** go into `--config`:

- `swing_atr` is the size of the smallest swing (3). A larger number finds larger shapes.
  `native_multiscale=true` searches with several sizes at once and names in
  `native_scale_factors` which of them found the pattern.
- `max_pattern_span_bars` is how many bars a pattern may be long (250).
- `scan_historical=true` also lists the patterns of the past. Each has the state that it reached in
  the end, or `expired` if it never broke. Add `--include-completed true`. It can search 1,500 bars
  at once and needs 10 to 20 seconds for 1,000.

**For backtests:** a scan of the past looks at every bar with nothing but the bars before it.
`confirmation_date` (with `--detail full`) is the close of the bar that first showed the pattern,
and `breakout_date` the close of the bar that showed its break. Act at the later one of both: the
average bar range changes a little with every bar, so one of seven patterns that break shows up
only afterwards. All points of a row were known when the pattern broke.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode classic --lookback 1000 --config '{"scan_historical":true}' --include-completed true --detail full
```

**A second engine.** If you have installed the library
[stock-pattern](../SETUP.md#5-manual-stock-pattern-installation), `--engine stock_pattern` searches with it, and
`--ensemble true` with both. `source_engines` then names who found a pattern, and those that both found come first.
Do not expect much more: in 176 searches the library found 72 trend lines and seven other shapes. Its rows have no
prices. `--detail full` shows what it reports, under `details`. If you also use `--denoise`, those numbers come from the
smoothed prices.

### Harmonic Patterns

Harmonic patterns are zigzags whose legs have certain length ratios, mostly Fibonacci numbers.
Textbooks expect the price to turn at the last point, which is called D in most of them. The
legs are the larger swings of the chart: moves of at least three average bar ranges
([ATR](../GLOSSARY.md#atr-average-true-range)) that last five bars or more.

```bash
mtdata-cli patterns_detect EURUSD --mode harmonic
```

Open patterns come first, then the finished ones, each latest first:

```
patterns[2]{name,direction,status,start_date,end_date,age_bars,end_price,target_price,target_distance_bar_ranges,invalidation_price,invalidation_distance_bar_ranges}:
  ABCD,bearish,unconfirmed,"2026-10-29T13:00Z","2026-11-02T09:00Z",1,1.1237,1.11986,0.4,1.12428,3.5
  Shark,bearish,target reached,"2026-10-26T02:00Z","2026-10-30T01:00Z",32,1.12147,1.11727,null,1.12324,null
```

| Field | Meaning |
|-------|---------|
| `direction` | The turn that textbooks expect at the last point. `bullish` is a turn upwards. |
| `end_price` | Price of the last point. Only later bars prove that it was the extreme, so nobody can trade there. |
| `target_price` | Here the price has taken back 38.2% of the last leg |
| `invalidation_price` | Half an ATR beyond the pattern. Here the shape is void. |
| `target_distance_bar_ranges`, `invalidation_distance_bar_ranges` | How far both prices are from the last close, in `usual_bar_range` |

| Status | Meaning |
|--------|---------|
| `unconfirmed` | The last point is the latest extreme, so it can still move |
| `completed` | The price has turned by at least one swing since, and has touched neither price |
| `target reached`, `invalidated` | The price that was touched first |

`target reached` does not mean that a trade would have worked. The first target is so close to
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
mtdata-cli patterns_detect EURUSD --mode elliott
```

Without `--timeframe` it scans H1, H4 and D1 and shows the newest count of each:

```
patterns[3]{timeframe,name,direction,status,start_date,end_date,age_bars,start_price,end_price}:
  D1,Correction,down,developing,"2026-04-16T21:00Z","2026-12-15T22:00Z",3,1.18491,1.06629
  H1,Correction,down,confirmed,"2026-12-11T10:00Z","2026-12-16T18:00Z",91,1.08498,1.06629
  H4,Impulse,down,confirmed,"2026-11-04T10:00Z","2026-12-04T10:00Z",72,1.12729,1.07898
```

| Word | Meaning |
|------|---------|
| **Impulse** | Five waves. Wave 2 takes back only part of wave 1, wave 3 is not the shortest, wave 4 stays out of the range of wave 1, and wave 5 makes a new extreme. Expect one in about 1,400 bars. |
| **Correction** | Three waves A, B and C: B takes back only part of A, and C ends beyond A. Expect one in about 100 bars. |
| `direction` | Where the waves ran (`up` or `down`), not where the price goes next |
| `developing` | The last wave is still running, so its end can move |
| `confirmed` | The price has turned by at least one swing since the last point |

The smallest wave is three ATR long. The size is a percentage, so that the waves of a market that
has doubled stay comparable. To count larger or smaller waves, change it:
`--config '{"swing_atr": 5}'`. Every wave lasts at least 5 bars and a whole count at most 250
(`max_pattern_span_bars`). `scan_timeframes` names other timeframes to scan, such as `["H4","D1","W1"]`.
`--detail full` adds each turning point with its price and the time at which it was confirmed:
0 to 5 for an impulse, S (the start), A, B and C for a correction.

**What to expect.** A count describes what happened. We followed 6,141 newly confirmed counts
on 13 markets from M5 to D1: 20 bars later the price had gone the way of the count in 49.8% of
them, as if by a coin. Use the start and end prices as reference levels, not as a forecast.

The mode counts waves of one size. It does not look for waves inside waves, and it names no
current wave and no next target.

**For backtests:** the swing size comes from the newest 300 bars, so later bars can change an
older count. One of four confirmed counts was not there yet at its `confirmation_date`, and the same
goes for harmonic patterns. So ask again with `--end` for every point in time.

### Fractal Levels

A fractal is a high that tops the two bars before and after it, or a low that undercuts them.
Bill Williams made them popular, and many traders use them as support and resistance. This mode
finds the same points as the Fractals indicator of MetaTrader and shows the nearest ones that
the price has not closed beyond.

```bash
mtdata-cli patterns_detect EURUSD --mode fractal
```

The rows show the levels above the price and then those below it, nearest first, and at the end
those that broke within the last five bars:

```
patterns[6]{name,status,end_date,age_bars,level_price,distance_bar_ranges}:
  resistance,active,"2026-12-21T14:00Z",23,1.07184,2
  resistance,active,"2026-12-22T10:00Z",3,1.07196,2.1
  resistance,active,"2026-12-18T10:00Z",51,1.0728,2.9
  support,active,"2026-12-22T06:00Z",7,1.06748,1.8
  support,active,"2026-12-21T08:00Z",29,1.0669,2.3
  support,active,"2026-12-18T21:00Z",40,1.06638,2.8
```

| Field | Meaning |
|-------|---------|
| `name` | `resistance` is a high above the price, `support` a low below it |
| `status` | `active` until a bar closes beyond the level, then for example `broke up 2 bars ago` |
| `end_date` | The bar that made the high or low. Nobody could know the level before two more bars had closed. |
| `level_price`, `distance_bar_ranges` | The level, and how far it is from the last close |

`--top-k` is the number of levels on each side of the price, and of recent breaks. Highs and lows from before the last
150 bars are not listed. If older ones matter to you, look further back, for example with `--lookback 1000`.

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
waiting for a close.

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --config '{"left_bars":3,"right_bars":3}'
```

`volume_profile=true` compares the levels with a [volume profile](../LEVELS.md#volume_profile_levels) of the last four
hours, or of the time since `--start`. `volume_profile_level` names the volume level within 25 points of a fractal
(`volume_profile_tolerance_points`).

### Smooth the prices first

`--denoise` smooths the prices before the search, for example with `--denoise ema`. It decides only
which shapes are found: small wiggles disappear, so there are fewer swings and other candles. All
prices, breaks and distances in the answer come from the real bars, and `effective_denoise` names
the filter.

Patterns need all four prices of a bar, so leave out `columns`, or write `ohlc`. If a filter
fails, you get an error instead of patterns of other prices. Zero-phase filters look at later
bars, too, so older patterns can change with every new bar. The answer warns about that. See
[DENOISING.md](../DENOISING.md) for the filters.

### All parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | `candlestick` | What to search: candlestick, classic, harmonic, elliott, fractal or all |
| `--timeframe` | H1 | Elliott mode scans H1, H4 and D1 if you leave it out, and all modes M30, H1, H4, D1 and W1 |
| `--detail` | `compact` | `compact` shows the first rows, `summary` only counts, `full` adds the turning points and lists all patterns, or with `--mode all` the first 20 of each mode |
| `--top-k` | 3, or see `--detail` | Rows to show, with `--mode all` of each mode. In fractal mode it counts the levels on each side of the price. |
| `--lookback` | 150, or all bars since `--start` | How many bars ago a listed pattern may have ended or broken, at most 20,000 |
| `--start`, `--end` | — | List only the patterns of this period (UTC) |
| `--include-completed` | false | Also list breaks older than five bars and lines far from the price |
| `--robust-only` | false | Search only well-known candlestick patterns. For the modes candlestick and all. |
| `--whitelist` | — | Names of candlestick patterns, with commas. For candlestick mode. |
| `--denoise` | — | Smooth the prices before the search |
| `--config` | — | Settings of the search, see the section of each mode |
| `--engine` | `native` | `native`, `stock_pattern` or both with a comma. For classic mode. |
| `--ensemble` | false | Search with all engines. For classic mode. |
| `--include-series` | false | Add the closes and times of all analysed bars, for a chart of your own |
| `--series-time` | `string` | Times of this series: `string` or `epoch` (seconds since 1970) |
| `--allow-partial` | true | Keep what was found if a part of a scan fails |

Wrong settings are errors that name the valid ones, never silently replaced. Candlestick mode has no settings. With
`--mode all`, a setting counts for every mode that knows it. Put it below the name of a mode to reach only that one:
`--config '{"harmonic": {"swing_atr": 4}}'`. The volume profile, `scan_timeframes` and the settings of stock-pattern
work only in their own mode.

---

## Analog Forecasting

"History doesn't repeat, but it rhymes." An analog forecast looks for past stretches that
moved like the latest one, and shows what happened after them.

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method analog --ci-alpha 0.1
```

1. It takes the changes from bar to bar over the latest 32 bars, each compared with what is usual at
   its hour. So a price gap over night does not look like a wild move.
2. It compares them with every past stretch of the same length. Only the shape counts, not
   the price level or the size of the moves.
3. It keeps the 200 most similar stretches and scales what followed them to the size of
   the latest moves, and to the hours that lie ahead.
4. The forecast is the middle (median) of these outcomes, and the range shows how far apart
   they were.

### Read the answer

- `best_matches` lists the five most similar stretches with their first and last bar, so
  that you can look them up on a chart. `change_after_pct` is what the price did next.
- `similarity` goes from -1 (mirror image) over 0 (nothing in common) to 1 (same shape).
  Matches over 32 bars usually reach 0.3 to 0.6.
- `matches` tells how many past stretches the forecast is based on.
- A wide range means that similar stretches ended very differently, which is the usual case. It is a
  little worse than the [range of other methods](UNCERTAINTY.md#where-the-range-comes-from), by 4 to 6%.

### Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` | 32 | Bars of the latest stretch that past ones are compared with |
| `top_k` | 200 | Most similar past stretches to use |

The search covers the latest 5,000 bars, and 3,652 on daily charts: ten years of crypto, or 14 years
of markets that rest on weekends. Use `--lookback` for a longer or shorter history. At least 10 matches
are needed, and 20 for a 90% range.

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

## Quick Reference

| Task | Command |
|------|---------|
| Everything on five timeframes | `mtdata-cli patterns_detect EURUSD --mode all` |
| Candlestick patterns | `mtdata-cli patterns_detect EURUSD --mode candlestick` |
| Only the well-known ones | `mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true` |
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
