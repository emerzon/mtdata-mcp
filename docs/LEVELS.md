# Price levels

**Audience:** User

See **where price turned before**, the usual **pivot** prices of the day, and the
prices at which **most of the volume** traded. The four tools on this page only
read data.

**Dense terms:** [Pivot points](GLOSSARY.md#pivot-points) · [Support and resistance](GLOSSARY.md#support-and-resistance) · [Confluence](GLOSSARY.md#confluence) · [Volume profile (POC/VAH/VAL)](GLOSSARY.md#volume-profile-poc-vah-val)

**Related:** [Sample trade](SAMPLE-TRADE.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md)

## What levels can tell you

Levels are a map: they give prices a name, so that you can say "just below
yesterday's low" instead of "1.0684". They are not a signal. We tested all four
tools on 14 markets (currencies, indices, shares, and crypto). When price reached
a level, it turned back as often as at any other price at the same distance. So
no tool here ranks its levels, and none should be the only reason for a trade.

## Choosing a tool

| Tool | What it shows |
|------|---------------|
| [`support_resistance_levels`](#support_resistance_levels) | The nearest prices at which price turned before |
| [`pivot_compute_points`](#pivot_compute_points) | Formula prices from yesterday's high, low, and close, which many traders watch |
| [`volume_profile_levels`](#volume_profile_levels) | The prices at which most of the volume traded |
| [`confluence_levels`](#confluence_levels) | Where levels of different kinds lie close together |

All four accept `--detail compact|standard|full`. Compact answers with the
prices and where the current price stands; standard and full add details, which
each section names.

---

## `support_resistance_levels`

Shows the prices nearest to the current one at which price turned before:
`supports` below it, `resistances` above it, and `ranges` for a zone that
contains it.

```bash
mtdata-cli support_resistance_levels EURUSD --json
mtdata-cli support_resistance_levels EURUSD --timeframe auto --detail standard --json
```

**Read it as a map, not as a signal.** In a test on 14 markets from M5 to D1,
price came back to 94,000 levels. It turned back at 47.5% of them, and at 47.5%
of other prices at the same distance. Levels with many touches did no better,
and levels that had never been broken did a little worse (44%). So there is no
score, and levels are listed by their distance alone.

| Field | Meaning |
|-------|---------|
| `value` | The level: the median price of its touches. |
| `zone_low`, `zone_high` | The lowest and the highest touch. |
| `distance_pct`, `distance_atr` | Distance from `current_price`, in percent and in [ATR](GLOSSARY.md#atr-average-true-range), the usual size of one bar. |
| `touches`, `last_touch` | How often price turned there, and when it last did. Turns less than six bars apart count once. |
| `status` | `intact`: since the first touch, no bar has closed more than 0.15 ATR beyond the zone. `broken`: at least one has. `role_reversal`: price broke through and later turned there from the other side. |
| `crossings`, `last_crossing` | How often closes went through the zone, in either direction, and when they last did. |

A high or low counts once price has moved 1.3 ATR away from it, so later bars do
not move it. MetaTrader draws bars from bid prices, so levels and
`current_price` are bid prices too. The stop of a short trade is triggered by
the ask, which is one `spread` higher.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `timeframe` | `H1` | Bar timeframe, or `auto` to merge levels from M15, H1, H4, and D1. |
| `lookback` | `500` | Bars to search per timeframe: the newest ones inside the window. |
| `start` / `end` | — | Optional time window. `start` (e.g. `"1 month ago"`) leaves out older bars. Without an `end` the window runs until now and distances use the live price; with one they use the last close before it. |
| `tolerance_pct` | half an ATR | How far apart the touches of one level may be, in percent of the price. The default follows the symbol and the timeframe, and `tolerance` in the answer names it. `0` joins equal prices only. |
| `min_touches` | `2` | Touches that a level needs. If no level of a side has that many, the nearest turning point is shown with a warning. |
| `max_levels` | `4` | Levels to return on each side. |
| `max_distance_pct` | — | Leave out levels that are further away than this. |

With `timeframe=auto`, `source_timeframes` names the timeframes that show a
level. A turn that several of them show counts once, and a level is `intact` only
if all of them say so. `atr` and `tolerance` are those of H1 (`atr_timeframe`);
`--detail standard` lists the other ones.

`--detail standard` adds `first_touch`, the `side` of the level on which price
has closed since, and the settings of each merged timeframe. `--detail full`
adds [Fibonacci](https://en.wikipedia.org/wiki/Fibonacci_retracement) levels of
the latest swing that contains the price.

---

## `pivot_compute_points`

Computes pivot levels from the **last completed bar** on `timeframe`.

```bash
mtdata-cli pivot_compute_points EURUSD --timeframe D1 --json
mtdata-cli pivot_compute_points EURUSD --timeframe D1 --method camarilla --json
mtdata-cli pivot_compute_points EURUSD --timeframe D1 --end 2026-07-03T20:00:00Z --json
```

The answer starts with the live price and its `position`, such as
`between S1 and PP`. The levels follow from the highest to the lowest, each with
its distance from the price. `period` is the bar that they come from.

- `timeframe` defaults to `D1` because daily pivots are the common floor-trader convention.
- `end` / `as_of` asks for the pivots of an earlier moment. They come from the last
  bar that had closed by then, and distances start from its close.
- `method` selects one of `classic`, `fibonacci`, `camarilla`, `woodie`, `demark`.
  Omit it to compare all methods in a table with `--detail standard`/`full`;
  `--detail compact` returns the classic pivots only.
- If MetaTrader is still loading recent bars, the tool waits for them for a second
  and warns if a day is still missing.
- DeMark pivots depend on whether the bar closed above, below, or at its open.
  Its R1/S1 formulas are canonical; the returned `PP=X/4` is a common retail
  platform extension and is labeled `pivot_convention=retail_x_over_4_extension`.

Use `support_resistance_levels` for past turning points of the price.

---

## `volume_profile_levels`

Shows at which prices most of the volume traded.

```bash
mtdata-cli volume_profile_levels EURUSD --json
mtdata-cli volume_profile_levels EURUSD --timeframe H1 --lookback 168 --json
mtdata-cli volume_profile_levels EURUSD --start "1 day ago" --json
```

- `poc`, the point of control, is the price with the most volume.
- `val` and `vah` are the edges of the value area: the range around the point of
  control that holds 70% of the volume.
- `position` says whether the current price is inside, above, or below it.
- `window` is the period of the data. Without a window of your own it covers the
  last 240 one-minute bars, whenever they were, so the tool also answers at night
  and on weekends.

**Ticks or bars.** A tick is a single change of the quote. A profile from ticks is
exact, but busy symbols have hundreds of thousands of them per day. So the tool
looks at the one-minute bars first, which count their ticks. If the window is no
longer than a day and holds at most `max_ticks`, it loads them. Otherwise it
estimates the profile from the bars and splits the volume of each bar equally
between its low, close, and high. `profile_source` names what was used, and
`note` says why.

**What is counted.** Most currency brokers do not know the traded volume, only
the number of ticks. `volume_kind` tells which one you see.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `start` / `end` | — | Period of the profile. `start` cannot be combined with `timeframe`; `end` works with both and asks for a past moment. |
| `timeframe`, `lookback` | —, `200` | Cover this many complete bars of a timeframe. |
| `source` | `auto` | `ticks` or `m1_bars` makes the choice described above for you. |
| `price_source` | `mid` | Price of a tick: `mid` (between bid and ask), `bid`, `ask`, or `last`. One-minute bars hold bid prices. |
| `volume_source` | `auto` | What to count: `real_volume` or `tick_volume` of bars, or `volume_real`, `volume`, or `tick_count` of ticks. `auto` prefers traded volume. |
| `bucket_points`, `bucket_size`, `bucket_count` | about 100 buckets | Width of a price bucket in broker points or as a price, or the number of buckets. Pass one of them at most. |
| `max_buckets` | `120` | Buckets are made wider if there would be more. |
| `value_area_pct` | `70` | Share of the volume that the value area holds. |
| `max_tick_window_days` | `1` | For longer windows, `auto` uses bars. |
| `max_ticks` | `50000` | Most ticks to load. |
| `max_m1_bars` | `20000` | Most one-minute bars to load. |

`--detail standard` adds how much volume lies at the point of control and in the
value area, and the 50 buckets around the point of control. `--detail full` lists
all buckets.

---

## `confluence_levels`

Shows where levels of different kinds lie close together: pivots, past turning
points, and Fibonacci levels, and with `volume_profile_source` also a volume
profile. Such a place is called a zone.

```bash
mtdata-cli confluence_levels EURUSD --json
mtdata-cli confluence_levels EURUSD --min-source-families 3 --detail standard --json
```

**Agreement between levels says little.** Five pivot methods draw so many lines
that 82% of all prices within a day's usual range have a pivot within 0.15%.
When we moved the turning points and Fibonacci levels at random, 12.0 of 12.4
zones were still there. And in 45,000 cases on 14 markets price turned back at
50% of the zones, and at 50% of other prices, however many kinds of levels
agreed. So zones have no score and are listed by their distance.

Each zone has a `price` (its middle level), a `range` from its lowest to its
highest level, a `role` (`above` or `below` the price, or `inside` if the zone
contains it), `distance_pct`, the kinds of levels in it (`source_families`), and
their number (`record_count`). `--detail standard` lists the levels of each zone.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `pivot_timeframe` | `D1` | The last complete bar of this timeframe gives the pivots. |
| `pivot_method` | — | Use one pivot method (`classic`, `fibonacci`, …) instead of all five. |
| `sr_timeframe` | `auto` | Timeframe of the turning points; `auto` merges M15, H1, H4, and D1. |
| `lookback` | `500` | Bars per timeframe in which turning points are searched. |
| `start` / `end` | — | Optional time window, as for `support_resistance_levels`. |
| `min_touches` | `2` | How often price must have turned at a turning point. |
| `tolerance_pct` | `0.15` | Largest width of a zone, in percent of the price. |
| `tolerance_points` | — | The same in broker points; it replaces `tolerance_pct`. On five-digit EURUSD, 10 points are 0.0001. |
| `min_source_families` | `2` | How many kinds of levels a zone needs. `1` shows every group of levels. |
| `side` | `both` | `above` or `below` shows the zones on one side of the price only. |
| `max_levels` | `5` | Zones to return, the nearest ones. |
| `max_distance_pct` | — | Leave out zones that are further away than this. |
| `volume_profile_source` | `off` | `auto`, `ticks`, or `m1_bars` adds a volume profile of the same period. It is off by default because it loads many one-minute bars. |
| `volume_profile_max_tick_window_days`, `volume_profile_max_ticks`, `volume_profile_max_m1_bars` | `1`, `50000`, `20000` | Limits of that profile, as for `volume_profile_levels`. |

Use `support_resistance_levels` for the turning points alone.

---

## Using them together

1. `support_resistance_levels` with `--timeframe auto` for the prices around the
   current one at which price turned before.
2. `pivot_compute_points` for the pivots of the day.
3. `volume_profile_levels` to see whether price is inside or outside the range in
   which most of today's volume traded.

Then look at the [volatility](forecast/VOLATILITY.md): how far price usually moves
tells more about whether a target can be reached than the levels on the way.

## Good to know

- Bars, and so levels, are bid prices. A sell order fills at the bid, but the stop
  of a short trade is triggered by the ask, one spread higher.
- If there is no live quote, for example on weekends, the last quote or the last
  close stands in for the current price, whichever is newer. A warning says so, and
  `current_price_as_of` says from when it is.
- An `end` in the past answers as if it were that moment: no later bar and no live
  quote is used.
- Daily and longer bars follow the broker's day. Pivots, confluence, and
  `timeframe=auto` use them, so there a plain date such as `2026-07-03` needs
  `MT5_SERVER_TZ`. A time such as `2026-07-03T20:00:00Z` always works.
- If MetaTrader is still loading recent bars, the tools wait for a second. If bars
  are still missing then, a warning says so. Try again a few seconds later.

## See Also

- [TECHNICAL_INDICATORS.md](TECHNICAL_INDICATORS.md) — Indicator reference
- [forecast/PATTERN_SEARCH.md](forecast/PATTERN_SEARCH.md) — Pattern detection (can compare fractals with the volume profile)
- [GLOSSARY.md](GLOSSARY.md) — Term definitions
