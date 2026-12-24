# Price levels

**Audience:** User

Find **prices the market may care about** — formula pivots, retested support/resistance, multi-method confluence, and volume-profile value areas. All of these tools are **read-only** and exploratory: they map structure, they do not issue trade signals.

**Dense terms:** [Pivot points](GLOSSARY.md#pivot-points) · [Support and resistance](GLOSSARY.md#support-and-resistance) · [Confluence](GLOSSARY.md#confluence) · [Volume profile (POC/VAH/VAL)](GLOSSARY.md#volume-profile-poc-vah-val)

**Related:** [Sample trade](SAMPLE-TRADE.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md)

## Choosing a tool

| Tool | Source of levels | Use when you want… |
|------|------------------|--------------------|
| `pivot_compute_points` | Formula pivots from the last completed OHLC bar | Classic floor-trader PP/R/S targets for the session |
| `support_resistance_levels` | Historical retests and reactions | Data-driven levels the market actually respected |
| `confluence_levels` | Pivots + S/R + Fibonacci + volume profile combined | High-probability zones where several methods agree |
| `volume_profile_levels` | Traded volume distribution by price | POC / value area to frame fair-value and acceptance |

All four accept `--detail compact|standard|full`. Compact returns the nearest,
most actionable levels; `--detail full` returns the raw diagnostic
payload.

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
  bar that had closed by then, and distances start from its close. A plain date
  means the broker's day, so it needs `MT5_SERVER_TZ`.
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
level. A turn that several of them show counts once, a level is `intact` only if
all of them say so, and `atr` is the one of `atr_timeframe` (H1).

`--detail standard` adds `first_touch`, the `side` of the level on which price
has closed since, and the settings of each merged timeframe. `--detail full`
adds [Fibonacci](https://en.wikipedia.org/wiki/Fibonacci_retracement) levels of
the latest swing that contains the price.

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

## `volume_profile_levels`

Computes the volume-profile Point of Control (POC), Value Area High (VAH), and Value
Area Low (VAL) from bounded raw ticks or an M1-bar approximation.

```bash
# Window by calendar range
mtdata-cli volume_profile_levels EURUSD --start "1 day ago" --end "now" --source auto --price-source mid --bucket-points 10 --json

# Window by lookback on a timeframe
mtdata-cli volume_profile_levels EURUSD --timeframe H1 --lookback 168 --source auto --bucket-points 10 --json
```

Choose one window mode. A calendar `start` cannot be combined with
`timeframe` or `lookback`; `end` may anchor either mode.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `start` / `end` | — | Calendar window for the profile. |
| `timeframe` | — | When set without `lookback`, the window defaults to the latest 200 completed bars. |
| `lookback` | — | Completed `timeframe` bars to include. The window follows actual market bars, so closures and weekend gaps do not consume the lookback. |
| `source` | `auto` | `auto` uses bounded ticks for short windows and M1 bars for larger ones; force with `ticks` or `m1_bars`. |
| `price_source` | `mid` | Price used per tick: `mid`, `last`, `bid`, or `ask`. M1 input cannot preserve quote sides and reports `lch_equal_weight_proxy` (volume split equally across each bar's low, close, and high; open omitted). |
| `volume_source` | `auto` | `auto`, candle `real_volume`/`tick_volume`, tick-snapshot `volume_real`/`volume`, or `tick_count`. `tick_count` is broker/provider tick rows and is rejected with `--source m1_bars` (use `tick_volume` or `--source ticks`). Snapshot volume is counted only on MT5 trade-change flags. |
| `bucket_size` / `bucket_points` / `bucket_count` | — | Choose exactly one price-bucket control (absolute size, points, or a target bucket count). |
| `max_buckets` | `120` | Upper bound on buckets. |
| `value_area_pct` | `70.0` | Percentage of volume that defines the value area (`70` = 70%, the standard setting). |
| `reference_price` | — | Anchor for distance calculations (defaults to current price). |
| `max_tick_window_days` | `1` | Cap the tick window pulled. Natural relative windows within one second of the boundary count as in-budget; larger `auto` windows use M1 bars. |
| `max_ticks` | `50000` | Cap the number of ticks pulled. |
| `max_m1_bars` | `20000` | Cap the M1 bars pulled in approximation mode. |

**Output:** `poc`, `vah`, `val`, and a `value_area` summary. Timeframe-derived
queries also include `bar_window` with the resolved first open and last close.
`profile_source`, `source_decision`, and `volume_profile_accuracy` identify
whether `auto` used ticks or the M1 approximation and why. The top-level
`source` remains the standard structured MT5 broker-provenance object.
For latest timeframe-derived profiles, `data_stale` compares the completed
window endpoint with one requested bar period (and exposes that threshold as
`stale_after_seconds`); non-timeframe latest windows retain the five-minute
observation-age threshold. Explicit historical `start`/`end` queries set
`data_stale` to `null` (`freshness_applicability=historical_query`); judge
those windows by coverage, gaps, and truncation instead of wall-clock age.
`--detail full` adds the full `levels`
histogram. To request a week of ticks, explicitly set
`--max-tick-window-days 7` and an appropriate `--max-ticks` cap.

---

## Typical Workflow

1. `pivot_compute_points` — mark today's formula pivots and R/S targets.
2. `support_resistance_levels` — find the levels price has actually respected.
3. `volume_profile_levels` — frame fair value (POC) and acceptance (value area).
4. `confluence_levels` — surface zones where the methods above overlap, then trade
   plans around the highest-scoring, multi-family zones.

## Caveats

- Levels are descriptive analytics, not predictions or signals. Always confirm with
  price action and risk controls.
- Volume profile on FX usually falls back to tick count; treat `real_volume` as available
  only when your broker provides it.
- `auto` timeframe and `auto` source trade some precision for robustness; pin them
  explicitly for reproducible research.

## See Also

- [TECHNICAL_INDICATORS.md](TECHNICAL_INDICATORS.md) — Indicator reference
- [forecast/PATTERN_SEARCH.md](forecast/PATTERN_SEARCH.md) — Pattern detection (can opt in to volume-structure confluence)
- [GLOSSARY.md](GLOSSARY.md) — Term definitions
