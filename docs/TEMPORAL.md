# When does a market move?

**Audience:** User

Is EURUSD livelier at the London open than in the evening? Are Mondays different? `temporal_analyze` compares the
hours, trading sessions, weekdays or months of a symbol: how far its price usually moves then, how much is traded, and
how wide the [spread](GLOSSARY.md#spread) is.

It also checks an old hope, that the price *rises* at certain times. The answer says whether that is more than chance.
Mostly, it is not.

**Related:** [CLI](CLI.md) · [Glossary](GLOSSARY.md) · [Volatility](forecast/VOLATILITY.md) · [Diagnostics](TIME_SERIES_DIAGNOSTICS.md)

---

## Quick start

```bash
# Which hours are lively, and which are quiet?
mtdata-cli temporal_analyze EURUSD --timezone Europe/London --json

# Compare the weekdays
mtdata-cli temporal_analyze EURUSD --timeframe D1 --json
```

The first answer looks like this, with 3 of its 24 rows:

```json
{
  "symbol": "EURUSD",
  "timeframe": "H1",
  "group_by": "hour",
  "verdict": "No hour rose by more than chance explains. Only an average of about 0.025% would have stood out in this window.",
  "best": null,
  "most_active": "13:00",
  "quietest": "21:00",
  "groups": [
    {"group": "04:00", "days": 60, "avg_return_pct": 0.00169, "up_days_pct": 41.4, "volatility_pct": 0.0431,
     "avg_range_pct": 0.0711, "median_volume": 1160, "avg_spread_pct": 0.0},
    {"group": "13:00", "days": 60, "avg_return_pct": -0.033, "up_days_pct": 46.7, "volatility_pct": 0.135,
     "avg_range_pct": 0.19, "median_volume": 3770, "avg_spread_pct": 0.0},
    {"group": "22:00", "days": 49, "avg_return_pct": -0.0134, "up_days_pct": 22.9, "volatility_pct": 0.0318,
     "avg_range_pct": 0.0675, "median_volume": 254, "avg_spread_pct": 0.0146, "wide_spread": true}
  ],
  "timezone": "Europe/London"
}
```

## How to use it

- **Choose your hours.** `most_active` and `quietest` name the groups whose bars reach farthest and least from low to
  high. An hourly bar of 13:00 covers 0.19% here, almost three times as much as one of 04:00.
- **Set a sensible stop.** A stop that is closer than `avg_range_pct` is often hit by the ordinary back and forth of a
  single bar.
- **Stay away from rows with `wide_spread`.** Trading is most expensive then.
- **Do not trade `avg_return_pct`.** Read `verdict` first.

Ranges, volume and spreads repeat: in our test on 14 markets, the order of the hours by range or volume was nearly the
same from one window to the next. The order by return was not.

## Why there is hardly ever a best hour

Some hour always has the highest average. In a table of 24 hours, one of them looks good by luck alone. So `best` names
a group only if chance would hardly produce such an average (see [how it is judged](#how-returns-are-judged)). In 466
windows of 14 markets, that happened 28 times, and in the window after it, those groups rose by only a quarter as much.

One pattern looks convincing and is worth nothing. Charts show the *bid*, the price at which you can sell. When the
forex day ends at 17:00 in New York, brokers widen the spread for an hour: the bid falls, and it returns at 18:00. That
hour "rose" on 70 to 93% of all days, but whoever buys has to pay the wide spread. Rows marked `wide_spread` show such
hours and those next to them, and are never the best. If the bars of your broker hold no spread, the tool cannot tell, and
warns you.

---

## What to compare

| `--group-by` | Compares | Default for | Default window |
|--------------|----------|-------------|----------------|
| `hour` | Hours of the day | bars below D1 | as many bars as 60 days have around the clock |
| `session` | Asia, London, London and New York together, New York, and the rest | | the same |
| `dow` | Days of the week | D1 | the same for 210 days, at least 260 bars |
| `month` | Months | W1 and MN1 | the same for 730 days, at least 260 bars |
| `all` | All of them that fit the bars | | the same for 365 days, or 730 for D1 and longer |

No default window has more than 20,000 bars. For M1 that is about three weeks, too little to judge returns: use M5 or
longer bars, or a larger `--lookback`.

```bash
# Sessions of the last 60 trading days
mtdata-cli temporal_analyze EURUSD --group-by session --json

# Months need many years
mtdata-cli temporal_analyze US500 --timeframe D1 --group-by month --lookback 3000 --json
```

`--group-by all` puts all tables into one list, in which `dimension` names the table of a row, and `findings` has the
verdict of each. It leaves months out unless the window holds each of them twice.

## Look at a part only

```bash
# Only Mondays, by hour
mtdata-cli temporal_analyze EURUSD --group-by hour --day-of-week Mon --json

# Only January, by weekday
mtdata-cli temporal_analyze EURUSD --timeframe D1 --group-by dow --month Jan --lookback 2000 --json

# Only the morning in London
mtdata-cli temporal_analyze EURUSD --time-range "08:00-12:00" --timezone Europe/London --json
```

`--time-range` keeps the bars that open in the range, with its start and without its end. `22:00-02:00` crosses
midnight.

---

**Deeper detail** starts here.

## Fields

| Field | Meaning |
|-------|---------|
| `group` | Hour, session, weekday or month |
| `days` | Trading days on which the group had a price. For W1 and MN1, `bars` counts the weeks or months instead |
| `avg_return_pct` | Its average move per trading day, in percent |
| `up_days_pct` | On how many of these days it rose. Days without a change do not count |
| `volatility_pct` | Usual size of these moves (standard deviation) |
| `avg_range_pct` | Average distance from low to high of its *bars*, in percent |
| `median_volume` | Usual volume of its bars: half of them have more. Mostly the number of price changes, see `volume_source` |
| `avg_spread_pct` | Average of the lowest spread of each bar. You usually pay more |
| `wide_spread` | The spread is far wider than usual then, or right before or after |

`--detail standard` and `full` add `median_return_pct`, `bars`, `p_value` and, for months, `years`. They also have
`overall`, which describes all bars together by the trading day. `--detail summary` has the findings without the table.

## What a return contains

A return is the move of a group on one trading day, whatever the length of the bars. So an hour gives the same numbers
on M5 and on H1.

- **Hours and sessions** do not contain what happens while the market rests. After a pause of half an hour or more, a
  bar counts from its own open: a price jump over night does not belong to the first hour of a stock. The first bar of a
  forex week is left out, because it opens with a very wide spread.
- **Weekdays and months** count from close to close, with nights and weekends. The move over a weekend belongs to
  Monday. So the returns of all days add up to the change of the price. With `--time-range`, they contain only the chosen
  hours, and leave out the rest and wide spreads as hours do.

A bar belongs to the session of its middle. The hourly bar of 09:00 in New York is one of the time in which London and
New York are open, because stocks open at 09:30.

## Days and clocks

| Calendar | Symbols | A trading day ends |
|----------|---------|--------------------|
| `fx` | Currency pairs, metals, index and commodity CFDs | at 17:00 in New York, so Sunday evening belongs to Monday |
| `equity` | Stocks | at midnight of the broker's clock |
| `continuous_24_7` | Crypto | at midnight of `--timezone` |

`--session-calendar auto` chooses by the name of the symbol and its place in the broker's list. Months are those of the
trading day.

Hours follow `--timezone`. Without it, they follow `CLIENT_TZ` from your settings, or else the clock of the computer
that runs mtdata. `timezone_source` in the longer answers says which one it was.

## The window

| You pass | Bars |
|----------|------|
| nothing, or `--lookback` | the newest ones |
| `--end` | the newest ones that had closed by then |
| `--start` | all since then, until now |
| `--start` and `--lookback` | only so many after the start |
| `--start` and `--end` | all between them; `--lookback` has no effect |

One request can cover at most 100,000 bars.

## How returns are judged

Bars of one day belong together, so each group has one value per trading day: its move on that day. A one-sided t-test
asks how likely such an average would be if the true one were zero, and Holm's method allows for the number of groups.
`best` needs less than 5% after that. Groups with fewer than 20 trading days are not judged, nor are months that came up
in only one year. On past prices whose days got a random direction, 3 to 6% of the tables named a best group, as they
should.

## All parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | (required) | Trading symbol |
| `--timeframe` | `H1` | Length of the bars |
| `--group-by` | by the timeframe | `hour`, `session`, `dow`, `month` or `all` |
| `--lookback`, `--start`, `--end` | see above | The window |
| `--timezone` | `CLIENT_TZ`, else the computer's | Clock for hours, sessions and `--time-range` |
| `--day-of-week`, `--month`, `--time-range` | (none) | Filters |
| `--session-calendar` | `auto` | `fx`, `equity` or `continuous_24_7` |
| `--return-mode` | `pct` | `log` gives logarithmic returns |
| `--min-bars` | automatic | Leave out groups with fewer bars. By default, only stray weekend bars among weekdays. `0` keeps all |
| `--limit`, `--offset` | all rows | Pages of the table |

---

## See also

- [Volatility](forecast/VOLATILITY.md): how far the price may move from now on
- [Time-series diagnostics](TIME_SERIES_DIAGNOSTICS.md): cycles, outliers and more
- [Glossary](GLOSSARY.md)
