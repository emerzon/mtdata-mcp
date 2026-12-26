# Health checks for price history

**Audience:** User

Before you forecast a market or size a trade, it helps to know what kind of market it is. These four checks only read
bars. Start with the question that you have:

| Question | Tool |
|----------|------|
| Are there extreme bars, or errors in the history? | [`outliers_detect`](#which-bars-stand-out) |
| Is the market livelier than usual? | [`volatility_term_structure`](#is-the-market-livelier-than-usual) |
| Does anything repeat every day or week? | [`seasonality_detect`](#does-anything-repeat) |
| Does the price return to a mean, or does it wander? | [`stationarity_test`](#does-the-price-return-to-a-mean) |

**Dense terms:** [Volatility](GLOSSARY.md#volatility) · [Outlier scores](GLOSSARY.md#outlier-scores-mad-iqr-z-score) · [Autocorrelation](GLOSSARY.md#autocorrelation--seasonality-periodogram) · [Stationarity](GLOSSARY.md#stationarity) · [Log return](GLOSSARY.md#log-return)

**Related:** [When does a market move?](TEMPORAL.md) · [Volatility forecasts](forecast/VOLATILITY.md) · [Forecasting](FORECAST.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md)

All four use the newest closed bars. `--as-of 2026-12-01` ends the history at a past moment, and
`--include-incomplete true` adds the bar that is still forming.

---

## Which bars stand out?

`outliers_detect` lists bars with an unusually large move, a wide range from high to low, or a high volume. They are
often news, sometimes errors in the data, and they weigh heavily in every statistic.

```bash
mtdata-cli outliers_detect EURUSD --timeframe H1 --json
```

Two of its rows:

```json
[
  {"time": "2026-12-09T19:00:00Z", "score": 19.02, "fields": ["volume", "range"], "return_pct": 0.102, "range_pct": 0.737},
  {"time": "2026-12-10T14:00:00Z", "score": 6.09, "fields": ["return", "volume", "range"], "return_pct": -0.381, "range_pct": 0.397}
]
```

In the first of these hours, the US central bank announced its interest rate. The price ran 0.74% from low to high, and
closed only 0.1% higher.

- `fields` says what was unusual, and `score` how much: how many standard deviations of ordinary bars it lies from the
  middle. Bars from 3.5 on are listed. `--threshold 5` lists fewer.
- `return_pct` is the move from the close before, `range_pct` the way from low to high.
- `outliers_total` and `outliers_pct` count all such bars. Most markets have 2 to 10%, because large moves are more frequent
  than in a bell curve.
- `session_gap` marks the first bar after a night, a weekend or a holiday. Its move contains everything that happened in
  between. On daily charts, an ordinary weekend does not count as a gap.

On charts below D1, a bar is compared with what is usual at its **time of day** (`time_of_day_adjusted`), learned from at
least four weeks of bars. Otherwise, half of the list would be the busy hours of every morning in New York.

### Deeper detail

- `--score-fields return,range` leaves out the volume. `--lookback` says how many bars are checked, 500 by default, and
  `--limit` how many are listed.
- `--method` chooses how ordinary bars are measured: `mad` (default) and `iqr` ignore the extreme ones, `zscore` does not.
  See [outlier scores](GLOSSARY.md#outlier-scores-mad-iqr-z-score).
- `--detail full` adds the score of each field and the prices of the bar.
- If a field is nearly always the same, there is no usual difference. Then a bar that differs has no score (`null`), and
  `unbounded_fields` names the field.

## Is the market livelier than usual?

`volatility_term_structure` compares how much the price moved in the last 5, 10, 20 and 60 bars with all earlier stretches
of the same length:

```bash
mtdata-cli volatility_term_structure EURUSD --timeframe H1 --json
```

One of its rows, for the last 20 hours:

```json
{
  "horizon_bars": 20, "recent_move_pct": 0.338, "current_volatility": 0.05968, "per_bar_volatility": 0.0007554,
  "stability": "moderate", "percentile_rank": 69.0,
  "cone": {"p10": 0.03334, "p25": 0.0409, "p50": 0.05138, "p75": 0.06352, "p90": 0.07985},
  "effective_samples": 149
}
```

- **`recent_move_pct`** is how far the price usually goes in 20 bars at the pace of the last 20: 0.34%. It says nothing
  about the hours ahead. In the 10 hours after 02:00 in New York, when London wakes up, EURUSD moved almost twice as far as
  this number said. For [stops and targets](BARRIER_FUNCTIONS.md), ask
  [`forecast_volatility_estimate`](forecast/VOLATILITY.md), which knows the coming hours.
- **`percentile_rank`** says that 69% of the earlier stretches were calmer. So the market is a little livelier than usual.
- **`cone`** shows the same as volatilities: half of the stretches had less than 0.051, and one in ten more than 0.080.
- `current_volatility` is the [volatility](GLOSSARY.md#volatility) of these bars, scaled to a year: 0.0597 means 6%. It is
  comparable with other markets, and far too large for the stop of a trade. `per_bar_volatility` is not scaled.
- `effective_samples` counts the stretches that do not overlap. With fewer than 20, there is no rank and no cone.

On charts below D1, rank and cone allow for the **time of day** (`time_of_day_adjusted`). Nights are calm and the New York
morning is lively on every day. Without that, the last five hours would rank high at 11:00 and low at 19:00 in New York on
ordinary days. [`regime_detect`](forecast/REGIMES.md) compares with fewer bars (`compared_with`) and at any time of day. So
it can call the same bars volatile although they are usual for their hour.

### Deeper detail

- **History:** by default 50 times the longest horizon, and at least 1,000 bars. `--lookback` sets another length,
  `--horizons 1,12,24` other horizons, and `--percentiles` other levels of the cone.
- **Scaling to a year:** `--annualize false` leaves it out. For charts below D1, it multiplies the bars of a session by the
  sessions of a year: 365 for symbols that also trade on weekends, such as crypto, 260 for forex, and 252 for all others.
  The first two trade around the clock. For the others, it takes the median number of bars that their complete UTC sessions
  have. `annualization_basis` says which one applies.
- **Time of the data:** `data_as_of` is the close of the last bar, and `last_bar_open` says when it opened. With
  `--include-incomplete true`, `data_as_of` is the time of the answer, and `data_as_of_basis` is `forming_bar_snapshot`.

## Does anything repeat?

`seasonality_detect` looks for cycles: do prices, the size of their moves, or the volume repeat after a fixed number of
bars?

```bash
mtdata-cli seasonality_detect EURUSD --timeframe H1 --json
```

The `verdict` for EURUSD is typical: *Returns have no cycle beyond chance, but volatility has one of 24 bars (1 day).*
Prices do not rise every n-th hour. But a market wakes up and falls asleep at the same hours every day, so calm and lively
bars do repeat. [temporal_analyze](TEMPORAL.md) shows which hours these are.

Without `--target`, the tool searches the returns. You can also search `volatility` (the size of a move), `range` (from
high to low) or `volume`:

```bash
mtdata-cli seasonality_detect EURUSD --timeframe H1 --target volume --json
```

`items` lists the cycles that were found, the strongest one first:

| Field | Meaning |
|-------|---------|
| `period_bars`, `period_duration` | Length of the cycle. An index can need only 23 hourly bars for a day, because it pauses for an hour |
| `autocorrelation` | How alike two bars are that lie one cycle apart: 0 is unrelated, 1 is the same |
| `p_value` | How likely bars without a cycle would show one as clear as this. Only cycles below 0.05 are listed |
| `cycles_observed` | How many times the cycle fits into the bars |

If you miss a cycle that you expect, use a longer `--lookback`. On M15, 1,000 bars are only ten days, too few to tell a
daily rhythm from a market that happens to calm down.

**How it is tested:** the tool measures how strong waves of every length are (a *periodogram*), and asks with Fisher's test
whether one of them stands out from waves of similar length. Slow changes of volatility raise all long waves alike, so they
are not mistaken for a cycle. For returns, bars next to the widest spread of the day are left out: the
[bid](GLOSSARY.md#spread) falls when the spread widens and returns when it narrows, and that repeats every evening.

## Does the price return to a mean?

A series is [stationary](GLOSSARY.md#stationarity) if it keeps returning to the same level instead of wandering off. Every
idea to buy low and sell high rests on that.

```bash
mtdata-cli stationarity_test EURUSD --timeframe H1 --target log_price --json
```

The `verdict` for EURUSD is the usual one: *The price behaves like a random walk. Nothing here says that it returns to a
mean.* In our test on 14 markets, 70 of 84 price histories got it.

Without `--target`, the tool tests the changes from bar to bar (`log_return`), because most models work on them. These are
nearly always stationary. That is good for a model, but says nothing about the price: the steps of a random walk are
stationary, too.

| `conclusion` | What it means |
|--------------|---------------|
| `stationary` | All tests agree that the series returns to its mean. For a price, that is rare, and 2 in 100 random walks look like it by chance, or 5 in 100 if you use one test alone. Test earlier windows as well |
| `non_stationary` | All tests agree that it does not |
| `mixed` | The tests disagree, so this window settles nothing. For changes from bar to bar, a trend may have begun or ended |
| `inconclusive` | No test had enough bars or a valid result |

### Deeper detail

- **Three tests:** ADF and Phillips-Perron (`pp`) ask whether the series could be a random walk, and KPSS asks whether it
  could be stationary. So they check each other. `--tests adf,kpss` leaves one out. `pp` needs the Python package `arch`.
- **`p_value_bound`:** the p-values of KPSS come from a table that ends at 0.01 and 0.1. `>0.1` means that the real value is
  larger, so nothing speaks against a stationary series. ADF and Phillips-Perron give `<0.0001` where their own table ends.
- `--trend ct` allows for a straight trend around which the series may vary. `--significance 0.01` asks for clearer evidence.
- `--lookback` takes 500 bars by default and needs at least 21. Longer histories give clearer answers.
