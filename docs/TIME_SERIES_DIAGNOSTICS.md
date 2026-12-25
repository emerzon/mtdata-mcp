# Time-series diagnostics

**Audience:** User

**Read-only** health checks on recent candles *before* you forecast or size risk.

Plain idea: is this series stable enough to model, does it repeat on a clock, and are there wild bars you should know about? You do not need the test names to run the first command — each section says what to do with the answer.

**Dense terms:** [Stationarity](GLOSSARY.md#stationarity) · [ADF / KPSS / PP](GLOSSARY.md#stationarity-tests-adf-kpss-phillipsperron) · [Log return](GLOSSARY.md#log-return) · [Seasonality](GLOSSARY.md#autocorrelation--seasonality-periodogram) · [Outliers (MAD/IQR)](GLOSSARY.md#outlier-scores-mad-iqr-z-score) · [Volatility](GLOSSARY.md#volatility)

**Related:** [Forecasting](FORECAST.md) · [Temporal analysis](TEMPORAL.md) · [Volatility](forecast/VOLATILITY.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md)

## Stationarity

`stationarity_test` runs [ADF and KPSS](GLOSSARY.md#stationarity-tests-adf-kpss-phillipsperron) from `statsmodels`; Phillips–Perron is also available when the `arch` extra is installed.

```bash
mtdata-cli stationarity_test EURUSD --timeframe H1 --lookback 500 --target log_return --tests adf,kpss,pp --json
```

ADF and PP use a unit-root null hypothesis, while KPSS uses a stationarity null. The combined `conclusion` is `stationary`, `non_stationary`, `mixed`, or `inconclusive`.
The minimum lookback is 20 observations after preprocessing: return and
difference targets therefore require at least 21 input bars.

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

In the first hour, the US central bank announced its interest rate. The price ran 0.74% from low to high, and closed only
0.1% higher.

- `fields` says what was unusual, and `score` how much: how many standard deviations of ordinary bars it lies from the
  middle. Bars from 3.5 on are listed. `--threshold 5` lists fewer.
- `return_pct` is the move from the close before, `range_pct` the way from low to high.
- `outliers_total` and `outliers_pct` count all such bars. 4 to 8% are normal, because markets have more large moves than a
  bell curve.
- `session_gap` marks the first bar after a night, a weekend or a holiday. Its move contains everything that happened in
  between. On daily charts, an ordinary weekend does not count as a gap.

On charts below D1, a bar is compared with what is usual at its **time of day** (`time_of_day_adjusted`), learned from four
weeks of bars. Otherwise, half of the list would be the busy hours of every morning in New York.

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
  "horizon_bars": 20, "expected_move_pct": 0.338, "current_volatility": 0.05968, "per_bar_volatility": 0.0007554,
  "stability": "moderate", "percentile_rank": 69.0,
  "cone": {"p10": 0.03334, "p25": 0.0409, "p50": 0.05138, "p75": 0.06352, "p90": 0.07985},
  "effective_samples": 149
}
```

- **`expected_move_pct`** is how far the price usually moves in 20 bars if the market stays as lively as it was: 0.34%.
  Take this one for [stops and targets](BARRIER_FUNCTIONS.md) with `unit=pct`.
- **`percentile_rank`** says that 69% of the earlier stretches were calmer. So the market is a little livelier than usual.
- **`cone`** shows the same as volatilities: half of the stretches had less than 0.051, and one in ten more than 0.080.
- `current_volatility` is the [volatility](GLOSSARY.md#volatility) of these bars, scaled to a year: 0.0597 means 6%. It is
  comparable with other markets, and far too large for the stop of a trade. `per_bar_volatility` is not scaled.
- `effective_samples` counts the stretches that do not overlap. With fewer than 20, there is no rank and no cone.

On charts below D1, rank and cone allow for the **time of day** (`time_of_day_adjusted`). Nights are calm and the New York
morning is lively on every day. Without that, the last five hours would rank high at 11:00 and low at 19:00 in New York on
ordinary days.

### Deeper detail

- **History:** by default 50 times the longest horizon, and at least 1,000 bars. `--lookback` sets another length,
  `--horizons 1,12,24` other horizons, and `--percentiles` other levels of the cone.
- **Scaling to a year:** `--annualize false` leaves it out. For charts below D1, it multiplies the bars of a session by the
  sessions of a year: 365 for symbols that also trade on weekends, such as crypto, 260 for forex, and 252 for all others.
  The first two trade around the clock. For the others, it takes the median number of bars that their complete UTC sessions
  have. `annualization_basis` says which one applies.
- **Time of the data:** `data_as_of` is the close of the last bar, and `last_bar_open` says when it opened. With
  `--include-incomplete true`, `data_as_of` is the time of the answer, and `data_as_of_basis` is `forming_bar_snapshot`.

## Typical Workflow

History defaults to bars closed by `--as-of` (or the current UTC instant).
`--include-incomplete true` includes and labels the current forming bar.
Historical partial-bar values cannot be recovered from completed OHLC history;
use completed bars for historical cutoffs inside a candle.

1. Run `outliers_detect` to identify data or event-driven anomalies.
2. Run `stationarity_test` on the exact transform intended for modeling.
3. Use `seasonality_detect` to propose candidate seasonal periods.
4. Use `volatility_term_structure` to place current risk in historical context.
