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

## Bar Outliers

`outliers_detect` scores returns, volume, and high-low range with MAD, IQR, or z-scores.

```bash
mtdata-cli outliers_detect EURUSD --timeframe H1 --lookback 500 --score-fields return,volume,range --method mad --threshold 3.5 --json
```

Use `--detail full` to include field-level scores and OHLC values for each flagged bar.
If a field normally stays flat, its MAD or IQR can be zero. A spike still
appears in `unbounded_fields` and counts as an outlier. Its `score` is `null`
because there is no finite scale for measuring the spike.

## Volatility Term Structure

`volatility_term_structure` compares current realized volatility with its historical distribution across multiple rolling horizons.

Its `data_as_of` is the close of the last completed input candle; `last_bar_open`
identifies that candle's opening time. With an included forming candle,
`data_as_of_basis=forming_bar_snapshot` identifies the observation time instead.
Full output carries the same availability under `meta.time`; the analysis
window's `period_end` matches `data_as_of`, and `period_end_basis` states
whether that bound is a completed-bar close or a forming-bar snapshot.

```bash
mtdata-cli volatility_term_structure EURUSD --timeframe H1 --lookback 1000 --horizons 1,5,10,20,60 --percentiles 10,25,50,75,90 --json
```

By default values are annualized decimal volatility. Set `--annualize false` for per-bar decimal volatility.
Lookback must be at least 30 and strictly greater than the largest requested
horizon; the default 60-bar horizon therefore requires lookback of at least 61.
For intraday data, annualization multiplies the bars of a session by the sessions of
a year: 365 for symbols that have bars on Saturdays and Sundays, such as crypto, 260
for forex, and 252 for all others. The first two trade around the clock. For the
others, it takes the median number of bars that their complete UTC sessions have.
The response reports both inputs and the resulting basis.

## Typical Workflow

History defaults to bars closed by `--as-of` (or the current UTC instant).
`--include-incomplete true` includes and labels the current forming bar.
Historical partial-bar values cannot be recovered from completed OHLC history;
use completed bars for historical cutoffs inside a candle.

1. Run `outliers_detect` to identify data or event-driven anomalies.
2. Run `stationarity_test` on the exact transform intended for modeling.
3. Use `seasonality_detect` to propose candidate seasonal periods.
4. Use `volatility_term_structure` to place current risk in historical context.
