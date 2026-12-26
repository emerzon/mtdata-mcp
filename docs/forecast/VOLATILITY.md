# Estimate how far a price may move

**Audience:** User

Volatility is the usual size of a price's moves. It tells you whether a stop loss sits
outside the normal noise, whether a target is within reach, and how large a position
can be. `forecast_volatility_estimate` forecasts it for the next bars of a chart, and
its defaults suit most symbols and timeframes.

**Dense terms:** [Volatility](../GLOSSARY.md#volatility) · [EWMA](../GLOSSARY.md#ewma-exponentially-weighted-moving-average) · [GARCH](../GLOSSARY.md#garch-generalized-autoregressive-conditional-heteroskedasticity) · [HAR-RV](../GLOSSARY.md#har-rv-heterogeneous-autoregressive-realized-volatility) · [ATR](../GLOSSARY.md#atr-average-true-range)

**Related:** [Glossary](../GLOSSARY.md) · [Forecasting](../FORECAST.md) · [Barriers](../BARRIER_FUNCTIONS.md) · [Risk analytics](../TRADING_RISK.md)

---

## Quick start

How far may EURUSD move in the next 12 hours?

```bash
mtdata-cli forecast_volatility_estimate EURUSD --timeframe H1 --horizon 12
```

`--horizon` counts bars of the chosen timeframe. The first one is the bar that is
forming now, and all of it counts, also the part that is over.

---

## Read the answer

```
success: true
symbol: EURUSD
timeframe: H1
method: adaptive
horizon: 12
expected_move: 0.00196
last_price: 1.16534
volatility_horizon: 0.00168226
volatility_horizon_pct: 0.168226
volatility_per_bar: 0.000485625
volatility_annualized: 0.0321448
forecast_window:
  start: "2026-08-27T07:00Z"
  end: "2026-08-27T18:00Z"
data_as_of: "2026-08-27T07:00:00Z"
source.provider: mt5
```

| Field | Meaning | Here |
|-------|---------|------|
| `expected_move` | Usual size of the move over the whole horizon, up or down, in units of the price. This is the one you will need most often. | 0.00196, or about 20 [pips](../GLOSSARY.md#pip) |
| `volatility_horizon` | The same as a fraction of `last_price`. `volatility_horizon_pct` gives it in percent. | 0.17% |
| `volatility_per_bar` | Usual size of the move in one of the coming bars, as a fraction. | 0.05%, or about 6 pips |
| `volatility_annualized` | The present level scaled to a year, as a fraction. Good for comparing symbols. | 3.2% a year |
| `forecast_window` | Opening times of the first and the last bar of the horizon. | 07:00 to 18:00 UTC |

"Usual size" is one *standard deviation*. What does that mean in practice? We compared
62,000 past forecasts, for 15 symbols and horizons from two hours to a week, with what
the price then did:

| Distance from the price at the start | The price ended closer than this | The price touched a level at this distance, on one given side |
|--------------------------------------|----------------------------------|----------------------------------------------------|
| 1 × `expected_move` | 73% of the time | 28% |
| 1.5 × `expected_move` | | 12% |
| 2 × `expected_move` | 95% | 6% |
| 3 × `expected_move` | 99% | 1.5% |

The highest and the lowest price of the horizon were about 1.5 times
`expected_move` apart on average.

---

## Use it

### Stops and targets

The last column of the table above says how often a level is reached by noise alone. A
stop loss at 1 × `expected_move` is hit in more than one of four trades, whatever
the idea behind the trade. A target at 2 × is reached in time about once in 17 trades.

For the odds of a stop and a target together, use the
[barrier tools](../BARRIER_FUNCTIONS.md). They allow for volatility and the time of day
as well:

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12
```

### Position size

The more a symbol moves, the wider the stop, and the smaller the position for the same
risk:

```
Money at risk:          100
volatility_horizon_pct: 0.168
Stop distance:          1.5 × 0.168% = 0.25% of the price
Position value:         100 / 0.0025 = 40,000
```

`trade_risk_analyze` does this with the contract size and tick value of your broker.
See [Risk analytics](../TRADING_RISK.md).

### What it cannot know

The forecast is made from past prices. It does not know about a central bank decision
in an hour, or about tomorrow's holiday. Check the [event calendar](../NEWS.md) before
you rely on a quiet forecast.

---

## Why the default is a good choice

The default method is called `adaptive`. It averages the squared moves of at least the
last 2,000 bars and four weeks. The newest bars count most, and older ones fade
slowly. There is nothing to tune.

It also knows the clock. Most markets are quiet at some hours and busy at others, and
some have a gap after each night or weekend. The tool measures how much *this* symbol
usually moves at each hour. It judges past moves by that, and scales the forecast to
the hours that lie ahead. At 2 a.m., a forecast for the next three hours is therefore
lower than one for the London open. On a Friday evening, it expects the gap of a
weekend, which is larger than that of a night. Markets that never close, such as
crypto, are usually calmer on weekends. The forecast allows for that as well.

We compared the methods on 15 symbols (forex, an index, crypto and stocks) from M5 to
D1 bars, by forecasting past stretches and checking what followed. No other method was
clearly better than `adaptive`, neither alone nor in a mix. `har_rv`, `figarch` and
`egarch` came close. Averages over a fixed window, such as `rolling_std` and the
price-range methods, came last. The time of day mattered more than the choice of
method.

---

## Settings

You can change these for every method:

| Setting | Default | What it does |
|---------|---------|--------------|
| `--horizon` | `12` | Number of coming bars to cover |
| `--lookback` | 2,000 bars, and at least four weeks | Closed bars to learn from. Not for `har_rv`, which counts in days. |
| `--as-of` | now | Forecast from a moment in the past, using only what was known then |
| `--start`, `--end` | none | Learn from this period only. The forecast then starts after `--end`. An early start alone changes nothing: set `--lookback` as well to learn from more than the latest 2,000 bars. |
| `--denoise` | none | Smooth the prices first. Smoothed prices move less than real ones, so the result is too low. The answer reminds you of that. |
| `--params "time_of_day=no"` | `yes` | Ignore the clock and treat all hours alike |
| `--detail` | `compact` | `standard` adds the bars behind the estimate and the [yearly scaling](#yearly-numbers), `full` also the settings used and [fingerprints of the input](#check-exactly-what-went-in) |

Settings that belong to one method go into `--params`, as in
`--params "window=200 time_of_day=no"`. To list them with their defaults, run
`mtdata-cli forecast_list_methods --detail full --search-term ewma`.

---

## Other methods

| Method | Idea | Its own settings |
|--------|------|------------------|
| `adaptive` | Average of past moves that fades slowly with their age | none |
| `ewma` | Average that fades by a fixed percentage per bar, as in the RiskMetrics standard | `lambda_` (0.98) or `halflife` in bars |
| `rolling_std` | Plain standard deviation of the latest bars | `window` (100) |
| `parkinson`, `gk`, `rs`, `yang_zhang` | Estimates from the open, high, low and close of each bar, and the gap before it | `window` (100) |
| `realized_kernel` | Like `rolling_std`, but corrects in part for prices that bounce between bid and ask | `window` (150), `bandwidth` (1), `kernel` |
| `har_rv` | Mixes the volatility of the last hour, day, week, month and half-year, measured with short bars | `days` (180), `rv_timeframe`, `window_w` (5), `window_m` (22) |
| `garch`, `egarch`, `gjr_garch`, `figarch`, and `garch_t`, `egarch_t`, `gjr_garch_t` | Statistical models in which wild and calm phases come in clusters. Need the `arch` package. | `fit_bars` (2000), `p`, `q`, `o`, `mean`, `dist` (not for the `_t` variants) |
| `arima`, `sarima`, `ets`, `theta` | General forecasters that predict the size of the coming moves | their usual ones, and `--proxy` |
| `ensemble` | Average of several methods | `methods`, `aggregator`, `weights` |

```bash
# A mix of adaptive, har_rv and egarch
mtdata-cli forecast_volatility_estimate EURUSD --horizon 12 --method ensemble

# HAR-RV with a year of history
mtdata-cli forecast_volatility_estimate EURUSD --horizon 12 --method har_rv --params "days=365"

# The classic RiskMetrics average for daily bars
mtdata-cli forecast_volatility_estimate EURUSD --timeframe D1 --horizon 5 --method ewma --params "lambda_=0.94"
```

With `ewma`, a `lambda_` of 0.94 to 0.96 did best on daily bars in our tests. On shorter
bars, the default of 0.98 did better. `adaptive` needs no such choice.

To install `arch`, run `pip install -e ".[forecast-classical]"`.

To see whether another method works better for your symbol, test it on past prices. The
`recommendation` in the answer names it only if it was [reliably better](BACKTESTING.md#volatility)
than `adaptive`:

```bash
mtdata-cli forecast_backtest_run EURUSD --timeframe H1 --horizon 12 --quantity volatility --methods "har_rv garch ewma"
```

---

## Deeper detail

### Which bars are used

Only closed bars are used. `data_as_of` is the time at which the last of them closed,
and `last_price` is its closing price. The horizon starts right after it, so with an
`--as-of` in the middle of an H4 bar, that bar is the first one of the forecast.
`forecast_window` lists the first and last bar covered. It skips weekends, unless the
bars show that the symbol trades then. All methods share this window, including `har_rv`,
which measures with short bars but forecasts bars of the timeframe that you asked for.

Every return between neighbouring bars counts, including the jump over a night, a
weekend or a missing bar. Such jumps are part of the risk, so they are not left out.

Extreme moves count only in part. They may be a wrong price or a small
[stock split](../LIMITATIONS.md#operational-limits), and would otherwise raise forecasts for
months. A bar that contains a night or a weekend, as every D1 bar does, counts with at most
about nine times its usual size. Inside a session, the limit is 17 times, because news can
move prices that much. If an extreme move would have made this forecast at least a quarter
higher, `warnings` names the move and its time.

### The time of day

Each past bar is compared with others that opened at the same hour. The first bar after a
pause contains the price gap, so it is only compared with bars after a similar pause: a
break of minutes, a night, or a weekend. Hours are those of your broker's clock, on which
most sessions stay where they are when New York changes its clocks.

What lies ahead is read off the last four weeks, so breaks and weekends are where the symbol
has them. Forex, metals, and indices also rest on 25 December and 1 January, and the bar after
that contains the price gap over the holiday. If you ask on a weekend or on one of these days,
that is the next bar, also if the market had closed early.

A few weekends hardly show how large the next gap can get. So it counts for more than their
average: 1.6 times the variance after four weekends, and 1.2 times after sixteen.

This adjustment needs at least a week of history. On D1 bars it only allows for the calm
weekends of markets that never close, and on longer bars it has no effect.
If it was not made for bars shorter than a day, the answer says `time_of_day_adjusted: false`.

### Yearly numbers

`volatility_annualized` is the volatility of an average bar × √`bars_per_year`.
It does not depend on the hour at which you ask. The [barrier tools](../BARRIER_FUNCTIONS.md#trend-and-volatility)
take it as `sigma`, and allow for the coming hours themselves. `standard` and `full` answers
show the scaling. They also include `volatility_horizon_annualized`, which scales the coming
bars instead, so it is lower before a quiet night. Do not pass that one on as `sigma`.

`annualization_basis` names the calendar behind `bars_per_year`: 365 days for crypto and
all others that have bars on Saturdays and Sundays, 260 weekdays for forex, and 252
trading days for stocks and indices. For symbols with trading sessions, the number of bars
per day is counted from the bars.
`252_trading_days_assumed_24h` means that there were too few bars to count.

### HAR-RV

`har_rv` measures variance with short bars: M5 by default, M15 for forecasts of D1 and
longer bars, and M1 for those of M1 to M4 bars. Choose others with `rv_timeframe`, which
must be intraday and not longer than the timeframe of the forecast. The weights of the
hour, day, week, month and the whole history come from a regression on the past `days`.
They are never negative and add up to one, so the forecast always lies between the levels
that it mixes. In full detail, `params_used.average_weights` shows them.

Prices of thinly traded symbols bounce between bid and ask. This makes short bars look
wilder than the market is. `params_used.variance_left_after_bid_ask_bounce` is the
share of variance that remains when moves are measured over an hour (or over one bar of
the forecast, if that is shorter). The forecast is multiplied by that share. It can be
above one, for prices that tend to continue rather than to reverse.

The share is the same for the whole day, but prices bounce most around the start of your
broker's day, when spreads widen. For the first hour of it, `har_rv` is therefore too high:
1.2 to 2.1 times `adaptive` for eight forex pairs. `ensemble` contains a third of that
error. Use `adaptive` for that hour.

`har_rv` counts its history in `days` and therefore refuses `--lookback`. An earlier
`--start` does not add days, and a later one leaves fewer. It loads at most 100,000 short
bars, because MT5 answers no other program while it downloads old ones. That is about a
year of M5 bars, or 70 to 100 days of M1 bars. A warning says so if there are clearly
fewer days than you asked for.

### GARCH models

These are fitted to the latest `fit_bars` returns, of which there must be at least 100.
`egarch` and `gjr_garch` have an extra term (`o`) with which falls can raise volatility
more than rises. The `_t` variants expect extreme moves more often. For horizons beyond
one bar, EGARCH has no formula. It draws 1,000 random paths from past shocks instead,
always the same ones, so that repeated requests give the same answer.

A fit can fail. You then get an error, and never a doubtful number:

| Error code | Meaning |
|------------|---------|
| `garch_fit_error` | The fit or its forecast stopped with an error. |
| `garch_fit_not_ready` | The fit did not converge, or its forecast is incomplete. |
| `garch_forecast_implausible` | The forecast is above every stretch of the same length in the fitted history. |

In each case, `adaptive` or another variant is the simple way out. Full answers include
`fit_diagnostics` with the convergence flag, the optimizer report, the coefficients and
the forecast variance of every bar.

### General forecasters

`arima`, `sarima`, `ets` and `theta` do not know what volatility is. They forecast a
*proxy*, a series that stands for it:

| `--proxy` | Series |
|-----------|--------|
| `abs_return` (default) | Size of each return. Single extreme moves count less than with squares. |
| `squared_return` | Square of each return |
| `log_r2` | Logarithm of the squared return, with a small constant that keeps flat bars finite |

The proxy is scaled to an average near one before the fit, and the forecast is
converted back so that an average forecast means average volatility. `--params "proxy=log_r2"`
means the same as `--proxy log_r2`. Backtests and tuning have only this form.

They are fitted to the latest 2,000 returns, unless you set `--lookback`. No season is
used by default, because the time of day is already allowed for. With
`time_of_day=no`, a season of one day takes its place (for `sarima` below H1, one of an
hour). You can set your own, for example with `--params "seasonality=48"` for `ets`,
`theta` and `sarima`. With a season, `sarima` uses only the latest 300 returns by
default, and it accepts at most 60 bars, because longer seasons would take minutes.

A forecast that falls to zero is marked `trust_level: unusable`. Backtests do not score
it, and ensembles leave it out.

### Ensembles

Without settings, `ensemble` averages `adaptive`, `har_rv` and `egarch`. It leaves out
`har_rv` if you set a `lookback`, and `egarch` if `arch` is not installed. To choose
yourself:

```bash
mtdata-cli forecast_volatility_estimate EURUSD --method ensemble --params '{"methods":["adaptive","garch","ewma"],"aggregator":"weighted","weights":[2,1,1]}'
```

`aggregator` can be `mean`, `median` or `weighted`. `method_params` holds settings for
single methods, such as `{"garch":{"fit_bars":1000}}`. If a method fails, the others
are used, and `component_errors` says what went wrong.

### When there is no answer

| Error code | What to do |
|------------|------------|
| `insufficient_history` | Ask for fewer bars or days, or open the chart in MT5 so that it downloads more history. The message says how many returns were needed. |
| `no_data_for_range` | The market was closed in the whole period, or the period is in another timezone than you meant. |
| `no_price_movement` | The price did not change at all. The symbol may no longer be traded. |
| `forecast_range_in_future` | Move the period into the past. |
| `har_rv_lookback_unsupported` | Use `--params "days=..."` instead of `--lookback`. |
| `volatility_season_too_long` | Use a shorter season with `sarima`, or use `ets` or `theta`. |
| `missing_dependency` | Install the package named in `requires`. |

### Check exactly what went in

`--detail full` adds an `input_evidence` block. With it, someone else can prove that two
forecasts were made from the same numbers, without exchanging the prices. For the
source bars, the returns and the numbers handed to the estimator, it lists the count,
the period, the operation and a SHA-256 fingerprint. For denoised prices it holds one
fingerprint of the originals and one of the smoothed values.

With the time-of-day adjustment, every loaded bar is part of the evidence, because the
usual size of each hour is learned from all of them. The same is true after an extreme
move. Otherwise, only the bars behind the estimate are listed: `window + 1` bars for a
window of returns, for example.

Each fingerprint covers a sorted, compact JSON header, a newline, and the numbers as
little-endian 64-bit floats in row order. The header holds the version, the shape, the
method, the timeframe, the operation and the field names. Negative zero counts as
zero. This encoding is called `canonical_float64_le_v1`.

---

## See also

- [Barrier tools](../BARRIER_FUNCTIONS.md): the odds of reaching a target before a stop
- [Backtesting](BACKTESTING.md): how to compare methods on history
- [Regimes](REGIMES.md): calm and wild phases of a market
- [Glossary](../GLOSSARY.md)
