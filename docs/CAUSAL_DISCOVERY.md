# Which markets move together, and does one move first?

**Audience:** User

If you buy EURUSD and GBPUSD, you have made almost the same bet twice, because both mostly rise and fall together.
`correlation_matrix` shows such pairs before you open the second trade. Three more tools look for something rarer: a
market that moves before another, and prices that keep returning to each other.

| You want to know… | Tool | The idea |
|-------------------|------|----------|
| Which markets move together? | `correlation_matrix` | [Correlation](GLOSSARY.md#correlation) |
| Does one of two markets move first? | `cross_correlation` | [Cross-correlation](GLOSSARY.md#cross-correlation-lead--lag) |
| Whose past moves help to predict which other market? | `causal_discover_signals` | [Granger causality](GLOSSARY.md#granger-causality) |
| Which prices keep returning to each other? | `cointegration_test` | [Cointegration](GLOSSARY.md#cointegration) |

Start with the first one. The others mostly answer that they found nothing, and that is worth knowing, too.

**Related:** [CLI](CLI.md) · [Glossary](GLOSSARY.md) · [Risk of your positions](TRADING_RISK.md) · [Diagnostics](TIME_SERIES_DIAGNOSTICS.md)

---

## Quick start

```bash
# Which of these move together?
mtdata-cli correlation_matrix "EURUSD,GBPUSD,USDJPY" --json

# Every two visible symbols of the group that EURUSD belongs to
mtdata-cli correlation_matrix EURUSD --json
```

The first answer looks like this:

```json
{
  "items": [
    {"symbol1": "EURUSD", "symbol2": "GBPUSD", "correlation": 0.8014,
     "ci_familywise_low": 0.7277, "ci_familywise_high": 0.8568, "samples": 500},
    {"symbol1": "EURUSD", "symbol2": "USDJPY", "correlation": -0.4679,
     "ci_familywise_low": -0.5748, "ci_familywise_high": -0.3454, "samples": 500},
    {"symbol1": "GBPUSD", "symbol2": "USDJPY", "correlation": -0.3142,
     "ci_familywise_low": -0.4724, "ci_familywise_high": -0.1364, "samples": 500}
  ],
  "context": {
    "timeframe": "H1",
    "period_start": "2026-11-23T06:00Z",
    "period_end": "2026-12-22T01:00Z",
    "method": "pearson",
    "transform": "log_return",
    "interval": "95% confidence that all 3 intervals hold the true correlation"
  }
}
```

## How to read it

- **`correlation` says how closely two markets move together.** 1 means always together, 0 not at all, and -1 always
  against each other. If you buy EURUSD and GBPUSD with the same risk, you risk 1.9 times as much here as with one of
  them. With two unrelated markets, it would be 1.4 times.
- **The interval says how sure that is.** The true correlation lies between `ci_familywise_low` and
  `ci_familywise_high`, with 95% confidence for all rows together. If 0 lies between them, too, the two markets may have
  nothing in common.
- **A negative correlation is a relation as well.** Buying EURUSD and selling USDJPY is partly the same bet.
- **It describes the past.** Correlations change. Compare a short window with a long one before you rely on them.

```bash
# The last five trading days
mtdata-cli correlation_matrix "EURUSD,GBPUSD,USDJPY" --window-bars 120 --json

# Daily moves of about two years
mtdata-cli correlation_matrix "EURUSD,GBPUSD,USDJPY" --timeframe D1 --json
```

## Which bars are compared

By default, the tools read hourly bars, and so many of them that every two symbols share 500 (`--window-bars`). Bitcoin
has 500 hourly bars in three weeks, a US stock in more than three months. So all pairs begin where the pair with the
fewest common bars has its 500. The others then have more `samples`, but every row covers the same period.

- Two symbols are compared only at times when both have a bar. A warning names symbols that trade while others rest.
- `--start` and `--end` choose a period. If it has more bars than `--window-bars`, only the last ones are used, and a
  warning says from when on.
- If MetaTrader has fewer common bars of a pair, for example because a stock was listed lately, all of them count, and
  a warning names the pair.

**Stocks jump in the morning.** For TSLA and the US500, 71 of 500 hourly moves went over a night or a weekend, and they
held 81% of the movement of TSLA. In such cases you get two numbers:

- Do you hold positions overnight? Use `correlation`. It was 0.62 here.
- Do you close them before? Use `correlation_without_gaps`. It was 0.56.

## Does one market move first?

```bash
mtdata-cli cross_correlation "US500,BTCUSD" --json
```

Read `verdict` first. Here it was: "No lead found. In 357 samples, only a lagged correlation of about 0.17 or more would
stand out from chance."

That is the usual answer, because leads that everybody can see are traded away. In our stored bars of 13 markets, only
leads on M1 held up later, with correlations of 0.02 to 0.03. A usual move of the leader then tells about 3% of a usual
move of the follower, which is mostly far less than the [spread](GLOSSARY.md#spread). To look for such weak leads at
all, you need many bars:

| Bars | 500 | 5,000 | 20,000 |
|------|-----|-------|--------|
| Weakest lead that stands out with `--max-lag 20` | 0.14 | 0.05 | 0.02 |

```bash
mtdata-cli cross_correlation "US500,BTCUSD" --timeframe M1 --window-bars 20000 --json
```

If `leader` names a market, its lead has passed two tests: chance hardly explains it, and it says more about the
follower's next move than the follower's own last moves do. Look for the same lead in another period, too, before you
believe in it.

### Many symbols at once

`causal_discover_signals` asks this about all pairs of a list or a group: do past moves of one market help to predict
the next move of another, beyond what that one's own past says?

```bash
mtdata-cli causal_discover_signals "EURUSD,GBPUSD,USDJPY" --timeframe M5 --window-bars 5000 --json
```

`items` lists only links that chance hardly explains, so it is often empty. `message` then says how strong a link would
have to be. A link does not prove that one market moves the other: both can follow a third one, such as the dollar.

## Which prices keep returning to each other?

Two prices can wander anywhere, while the distance between them keeps coming back. Such prices are called
[cointegrated](GLOSSARY.md#cointegration).

```bash
# Test every pair of a group
mtdata-cli cointegration_test --group "Forex\\Majors" --json

# Look for relations between several prices together
mtdata-cli cointegration_test "AUDUSD,NZDUSD,USDCAD" --method johansen --json
```

`relationship` says `cointegrated` or `no_cointegration`. `spread_zscore` says how far the last distance is from its
mean, in standard deviations.

**This is no signal to trade.** The test says that the distance kept returning *in this window*. In our stored forex
bars, distances that were large at the end of such a window did not shrink faster afterwards than those of other pairs.
So test your idea on later bars first.

Some relations are mere arithmetic. EURGBP is EURUSD divided by GBPUSD, so these three are always cointegrated, and
nobody earns money with that. The same share under two names is called `identical_series`.

---

**Deeper detail** starts here.

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `--symbols` or `--group` | | The symbols to compare. One symbol alone stands for all visible symbols of its group. `cross_correlation` takes exactly two |
| `--timeframe` | `H1` | Length of the bars |
| `--window-bars` | `500` | Bars that every two symbols share at least, up to 100,000 |
| `--start`, `--end` | | The period, in UTC |
| `--include-incomplete` | `false` | Use the bar that is still forming, too. For a time in the past that is impossible, because MetaTrader keeps only final prices |
| `--transform` | `log_return`, for `cointegration_test` `log_level` | Compare moves (`log_return`, `pct`, `diff`) or prices (`log_level`, `level`) |
| `--method` | `pearson`, for `cointegration_test` `engle_granger` | `spearman` compares only the ranks of moves, so that single wild moves count less. `engle_granger` tests pairs, `johansen` all symbols together |
| `--max-lag` | `20`, for `causal_discover_signals` `5` | The longest lead to look for, in bars |
| `--min-overlap` | `30`, for `cross_correlation` `50`, for `cointegration_test` `80` | Leave out pairs or lags with fewer samples |
| `--significance` | `0.05` | Chance that `causal_discover_signals` or `cointegration_test` finds anything where there is nothing |
| `--trend` | `c` | What the distance between prices may do besides returning to a mean: `c` nothing, `ct` follow a straight trend, `ctt` a curved one. With `n`, the mean is zero |
| `--k-ar-diff` | `1` | How many past moves `johansen` takes into account |
| `--limit`, `--offset` | `50`, and `10` in short answers of `cointegration_test` | Rows of a page, and rows to skip |
| `--allow-partial` | `false` | Go on without symbols that have no usable bars |
| `--detail` | `compact` | `full` adds the numbers behind each result |

Compare prices only with `cointegration_test`. In `correlation_matrix` and `cross_correlation`, those of unrelated
markets often look related, because both wander. So these tools test nothing then, and say so.

## Fields

| Field | Meaning |
|-------|---------|
| `samples` | How many bars or moves were compared |
| `gap_moves`, `gap_variance_pct` | How many moves went over a night, a weekend or a missing bar, and which share of the movement they held, in the market where it was larger. Shown above 30% |
| `zero_lag`, `best_nonzero` | The correlation in the same bar, and that of the lead. If nobody leads, it is the clearest one at another lag. It is `significant` if its interval leaves out 0 |
| `best_lag` | The lag of the stronger one of these two. With a positive lag, the first symbol moves first |
| `cause`, `effect`, `lag` | The past `lag` moves of the cause help to predict the next one of the effect |
| `p_value` | How likely chance alone gives such a result. It is corrected for everything that the call has tested |
| `log_price_beta` | By how many percent the `dependent` price changed when the `hedge` price changed by 1%. With `--transform level`, `hedge_ratio` tells it in units of price. Neither is a ratio of lots: contract sizes and currencies come on top |
| `spread_zscore` | How far the last spread is from its mean, in standard deviations. Above 0, the `dependent` price is high compared with the `hedge` |
| `cointegration_rank`, `cointegrating_vectors` | How many relations `johansen` found, and the weights of the prices in each. The sum weighted like that kept returning to a mean |
| `data_quality` | Only if symbols or pairs are missing: how many |

With `--detail full`, every row has its own period. In addition, you get the `matrix` of `correlation_matrix`, all lags
of `cross_correlation`, all directions of `causal_discover_signals`, and all numbers that you need to calculate the
spread by the `spread_formula` of `cointegration_test`.

## How it is judged

- **Volatility comes in waves that markets share.** Simple tests take them for relations. The errors used here allow for
  changing volatility. In 600 calls with unrelated markets, 21 named a leader, which is less than the 5% that are allowed.
- **One wild price proves nothing.** If a price jumps and is back a bar later, those errors look too small. So
  `causal_discover_signals` calculates the simple ones, too, and the weaker result counts.
- **Whoever tests much finds something by luck.** So intervals and p-values are corrected for all pairs and lags of a
  call. The more you test at once, the stronger a relation has to be.
- **Some leads are echoes.** Two markets that move together, and give back a part of each move in the next bar, seem to
  lead each other. So a lead counts only if it says more than the follower's own past.
- **A lag is a distance in time.** Below D1, the last move of a day is not compared with the first one of the next day.
  Hourly bars of a stock therefore have only a few lags, and a warning names the others. From D1 on, Monday follows
  Friday. On H4 and H8, a stock has only one or two bars a day, so there, too, each bar follows the one before.
- **A price that returns to a mean by itself is cointegrated with nothing.** Each price is checked for that first, with
  the trend that you chose (ADF test, level 1%), and left out then.
- **It matters which price is explained by the other.** `engle_granger` tests both ways, takes the better one, and
  doubles its p-value for that choice. It needs at least 50 bars, because it finds too much with fewer.
- **`johansen`** takes 12 symbols at most, and a significance of 0.01, 0.05 or 0.1.

## If something is missing

- A symbol without usable bars makes the call fail, so that you do not overlook it. With `--allow-partial true`, the
  others are compared, and a warning names the missing one with the reason.
- Pairs that cannot be compared are named in a warning, for example because they share too few bars, or because one
  price did not move.
- A search for leads that would take more than two minutes is refused, because a call cannot be stopped. With two symbols
  and 5,000 bars, `causal_discover_signals` takes a `--max-lag` of about 140 at most, and with 100,000 bars one of about 50.
  `cross_correlation` takes one of about 750 with 100,000 bars.
- One call compares up to 2,000 pairs, which 63 symbols have, and up to 1,000,000 bars, which are 28 symbols with a
  `--window-bars` of 35,000. `cointegration_test` takes longest: less than 10 seconds for 28 symbols with 500 bars, but
  about 2 minutes with 5,000.

## See also

- [TEMPORAL.md](TEMPORAL.md): at which times a market moves
- [TIME_SERIES_DIAGNOSTICS.md](TIME_SERIES_DIAGNOSTICS.md): tests of a single market
- [TRADING_RISK.md](TRADING_RISK.md): the risk of all your positions together
